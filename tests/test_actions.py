import numpy as np
import pytest

from mcgnn import actions


def _vector(camera=(0.0, 0.0), **keys: int) -> np.ndarray:
    vec = np.zeros(actions.GAMEWAM_ACTION_DIM, dtype=np.float32)
    vec[0:2] = camera
    for key, value in keys.items():
        vec[2 + actions.GAMEWAM_BINARY_KEYS.index(key.replace("_", "."))] = value
    return vec


def test_gamewam_layout_matches_upstream():
    # Layout from GameWAM's src/gamewam/envs/minecraft/action_space.py.
    assert actions.GAMEWAM_ACTION_DIM == 22
    assert actions.GAMEWAM_BINARY_KEYS[:11] == (
        "forward",
        "back",
        "left",
        "right",
        "jump",
        "sneak",
        "sprint",
        "attack",
        "use",
        "drop",
        "inventory",
    )
    assert actions.GAMEWAM_BINARY_KEYS[11:] == tuple(f"hotbar.{i}" for i in range(1, 10))


def test_gamewam_to_env_maps_keys_and_camera():
    vecs = np.stack([_vector(camera=(1.5, -3.0), forward=1, attack=1), _vector(hotbar_3=1)])
    env = actions.gamewam_to_env(vecs)
    assert env["forward"].tolist() == [1, 0]
    assert env["attack"].tolist() == [1, 0]
    assert env["hotbar.3"].tolist() == [0, 1]
    assert env["ESC"].tolist() == [0, 0]
    np.testing.assert_allclose(env["camera"][0], [1.5, -3.0])


def test_gamewam_to_env_rejects_wrong_shape():
    with pytest.raises(ValueError, match="22"):
        actions.gamewam_to_env(np.zeros((3, 21)))


def test_vpt_codec_round_trip():
    pytest.importorskip("minestudio", exc_type=ImportError)
    codec = actions.VPTActionCodec()
    vecs = np.stack(
        [
            _vector(camera=(0.0, 0.0), forward=1, attack=1),
            _vector(camera=(4.0, -6.0), jump=1),
            _vector(inventory=1),
        ]
    )
    buttons, camera = codec.env_to_policy(actions.gamewam_to_env(vecs))
    assert camera[0] == codec.null_camera_index
    assert camera[2] == codec.null_camera_index  # inventory excludes camera
    back = codec.policy_to_env(int(buttons[0]), int(camera[0]))
    assert back["forward"] == 1
    assert back["attack"] == 1
    assert back["jump"] == 0
    moved = codec.policy_to_env(int(buttons[1]), int(camera[1]))
    assert moved["jump"] == 1
    assert moved["camera"][0] > 0  # quantised, same signs
    assert moved["camera"][1] < 0
