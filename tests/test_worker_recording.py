"""What every evaluation trial keeps beside its video (``evaluation.worker``): frames and world."""

from __future__ import annotations

import json

import numpy as np

from mcgnn.evaluation import worker


def _info() -> dict:
    """A simulator ``info`` shaped as MineStudio's, with NumPy values as it gives them."""
    return {
        "player_pos": {"x": np.float64(10.5), "y": np.float64(64.0), "z": np.float64(-3.25),
                       "pitch": np.float64(12.0), "yaw": np.float64(-90.0)},
        "isGuiOpen": False,
        "health": np.float32(17.0),
        "equipped_items": {"mainhand": {"type": "diamond_sword", "damage": 3}},
        "kill_entity": {"cow": np.int64(1), "sheep": np.int64(0)},
        "custom": {"deaths": np.int64(1), "damage_taken": np.int64(40), "jump": np.int64(0)},
        "mobs": [{"name": "zombie", "x": np.float64(12.0)}],
    }  # fmt: skip


def test_the_world_state_keeps_position_health_and_the_nonzero_statistics():
    row = worker.world_state(_info(), tick=8)
    assert row["tick"] == 8
    assert (row["pos"], row["pitch"], row["yaw"]) == ([10.5, 64.0, -3.25], 12.0, -90.0)
    assert (row["health"], row["food"], row["menu"]) == (17.0, None, False)
    assert row["mainhand"] == "diamond_sword"
    assert row["kill_entity"] == {"cow": 1.0}  # a cow killed: a wrong target, countable
    assert row["custom"] == {"damage_taken": 40.0, "deaths": 1.0}  # deaths, countable
    assert row["mine_block"] == {}
    assert row["mobs"] == [{"name": "zombie", "x": 12.0}]
    json.dumps(row)  # JSON-ready


def test_a_missing_field_is_none_not_an_error():
    row = worker.world_state({"isGuiOpen": True}, tick=0)
    assert (row["pos"], row["health"], row["mainhand"], row["menu"]) == (None, None, None, True)
    assert "mobs" not in row


def test_the_frames_are_saved_losslessly_in_step_order(tmp_path):
    path = tmp_path / "kill_entity-sheep-00.npz"
    recording = worker._Recording(str(path))
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for _ in range(3)]
    for i, frame in enumerate(frames):
        recording.step(frame, _info(), tick=4 * i)
    recording.end(_info(), tick=12)
    recording.save_in_background().join()
    saved = np.load(path)["frames"]
    assert saved.shape == (3, 360, 640, 3)
    assert (saved == np.stack(frames)).all()
    assert [w["tick"] for w in recording.world] == [0, 4, 8, 12]  # each step, then the end


def test_without_a_frames_path_nothing_is_written(tmp_path):
    recording = worker._Recording(None)
    recording.step(np.zeros((360, 640, 3), dtype=np.uint8), {}, tick=0)
    recording.save_in_background().join()
    assert recording.frames == []
    assert list(tmp_path.iterdir()) == []
    assert len(recording.world) == 1  # the world is kept all the same


def test_every_trial_keeps_its_frames_named_as_its_video(tmp_path):
    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.stages.evaluate import _trials

    cfg = EvalConfig(tasks=("kill_entity:sheep", "kill_entity:zombie"), trials=30,
                     videos_per_task=30)  # fmt: skip
    trials = _trials(cfg, tmp_path / "videos", tmp_path / "frames")
    assert len(trials) == 60
    for t in trials:  # all 30 trials of each task on video, and with their frames
        assert t.video_path is not None
        assert t.frames_path is not None
        name = t.video_path.rsplit("/", 1)[-1].removesuffix(".mp4")
        assert t.frames_path.endswith(f"frames/{name}.npz")


def test_a_ticks_action_is_logged_whole():
    import torch

    from mcgnn.evaluation.agent import _entropy, _tick_action

    action = {"attack": 1, "forward": 0, "jump": 1, "camera": np.array([1.234, -5.0])}
    assert _tick_action(action) == {"attack": 1, "jump": 1, "camera": [1.23, -5.0]}
    uniform = torch.full((2, 4), 0.25)
    assert torch.allclose(_entropy(uniform), torch.full((2,), float(np.log(4))))
