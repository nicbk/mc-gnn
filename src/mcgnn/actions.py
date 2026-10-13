"""Conversions between the three action formats the project touches.

1. **GameWAM vectors** (training data): 22 floats per frame, laid out as
   ``[camera_pitch, camera_yaw, forward, back, left, right, jump, sneak,
   sprint, attack, use, drop, inventory, hotbar.1 … hotbar.9]``, camera in
   degrees. Layout from GameWAM's ``src/gamewam/envs/minecraft/action_space.py``.
2. **MineRL env actions** (the simulator's native dictionary): one key per
   button plus ``camera = [pitch, yaw]`` in degrees.
3. **VPT policy indices** (what our policy predicts): one of 8,641 joint
   button classes and one of 121 joint camera classes (11×11 mu-law bins).

The env ↔ policy conversion reuses MineStudio's own copy of VPT's
``ActionTransformer`` and ``CameraHierarchicalMapping``, configured with the
simulator's ``CameraConfig``. Training labels therefore go through exactly the
same mapping the simulator applies to the agent's actions at evaluation time
(research/agent-interface/observation-action-space.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

# GameWAM's 22-D layout: two camera deltas, then 20 binary keys in this order.
GAMEWAM_BINARY_KEYS: tuple[str, ...] = (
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
    *(f"hotbar.{i}" for i in range(1, 10)),
)
GAMEWAM_ACTION_DIM = 2 + len(GAMEWAM_BINARY_KEYS)  # 22

# MineRL keys that GameWAM does not record; always 0 in converted data.
UNRECORDED_ENV_KEYS: tuple[str, ...] = ("ESC", "pickItem", "swapHands")

N_BUTTON_CLASSES = 8641
N_CAMERA_CLASSES = 121


def gamewam_to_env(vectors: npt.NDArray[np.floating[Any]]) -> dict[str, npt.NDArray[Any]]:
    """Convert GameWAM action vectors to batched MineRL env actions.

    Args:
        vectors: ``(T, 22)`` float array in GameWAM's layout.

    Returns:
        Dict mapping each MineRL button to an ``(T,)`` int64 array of 0/1, and
        ``"camera"`` to a ``(T, 2)`` float64 array of ``[pitch, yaw]`` degrees.
    """
    if vectors.ndim != 2 or vectors.shape[1] != GAMEWAM_ACTION_DIM:
        raise ValueError(f"expected (T, {GAMEWAM_ACTION_DIM}) GameWAM actions, got {vectors.shape}")
    env: dict[str, npt.NDArray[Any]] = {
        key: (vectors[:, 2 + i] >= 0.5).astype(np.int64)
        for i, key in enumerate(GAMEWAM_BINARY_KEYS)
    }
    for key in UNRECORDED_ENV_KEYS:
        env[key] = np.zeros(len(vectors), dtype=np.int64)
    env["camera"] = vectors[:, 0:2].astype(np.float64)
    return env


class VPTActionCodec:
    """Env actions ↔ VPT policy indices, using the simulator's own mapping.

    MineStudio is imported only when a codec is constructed, so modules that
    only need the constants above do not pull in the simulator's dependencies.
    """

    def __init__(self) -> None:
        """Build both tables now, so threads that share the codec only read them."""
        from minestudio.simulator.entry import CameraConfig
        from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping
        from minestudio.utils.vpt_lib.actions import ActionTransformer

        camera = CameraConfig()
        self._mapper: Any = CameraHierarchicalMapping(n_camera_bins=camera.n_camera_bins)
        # Must match the simulator: MineStudio's CameraConfig (mu-law, binsize 2,
        # maxval 10, mu 10), not ActionTransformer's own defaults (linear, mu 5).
        self._transformer: Any = ActionTransformer(**camera.action_transformer_kwargs)

    @property
    def null_camera_index(self) -> int:
        """Joint camera class meaning "no camera movement" (the centre bin)."""
        return int(self._mapper.camera_null_idx)

    def env_to_policy(
        self, env: dict[str, npt.NDArray[Any]]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Batched env actions → ``(buttons, camera)`` class indices, each ``(T,)`` int64."""
        factored = self._transformer.env2policy(env)
        joint = self._mapper.from_factored(factored)
        return joint["buttons"][:, 0].astype(np.int64), joint["camera"][:, 0].astype(np.int64)

    def policy_to_env(self, buttons: int, camera: int) -> dict[str, Any]:
        """One ``(buttons, camera)`` index pair → a single MineRL env action dict."""
        factored = self._mapper.to_factored(
            {"buttons": np.array([[buttons]]), "camera": np.array([[camera]])}
        )
        env = self._transformer.policy2env(factored)
        action: dict[str, Any] = {
            key: int(np.asarray(value).reshape(-1)[0])
            for key, value in env.items()
            if key != "camera"
        }
        for key in UNRECORDED_ENV_KEYS:
            action.setdefault(key, 0)
        action["camera"] = np.asarray(env["camera"], dtype=np.float64).reshape(-1)[:2]
        return action
