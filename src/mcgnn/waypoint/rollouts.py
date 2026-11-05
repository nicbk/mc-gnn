"""Record VPT's own play: frames, actions and positions, for hindsight waypoint labels.

One episode: a fresh plains world (``seed``), daylight held, VPT
(``rl-from-foundation-2x``, the checkpoint decided for the fine-tuning; OpenAI's
files) playing with no goal for ``ticks`` steps at 20 Hz, 128 × 128 frames.

Saved per episode, ``<out>/seed<seed>.npz`` (compressed):

- ``frames``: ``(T, 128, 128, 3)`` uint8, what VPT saw before each action;
- ``buttons``, ``camera``: ``(T,)`` int64, VPT's action as its own indices
  (``pi_head``'s classes: the training labels);
- ``pos``: ``(T, 5)`` float64, ``x, y, z, yaw, pitch`` at each frame
  (``player_pos``; blocks and degrees);
- ``forward``, ``attack``, ``jump``: ``(T,)`` uint8, those keys in the action
  the simulator was given (for the sanity summary).

Run under ``xvfb-run``: ``python -m mcgnn.waypoint.rollouts <out_dir> <seed> <ticks>``.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

VPT_FILES = {
    "2x.model": "https://openaipublic.blob.core.windows.net/minecraft-rl/models/2x.model",
    "rl-from-foundation-2x.weights": (
        "https://openaipublic.blob.core.windows.net/minecraft-rl/models/rl-from-foundation-2x.weights"
    ),
}
COMMANDS = ["/time set day", "/gamerule doDaylightCycle false"]


def fetch_vpt(cache: Path) -> tuple[Path, Path]:
    """VPT's model and weights files, downloaded into ``cache`` once (atomic rename)."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in VPT_FILES.items():
        path = cache / name
        if not path.exists():
            part = path.with_suffix(path.suffix + f".part{time.time_ns()}")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
    return cache / "2x.model", cache / "rl-from-foundation-2x.weights"


def _pos(info: dict[str, Any]) -> list[float]:
    p = info["player_pos"]
    return [float(p["x"]), float(p["y"]), float(p["z"]), float(p["yaw"]), float(p["pitch"])]


def record(out: Path, seed: int, ticks: int, cache: Path) -> dict[str, Any]:
    """Play one episode and save it (module docstring); returns a summary."""
    import torch
    from minestudio.models.vpt.body import load_vpt_policy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import CommandsCallback

    began = time.time()
    model_path, weights_path = fetch_vpt(cache)
    torch.set_num_threads(4)
    policy = load_vpt_policy(str(model_path), str(weights_path)).eval()
    sim = MinecraftSim(
        action_type="agent",
        obs_size=(128, 128),
        seed=seed,
        preferred_spawn_biome="plains",
        callbacks=[CommandsCallback(COMMANDS)],
    )
    obs, info = sim.reset()
    frames = np.zeros((ticks, 128, 128, 3), np.uint8)
    buttons, camera = np.zeros(ticks, np.int64), np.zeros(ticks, np.int64)
    pos = np.zeros((ticks, 5))
    keys = {k: np.zeros(ticks, np.uint8) for k in ("forward", "attack", "jump")}
    memory = None
    for t in range(ticks):
        frames[t] = obs["image"]
        pos[t] = _pos(info)
        action, memory = policy.get_action(obs, memory, input_shape="*")
        buttons[t], camera[t] = int(action["buttons"]), int(action["camera"])
        obs, _, terminated, truncated, info = sim.step(action)
        for k in keys:  # the simulator wrote the env-format keys into the action
            keys[k][t] = int(np.asarray(action.get(k, 0)).item())
        if terminated or truncated:
            frames, buttons, camera, pos = (
                frames[: t + 1],
                buttons[: t + 1],
                camera[: t + 1],
                pos[: t + 1],
            )
            keys = {k: v[: t + 1] for k, v in keys.items()}
            break
    sim.close()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"seed{seed}.npz", frames=frames, buttons=buttons, camera=camera, pos=pos, **keys
    )
    travelled = float(np.linalg.norm(np.diff(pos[:, [0, 2]], axis=0), axis=1).sum())
    return {
        "seed": seed,
        "ticks": len(pos),
        "seconds": time.time() - began,
        "path_blocks": travelled,
        "net_blocks": float(np.linalg.norm(pos[-1, [0, 2]] - pos[0, [0, 2]])),
        "forward_share": float(keys["forward"].mean()),
        "attack_share": float(keys["attack"].mean()),
    }


if __name__ == "__main__":
    out_dir, seed_arg, ticks_arg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cache_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("/tmp/vpt")
    print(json.dumps(record(Path(out_dir), seed_arg, ticks_arg, cache_dir)))
