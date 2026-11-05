"""A check of what MineStudio 1.1.6 reports, and that pretrained VPT loads and moves in it.

For the route-planning direction (features/vpt-graph-finetune/route-probe.md),
before anything is built on them, this confirms by running:

1. the info keys the simulator returns, in particular ``player_pos`` /
   ``location_stats`` (the agent's position), ``voxels`` (the blocks around it,
   requested with ``VoxelsCallback``) and ``mobs``;
2. that setup commands which build terrain (``/fill``, ``/setblock``) take
   effect: the voxels in front of the player must show the stone placed there;
3. that VPT-2x (``rl-from-early-game-2x``, from Hugging Face through
   MineStudio's ``VPTPolicy``) loads, acts at 128×128, and moves the player
   (its position changes over the steps).

Run under ``xvfb-run`` (Minecraft needs a display), as the camera-scale check:
``python -m mcgnn.evaluation.sim_info_check <out.json>``. Writes the summary
and three frames beside it.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

VPT_REPO = "CraftJarvis/MineStudio_VPT.rl_from_early_game_2x"
VPT_STEPS = 200
# A 3-block-high stone wall 3 blocks in front of the player (+z at spawn), 5 wide.
WALL = "/fill ~-2 ~ ~3 ~2 ~2 ~3 minecraft:stone"
VOXEL_RANGE = [-3, 3, -1, 2, -3, 4]  # x, y, z bounds around the player


def _summary(value: Any, depth: int = 0) -> Any:
    """A small, JSON-able description of an info value (type, keys, a sample)."""
    if isinstance(value, dict):
        if depth > 1:
            return {"dict_keys": list(value)[:12]}
        return {str(k): _summary(v, depth + 1) for k, v in list(value.items())[:12]}
    if isinstance(value, (list, tuple)):
        return {"list_len": len(value), "first": _summary(value[0], depth + 1) if value else None}
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return {"type": type(value).__name__}


def _position(info: dict[str, Any]) -> list[float] | None:
    """The player's ``(x, y, z)`` from ``player_pos`` or ``location_stats``, if present."""
    pos = info.get("player_pos")
    if isinstance(pos, dict) and "x" in pos:
        return [float(pos["x"]), float(pos["y"]), float(pos["z"])]
    stats = info.get("location_stats")
    if isinstance(stats, dict) and "xpos" in stats:
        return [float(stats["xpos"]), float(stats["ypos"]), float(stats["zpos"])]
    return None


def _block_names(voxels: Any) -> dict[str, int]:
    """Counts of block names in the voxel observation, whatever its nesting."""
    names: Counter[str] = Counter()

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for key in ("block_name", "name", "type"):
                if isinstance(v.get(key), str):
                    names[v[key]] += 1
            for x in v.values():
                if isinstance(x, (dict, list, np.ndarray)):
                    walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, np.ndarray) and v.dtype.kind in "OUS":
            for x in v.flatten().tolist():
                walk(x) if not isinstance(x, str) else names.update([x])
        elif isinstance(v, str):
            names[v] += 1

    walk(voxels)
    return dict(names.most_common(12))


def run(out: Path) -> dict[str, Any]:
    """Run the three checks (module docstring) and write ``out``."""
    import torch
    from minestudio.models.vpt.body import VPTPolicy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import (
        CommandsCallback,
        SummonMobsCallback,
        VoxelsCallback,
    )
    from PIL import Image

    began = time.time()
    sim = MinecraftSim(
        action_type="agent",
        obs_size=(128, 128),
        seed=19961103,
        preferred_spawn_biome="plains",
        callbacks=[
            CommandsCallback(["/time set day", WALL]),
            VoxelsCallback(VOXEL_RANGE),
            SummonMobsCallback(
                [{"name": "sheep", "number": 2, "range_x": [-4, 4], "range_z": [5, 9]}]
            ),
        ],
    )
    obs, info = sim.reset()
    for _ in range(5):
        obs, _, _, _, info = sim.step(sim.noop_action())
    result: dict[str, Any] = {
        "info_keys": sorted(info),
        "position_at_start": _position(info),
        "location_stats": _summary(info.get("location_stats")),
        "player_pos": _summary(info.get("player_pos")),
        "voxels": _summary(info.get("voxels")),
        "voxel_blocks": _block_names(info.get("voxels")),
        "mobs": _summary(info.get("mobs")),
        "image_shape": list(obs["image"].shape),
    }
    result["wall_seen_in_voxels"] = any("stone" in k for k in result["voxel_blocks"])
    frames = out.with_suffix("")
    frames.mkdir(parents=True, exist_ok=True)
    Image.fromarray(obs["image"]).save(frames / "start.png")

    torch.set_num_threads(4)
    policy = VPTPolicy.from_pretrained(VPT_REPO).eval()
    result["vpt_parameters"] = int(sum(p.numel() for p in policy.parameters()))
    memory, path = None, []
    step_began = time.time()
    for t in range(VPT_STEPS):
        action, memory = policy.get_action(obs, memory, input_shape="*")
        obs, _, terminated, truncated, info = sim.step(action)
        if t % 10 == 0:
            path.append(_position(info))
        if t == VPT_STEPS // 2:
            Image.fromarray(obs["image"]).save(frames / "middle.png")
        if terminated or truncated:
            break
    result["vpt_seconds_per_step_cpu"] = (time.time() - step_began) / VPT_STEPS
    result["vpt_action_example"] = _summary({k: np.asarray(v) for k, v in action.items()})
    Image.fromarray(obs["image"]).save(frames / "end.png")
    result["vpt_path_every_10_steps"] = path
    moved = [p for p in path if p is not None]
    result["vpt_moved_blocks"] = (
        float(np.linalg.norm(np.array(moved[-1]) - np.array(moved[0]))) if len(moved) > 1 else None
    )
    result["seconds"] = time.time() - began
    sim.close()
    out.write_text(json.dumps(result, indent=2, default=str))
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, default=str))
