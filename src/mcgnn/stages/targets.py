"""Stage 2c: hindsight targets for every step of an extract result (features/system2-graph).

For each extract shard, reads its tokens (8-bit, dequantised here) and the
clips' actions and state from the packs it was encoded from, and writes
``shards/shard-KKK.targets.npz``, row for row aligned with that shard's
labels:

- the ``TARGET_FIELDS`` arrays of ``mcgnn.targets.tracker``, with masks
  bit-packed (``mask``: ``(N_steps, K, 72)`` uint8);
- ``cursor`` ``(N_steps, 2)`` px; ``hind_mask`` (packed, ``(N_steps, 72)``)
  and ``hind_visible``: where the acted-on entity really was;
- ``hit_step`` per clip (-1 for menu events).

It runs on CPU containers, one per extract shard, and leaves the extract
result (and its cache key) untouched.
"""

from __future__ import annotations

import io
import json
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.features.quantize import dequantize
from mcgnn.stages.pack import read_pack
from mcgnn.targets.hindsight import MENU_FAMILIES, WORLD_FAMILIES, clip_targets
from mcgnn.targets.tracker import KIND_GUI, TARGET_FIELDS, normalise_tokens

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.configs.targets import TargetConfig


def targets_path(result_dir: Path, shard: int) -> Path:
    """Where shard ``shard``'s targets are written."""
    return result_dir / "shards" / f"shard-{shard:03d}.targets.npz"


def _clip_arrays(parquet: bytes) -> tuple[np.ndarray, np.ndarray]:
    """GameWAM parquet → ``(T, 22)`` actions and ``(T, 6)`` state, float32."""
    import pandas as pd

    table = pd.read_parquet(io.BytesIO(parquet))
    actions = np.stack(list(table["action"])).astype(np.float32)
    state = np.stack(list(table["observation.state"])).astype(np.float32)
    return actions, state


def run_shard(
    cfg: TargetConfig,
    extract_dir: Path,
    pack_dir: Path,
    n_packs: int,
    n_shards: int,
    shard: int,
    ticks: int,
    result_dir: Path,
) -> dict[str, Any]:
    """Compute and write the targets of extract shard ``shard``; return a summary."""
    import torch

    started = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    base = extract_dir / "shards" / f"shard-{shard:03d}"
    with np.load(str(base) + ".labels.npz") as z:
        clip_ids = [str(c) for c in z["clip_ids"]]
        events = [str(e) for e in z["events"]]
        starts, n_steps = z["starts"].astype(np.int64), z["n_steps"].astype(np.int64)
    features = np.load(str(base) + ".features.npy", mmap_mode="r")
    scales = np.load(str(base) + ".scales.npy", mmap_mode="r")

    wanted = set(clip_ids)
    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pack in range(shard, n_packs, n_shards):  # the packs this shard was encoded from
        for row, parquet, _video in read_pack(pack_dir, pack):
            if str(row["clip_id"]) in wanted:
                raw[str(row["clip_id"])] = _clip_arrays(parquet)
    if missing := wanted - set(raw):
        raise FileNotFoundError(f"shard {shard}: {len(missing)} clips not in its packs")

    total = int(n_steps.sum())
    k = cfg.max_targets
    out: dict[str, np.ndarray] = {
        name: np.zeros((total, k, *shape), dtype=dtype)
        for name, (dtype, shape) in TARGET_FIELDS.items()
        if name != "mask"
    }
    out["mask"] = np.zeros((total, k, features.shape[1] // 8), dtype=np.uint8)
    out["cursor"] = np.zeros((total, 2), dtype=np.float32)
    out["hind_mask"] = np.zeros((total, features.shape[1] // 8), dtype=np.uint8)
    out["hind_visible"] = np.zeros(total, dtype=np.bool_)
    hit_steps = np.full(len(clip_ids), -1, dtype=np.int64)
    calibration: list[np.ndarray] = []
    for i, (clip, event, a, n) in enumerate(zip(clip_ids, events, starts, n_steps, strict=True)):
        rows = slice(int(a), int(a) + int(n))
        q = torch.from_numpy(np.array(features[rows]))  # a writable copy of the rows
        tokens = dequantize(q, torch.from_numpy(np.array(scales[rows])))
        feats = normalise_tokens(tokens, cfg.tracker.centre)
        actions, state = raw[clip]
        res = clip_targets(feats, actions, state, event, ticks, cfg.period_steps, k, cfg.tracker)
        for name in TARGET_FIELDS:
            out[name][rows] = np.packbits(res[name], axis=-1) if name == "mask" else res[name]
        out["cursor"][rows] = res["cursor"]
        out["hind_mask"][rows] = np.packbits(res["hind_mask"], axis=-1)
        out["hind_visible"][rows] = res["hind_visible"]
        hit_steps[i] = res["hit_step"]
        calibration.append(res["calibration"])

    path = targets_path(result_dir, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **out, hit_step=hit_steps)
    os.replace(partial, path)
    return {
        "shard": shard,
        "n_clips": len(clip_ids),
        "n_steps": total,
        **_coverage(out, events, starts, n_steps),
        "calibration": _calibration_sums(np.concatenate(calibration)),
        "seconds": round(time.time() - started, 1),
    }


def _coverage(
    out: dict[str, np.ndarray], events: list[str], starts: np.ndarray, n_steps: np.ndarray
) -> dict[str, int]:
    """Step counts by target state, for world clips (slot 0) and menu clips (any slot)."""
    world = np.zeros(len(out["kind"]), dtype=np.bool_)
    menu = np.zeros_like(world)
    for event, a, n in zip(events, starts, n_steps, strict=True):
        rows = slice(int(a), int(a) + int(n))
        if event.startswith(WORLD_FAMILIES):
            world[rows] = True
        elif event.startswith(MENU_FAMILIES):
            menu[rows] = True
    vis, bear = out["visible"][:, 0], out["has_bearing"][:, 0]
    return {
        "world_steps": int(world.sum()),
        "world_visible": int((world & vis).sum()),
        "world_offscreen_bearing": int((world & ~vis & bear).sum()),
        "world_unknown": int((world & ~vis & ~bear).sum()),
        "world_hindsight_visible": int((world & out["hind_visible"]).sum()),
        "world_mask_patches": int(np.unpackbits(out["mask"][world, 0], axis=-1).sum()),
        "menu_steps": int(menu.sum()),
        "menu_with_click_target": int((menu & (out["kind"] == KIND_GUI).any(1)).sum()),
    }


def _calibration_sums(samples: np.ndarray) -> dict[str, float]:
    """Sums for the slope of bearing change against camera move, per axis.

    ``slope = sum(db * cam) / sum(cam²)`` over steps that turned at least 2°;
    about -1 if the field of view and signs are right.
    """
    sums: dict[str, float] = {}
    for axis, name in ((0, "pitch"), (1, "yaw")):
        cam, db = samples[:, 2 + axis], samples[:, axis]
        moved = np.abs(cam) >= 2.0
        sums[f"{name}_n"] = float(moved.sum())
        sums[f"{name}_sxy"] = float((db[moved] * cam[moved]).sum())
        sums[f"{name}_sxx"] = float((cam[moved] ** 2).sum())
    return sums


def combine(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """The stage summary from the per-shard ones (counts summed, slopes computed)."""
    counts = [k for k, v in summaries[0].items() if isinstance(v, int) and k != "shard"]
    total: dict[str, Any] = {k: sum(s[k] for s in summaries) for k in counts}
    for name in ("pitch", "yaw"):
        sxy = sum(s["calibration"][f"{name}_sxy"] for s in summaries)
        sxx = sum(s["calibration"][f"{name}_sxx"] for s in summaries)
        total[f"bearing_slope_{name}"] = round(sxy / sxx, 3) if sxx else None
        total[f"bearing_slope_{name}_n"] = int(
            sum(s["calibration"][f"{name}_n"] for s in summaries)
        )
    total["max_shard_seconds"] = max(s["seconds"] for s in summaries)
    return total


# Sanity gates on a targets record, fixed before E1's second launch (2026-10-12).
# E0's first run passed none of them and trained E1 on a centre-locked blob.
# The slope range is set from SAM 2's own masks on 77 sheep clips (-0.35 pitch,
# -0.38 yaw), not from the pinhole model's -1: the recorded camera degrees move
# the view less than a 70 degree field of view predicts (an open question).
GATES = {
    "bearing_slope": (-0.6, -0.2),  # per axis: bearing change against camera move
    "max_visible_share": 0.97,  # world steps where the entity counts as in view
    "max_mean_patches_share": 0.75,  # mean visible mask size, as a share of max_patches
}


def gate_problems(summary: dict[str, Any], max_patches: int) -> list[str]:
    """What fails the ``GATES`` in a targets summary (empty = passes).

    Only world events are gated; a result without world clips passes trivially.
    """
    problems = []
    if summary["world_steps"] == 0:
        return problems
    low, high = GATES["bearing_slope"]
    for axis in ("pitch", "yaw"):
        slope = summary.get(f"bearing_slope_{axis}")
        if slope is None or not low <= slope <= high:
            problems.append(f"bearing slope {axis} = {slope}, outside [{low}, {high}]")
    visible = summary["world_visible"] / summary["world_steps"]
    if visible > GATES["max_visible_share"]:
        problems.append(f"entity visible on {visible:.1%} of world steps")
    mean_patches = summary["world_mask_patches"] / max(summary["world_visible"], 1)
    if mean_patches > GATES["max_mean_patches_share"] * max_patches:
        problems.append(f"mean target size {mean_patches:.1f} patches (cap {max_patches})")
    return problems


def main() -> None:  # pragma: no cover - a debugging entry point
    """``python -m mcgnn.stages.targets <args.json>``, for local runs on a copied shard."""
    import sys
    from pathlib import Path

    from mcgnn.configs.targets import TargetConfig

    args = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            run_shard(
                TargetConfig(),
                Path(args["extract_dir"]),
                Path(args["pack_dir"]),
                int(args["n_packs"]),
                int(args["n_shards"]),
                int(args["shard"]),
                int(args["ticks"]),
                Path(args["result_dir"]),
            )
        )
    )


if __name__ == "__main__":
    main()
