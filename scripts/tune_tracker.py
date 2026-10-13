"""Tune the DINOv3 patch tracker against SAM 2 masks, locally and for free (system2-graph E0).

Inputs: the calibration export of ``scripts/modal_target_check.py``
(``tokens-train.npz``, ``tokens-val.npz``, ``sam_masks.npz``), downloaded to
``outputs/target_check/<key>/``. SAM 2's per-patch masks are the ground truth.

For each tracker configuration, ``hindsight_masks`` (the training targets'
backward/forward tracking from the hit step) runs on every clip. It is scored:

- ``hit``: on steps where SAM sees the object, the tracker's centroid patch
  lies in SAM's mask dilated by one patch (a step without a target is a
  miss). This is E0's pass metric (≥ 0.80 on held-out clips);
- ``false_visible``: the tracker claims a target on steps where SAM sees none;
- ``iou``: patch IoU where both see it; ``patches``: the mean target size.

Configurations are ranked on the **train** split by ``hit - false_visible``;
the best few are then reported on the held-out **val** split. The script
also reports SAM's own bearing slope (centroid bearing change against the
camera move, which should be about -1 if ``VFOV_DEG`` is right).

    python scripts/tune_tracker.py outputs/target_check/<key>
"""

from __future__ import annotations

import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from mcgnn.configs.targets import TrackerConfig
from mcgnn.features.encoders import COLS, ROWS
from mcgnn.features.quantize import dequantize
from mcgnn.targets.geometry import bearing_of_point, patch_centres
from mcgnn.targets.hindsight import hindsight_masks
from mcgnn.targets.tracker import normalise_tokens

PATCH_MIN = 0.25  # as the check script: a patch is in SAM's mask at this coverage
# Centring is fixed on: uncentred tokens flood every region (visible 99.8%, 74
# patches on the 40 tuning clips; features/system2-graph/status.md).
GRID = {
    "centre": (True,),
    "grow_sim": (0.3, 0.4, 0.5),
    "grow_ratio": (0.0, 0.7),
    "keep_sim": (0.3, 0.45, 0.6),
    "redetect_margin": (0.1, 0.2),
    "max_patches": (40,),
    "skip_crosshair": (False, True),
}


def _dilate(mask: np.ndarray) -> np.ndarray:
    """``(S, 576)`` bool masks grown by one patch in 8 directions."""
    grid = mask.reshape(-1, ROWS, COLS)
    out = grid.copy()
    for dr, dc in itertools.product((-1, 0, 1), repeat=2):
        shifted = np.zeros_like(grid)
        rs = slice(max(0, dr), ROWS + min(0, dr))
        rd = slice(max(0, -dr), ROWS + min(0, -dr))
        cs = slice(max(0, dc), COLS + min(0, dc))
        cd = slice(max(0, -dc), COLS + min(0, -dc))
        shifted[:, rd, cd] = grid[:, rs, cs]
        out |= shifted
    return out.reshape(mask.shape)


def _centroid_patch(mask: np.ndarray) -> int:
    """The patch containing the mean of the mask's patch centres."""
    xy = patch_centres()[mask].mean(0)
    return int(xy[1] // 20) * COLS + int(xy[0] // 20)


def load(folder: Path) -> list[dict]:
    """Clips with tokens (unit-norm prepared per config later), camera, hit step and SAM masks."""
    sam = np.load(folder / "sam_masks.npz")
    sam_masks = sam["coverage"].astype(np.float32) >= PATCH_MIN  # (N, 576)
    sam_offsets = sam["step_offsets"]
    sam_ids = [str(c) for c in sam["clip_ids"]]
    clips = []
    for split in ("train", "val"):
        z = np.load(folder / f"tokens-{split}.npz")
        offs = z["step_offsets"]
        for i, cid in enumerate(str(c) for c in z["clip_ids"]):
            j = sam_ids.index(cid)
            rows = slice(int(offs[i]), int(offs[i + 1]))
            tokens = dequantize(
                torch.from_numpy(z["features"][rows]), torch.from_numpy(z["scales"][rows])
            )
            clips.append(
                {
                    "clip_id": cid,
                    "split": split,
                    # Unit tokens per centring choice, computed once (float16 to save memory).
                    "unit": {c: normalise_tokens(tokens, c).half() for c in GRID["centre"]},
                    "camera": z["camera"][rows],
                    "hit_step": int(z["hit_step"][i]),
                    "sam": sam_masks[int(sam_offsets[j]) : int(sam_offsets[j + 1])],
                }
            )
    return clips


def score(clips: list[dict], cfg: TrackerConfig) -> dict:
    """Pooled metrics of ``hindsight_masks`` under ``cfg`` against SAM."""
    hit = seen = false_vis = empty = 0
    ious, sizes = [], []
    for c in clips:
        feats = c["unit"][cfg.centre].float()
        masks, visible = hindsight_masks(feats, c["camera"], c["hit_step"], cfg)
        sam = c["sam"]
        sam_sees = sam.any(1)
        wide = _dilate(sam)
        for s in range(len(sam)):
            if sam_sees[s]:
                seen += 1
                if visible[s]:
                    hit += int(wide[s, _centroid_patch(masks[s])])
                    inter = (masks[s] & sam[s]).sum()
                    ious.append(inter / max((masks[s] | sam[s]).sum(), 1))
            else:
                empty += 1
                false_vis += int(visible[s])
            if visible[s]:
                sizes.append(int(masks[s].sum()))
    return {
        "hit": hit / max(seen, 1),
        "false_visible": false_vis / max(empty, 1),
        "iou": float(np.mean(ious)) if ious else None,
        "patches": float(np.mean(sizes)) if sizes else None,
        "sam_steps": seen,
        "sam_empty_steps": empty,
    }


def sam_bearing_slope(clips: list[dict]) -> dict:
    """Slope of SAM's centroid bearing change against the camera move (expected about -1)."""
    xs, ys = {0: [], 1: []}, {0: [], 1: []}
    centres = patch_centres()
    for c in clips:
        sam = c["sam"]
        for s in range(1, len(sam)):
            if sam[s].any() and sam[s - 1].any():
                b1 = bearing_of_point(*centres[sam[s]].mean(0))
                b0 = bearing_of_point(*centres[sam[s - 1]].mean(0))
                for axis in (0, 1):
                    cam = float(c["camera"][s - 1, axis])
                    if abs(cam) >= 2.0:
                        xs[axis].append(cam)
                        ys[axis].append(b1[axis] - b0[axis])
    out = {}
    for axis, name in ((0, "pitch"), (1, "yaw")):
        x, y = np.array(xs[axis]), np.array(ys[axis])
        out[name] = round(float((x * y).sum() / (x * x).sum()), 3) if len(x) else None
        out[f"{name}_n"] = len(x)
    return out


def _config(values: dict) -> TrackerConfig:
    margin = values["redetect_margin"]
    fields = {k: v for k, v in values.items() if k != "redetect_margin"}
    return replace(TrackerConfig(), **fields, redetect_sim=values["keep_sim"] + margin)


_TRAIN: list[dict] = []  # set before the pool forks, so workers share it copy-on-write


def _run(values: dict) -> tuple[dict, dict]:
    torch.set_num_threads(1)
    return values, score(_TRAIN, _config(values))


def main() -> None:
    """Grid-search on train, report the best on val, write ``tuning.json`` beside the inputs."""
    folder = Path(sys.argv[1])
    clips = load(folder)
    train = [c for c in clips if c["split"] == "train"]
    val = [c for c in clips if c["split"] == "val"]
    print(f"clips: train {len(train)}, val {len(val)}")
    print("SAM bearing slope (train+val):", sam_bearing_slope(clips))
    print("current defaults, train:", score(train, replace(TrackerConfig(), centre=True)))
    combos = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    _TRAIN[:] = train
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(_run, combos))
    results.sort(key=lambda r: r[1]["hit"] - r[1]["false_visible"], reverse=True)
    print("\nbest on train (hit - false_visible):")
    for values, m in results[:8]:
        print(
            json.dumps(values),
            {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()},
        )
    best = [
        {"config": asdict(_config(v)), "train": m, "val": score(val, _config(v))}
        for v, m in results[:3]
    ]
    print("\nheld-out (val) for the top 3:")
    for b in best:
        print(
            b["config"],
            {k: round(v, 3) if isinstance(v, float) else v for k, v in b["val"].items()},
        )
    (folder / "tuning.json").write_text(
        json.dumps({"best": best, "n_configs": len(combos)}, indent=2)
    )


if __name__ == "__main__":
    main()
