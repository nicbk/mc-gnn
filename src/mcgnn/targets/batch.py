"""Stored targets → training batches: unpacking, training-time noise, device tensors.

Training adds noise so the policy does not depend on hindsight-perfect targets
that System 2 will not match at evaluation. Per window and slot:

- **drop** (probability ``TrainConfig.target_drop``): the slot is emptied for
  the whole window, as when System 2 misses the target;
- **shift** (probability ``TrainConfig.target_shift``): the mask moves by one
  patch in a random direction (screen position and bearing with it), as
  when System 2 points slightly off.

The draws are made by the caller (on the training loop's main thread, from
the epoch's generator) and passed in, so a resumed run draws the same.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import torch

from mcgnn.features.encoders import COLS, ROWS, TOKENS_PER_STEP
from mcgnn.fusion import Targets
from mcgnn.targets.geometry import FOCAL_PX, FRAME_H, FRAME_W, PATCH_PX

STORED = ("kind", "mask", "visible", "has_bearing", "bearing", "age", "screen")
DEG_PER_PATCH = math.degrees(math.atan(PATCH_PX / FOCAL_PX))  # ~4.4° near the centre
SHIFTS = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)])


def draw_noise(
    rng: np.random.Generator, n: int, k: int, p_drop: float, p_shift: float
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Per window and slot: drop flags ``(n, k)`` and (row, col) shifts ``(n, k, 2)``."""
    drop = rng.random((n, k)) < p_drop
    shift = SHIFTS[rng.integers(0, len(SHIFTS), (n, k))]
    shift[rng.random((n, k)) >= p_shift] = 0
    return drop, shift


def window(
    stored: dict[str, np.ndarray],
    rows: slice,
    drop: npt.NDArray[np.bool_] | None = None,
    shift: npt.NDArray[np.int64] | None = None,
) -> dict[str, np.ndarray]:
    """One window's targets, unpacked, with optional noise.

    Args:
        stored: one shard's targets as the targets stage wrote them.
        rows: the window's step rows in that shard.
        drop: ``(K,)`` slots to empty.
        shift: ``(K, 2)`` (row, col) moves, in patches.

    Returns:
        ``STORED`` arrays ``(W, K, ...)`` (masks unpacked to 576 bools) and
        ``cursor`` ``(W, 2)``.
    """
    out = {name: stored[name][rows].copy() for name in STORED if name != "mask"}
    out["mask"] = np.unpackbits(stored["mask"][rows], axis=-1, count=TOKENS_PER_STEP).astype(bool)
    out["cursor"] = stored["cursor"][rows].astype(np.float32)
    if shift is not None:
        for k, (dr, dc) in enumerate(shift):
            if dr == 0 and dc == 0:
                continue
            out["mask"][:, k] = _shift_mask(out["mask"][:, k], int(dr), int(dc))
            vis = out["visible"][:, k]
            out["screen"][vis, k] += (2 * dc * PATCH_PX / FRAME_W, 2 * dr * PATCH_PX / FRAME_H)
            moved = vis & out["has_bearing"][:, k]
            out["bearing"][moved, k] += (dr * DEG_PER_PATCH, dc * DEG_PER_PATCH)
            out["visible"][:, k] &= out["mask"][:, k].any(-1)  # shifted off the grid
    if drop is not None:
        for k in np.nonzero(drop)[0]:
            for name in STORED:
                out[name][:, k] = 0
    return out


def _shift_mask(mask: npt.NDArray[np.bool_], dr: int, dc: int) -> npt.NDArray[np.bool_]:
    """``(W, 576)`` masks moved by (dr, dc) patches on the 18 × 32 grid, zero-filled."""
    grid = mask.reshape(-1, ROWS, COLS)
    out = np.zeros_like(grid)
    if abs(dr) >= ROWS or abs(dc) >= COLS:
        return out.reshape(mask.shape)
    src_r = slice(max(0, -dr), ROWS - max(0, dr))
    dst_r = slice(max(0, dr), ROWS - max(0, -dr))
    src_c = slice(max(0, -dc), COLS - max(0, dc))
    dst_c = slice(max(0, dc), COLS - max(0, -dc))
    out[:, dst_r, dst_c] = grid[:, src_r, src_c]
    return out.reshape(mask.shape)


def stack(windows: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Windows → CPU tensors with a leading batch axis."""
    return {name: torch.from_numpy(np.stack([w[name] for w in windows])) for name in windows[0]}


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[Targets, torch.Tensor]:
    """``(Targets, cursor)`` on ``device`` from a stacked batch."""
    t = {name: batch[name].to(device, non_blocking=True) for name in (*STORED, "cursor")}
    targets = Targets(
        kind=t["kind"].long(),
        mask=t["mask"],
        visible=t["visible"],
        has_bearing=t["has_bearing"],
        bearing=t["bearing"].float(),
        age=t["age"].float(),
        screen=t["screen"].float(),
    )
    return targets, t["cursor"]
