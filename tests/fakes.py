"""Small fake extract outputs, in exactly the extract stage's shard format."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

STEPS, TICKS, TOKENS, DIM = 8, 4, 6, 32


def write_shards(
    result_dir: Path,
    n_clips: int = 6,
    n_shards: int = 2,
    labels_dir: Path | None = None,
    tokens: int = TOKENS,
) -> None:
    """``n_clips`` random clips over ``n_shards`` shards; the last clip is validation.

    Camera-degree labels (``mcgnn.stages.labels``' format) go to ``labels_dir``,
    by default ``result_dir``.
    """
    labels_dir = labels_dir or result_dir
    (labels_dir / "shards").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    (result_dir / "shards").mkdir(parents=True, exist_ok=True)
    for shard in range(n_shards):
        clips = list(range(shard, n_clips, n_shards))
        n = len(clips) * STEPS
        base = result_dir / "shards" / f"shard-{shard:03d}"
        np.save(f"{base}.features.npy", rng.integers(-127, 128, (n, tokens, DIM), dtype=np.int8))
        np.save(f"{base}.scales.npy", rng.random((n, tokens)).astype(np.float16) / 10)
        degrees = rng.uniform(-10, 10, (n, TICKS, 2)).astype(np.float32)
        np.save(labels_dir / "shards" / f"shard-{shard:03d}.camera_deg.npy", degrees)
        np.savez(
            f"{base}.labels.npz",
            buttons=rng.integers(0, 8641, (n, TICKS)).astype(np.int16),
            camera=rng.integers(0, 121, (n, TICKS)).astype(np.int16),
            gui_open=rng.integers(0, 2, n).astype(np.uint8),
            clip_ids=np.array([f"x-{c:06d}" for c in clips]),
            events=np.array(["craft_item:crafting_table"] * len(clips)),
            is_val=np.array([c == n_clips - 1 for c in clips]),
            starts=np.arange(len(clips), dtype=np.int64) * STEPS,
            n_steps=np.full(len(clips), STEPS, dtype=np.int64),
        )
