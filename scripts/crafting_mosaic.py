"""Side-by-side videos of one trial: the oracle and every arm on the same layout.

For each held-out recipe, reads ``<root>/<run>/held/<recipe>_<k>.mp4`` for the
oracle and each arm at training seed ``SEED`` (trial ``k``, the same layout for
all, ``run_eval.EVAL_SEED + k``) and writes a 3 × 2 grid at half size, every
tile labelled by its run's own caption. Shorter videos hold their last frame
(the outcome banner) until the longest ends.

Usage: ``python scripts/crafting_mosaic.py ROOT OUT_DIR [SEED] [K]``.
"""

import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

from mcgnn.crafting.recipes import HELD_OUT

RUNS = ("oracle", "gps_plain", "gps_slot_ids", "gps_gine", "tconv", "json")
TILE = (320, 180)


def frames(path: Path) -> list[np.ndarray]:
    """Every frame of ``path`` at tile size; a grey tile with no video."""
    if not path.exists():
        return [np.full((TILE[1], TILE[0], 3), 60, np.uint8)]
    with av.open(str(path)) as c:
        return [np.asarray(Image.fromarray(f.to_ndarray(format="rgb24")).resize(TILE))
                for f in c.decode(video=0)]  # fmt: skip


def mosaic(root: Path, out: Path, seed: int, k: int) -> list[Path]:
    """Write one grid video per held-out recipe; returns their paths."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for recipe in HELD_OUT:
        runs = [r if r == "oracle" else f"{r}_s{seed}" for r in RUNS]
        clips = [frames(root / run / "held" / f"{recipe}_{k}.mp4") for run in runs]
        n = max(len(c) for c in clips)
        path = out / f"{recipe}_seed{seed}_trial{k}.mp4"
        with av.open(str(path), "w") as container:
            s = container.add_stream("h264", rate=20)
            s.width, s.height, s.pix_fmt = TILE[0] * 3, TILE[1] * 2, "yuv420p"
            for t in range(n):
                tiles = [c[min(t, len(c) - 1)] for c in clips]
                grid = np.concatenate(
                    [np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0
                )
                for p in s.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
                    container.mux(p)
            for p in s.encode():
                container.mux(p)
        written.append(path)
    return written


if __name__ == "__main__":
    args = sys.argv[1:]
    seed = int(args[2]) if len(args) > 2 else 1
    k = int(args[3]) if len(args) > 3 else 0
    for p in mosaic(Path(args[0]), Path(args[1]), seed, k):
        print(p)
