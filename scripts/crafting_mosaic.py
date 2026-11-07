"""Side-by-side videos of one trial: the oracle and every arm on the same layout.

For each held-out recipe, reads ``<root>/<run>/<group>/<recipe>_<k>.mp4`` for the oracle
and each arm at training seed ``SEED`` (trial ``k``: the same layout for all) and writes a
grid at half size, every tile labelled by its run's own caption. Shorter videos hold
their last frame (the outcome banner) until the longest ends.

v4/v5 run names are ``<arm>_s<seed>`` (5 arms, 3 × 2 grid); with ``FOLD`` given, v6's
``<arm>_f<fold>_s<seed>`` and ``oracle_f<fold>`` (7 arms, 4 × 2 grid).

Usage: ``python scripts/crafting_mosaic.py ROOT OUT_DIR [SEED] [K] [FOLD GROUP]``.
"""

import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

from mcgnn.crafting.recipes import HELD_OUT

RUNS = ("oracle", "gps_plain", "gps_slot_ids", "gps_gine", "tconv", "json")
RUNS_V6 = ("oracle", "gps_plain", "gps_slot_ids", "gps_gine", "tconv_cand", "json",
           "gps_gine_offset", "gps_gine_rwse")  # fmt: skip
TILE = (320, 180)


def frames(path: Path) -> list[np.ndarray]:
    """Every frame of ``path`` at tile size; a grey tile with no video."""
    if not path.exists():
        return [np.full((TILE[1], TILE[0], 3), 60, np.uint8)]
    with av.open(str(path)) as c:
        return [np.asarray(Image.fromarray(f.to_ndarray(format="rgb24")).resize(TILE))
                for f in c.decode(video=0)]  # fmt: skip


def mosaic(root: Path, out: Path, seed: int, k: int, fold: int | None = None,
           group: str = "held") -> list[Path]:  # fmt: skip
    """Write one grid video per held-out recipe that has videos; returns their paths."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if fold is None:
        recipes, names = HELD_OUT, [r if r == "oracle" else f"{r}_s{seed}" for r in RUNS]
    else:
        from mcgnn.crafting.recipes import held_out

        recipes = held_out(fold)
        names = [f"oracle_f{fold}" if r == "oracle" else f"{r}_f{fold}_s{seed}" for r in RUNS_V6]
    cols = (len(names) + 1) // 2
    for recipe in recipes:
        paths = [root / run / group / f"{recipe}_{k}.mp4" for run in names]
        if not any(p.exists() for p in paths):
            continue
        clips = [frames(p) for p in paths]
        n = max(len(c) for c in clips)
        tag = f"_f{fold}_{group}" if fold is not None else ""
        path = out / f"{recipe}{tag}_seed{seed}_trial{k}.mp4"
        with av.open(str(path), "w") as container:
            s = container.add_stream("h264", rate=20)
            s.width, s.height, s.pix_fmt = TILE[0] * cols, TILE[1] * 2, "yuv420p"
            blank = np.full((TILE[1], TILE[0], 3), 60, np.uint8)
            for t in range(n):
                tiles = [c[min(t, len(c) - 1)] for c in clips]
                tiles += [blank] * (2 * cols - len(tiles))
                grid = np.concatenate(
                    [np.concatenate(tiles[:cols], 1), np.concatenate(tiles[cols:], 1)], 0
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
    fold = int(args[4]) if len(args) > 4 else None
    group = args[5] if len(args) > 5 else "held"
    for p in mosaic(Path(args[0]), Path(args[1]), seed, k, fold, group):
        print(p)
