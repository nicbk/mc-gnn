"""Stage 2a: pack the prepared clips' raw files into a few large files.

The Volume serves small files slowly (about 0.6 s each; see the Volume I/O
rules in research/experiment-tracking/run-records-and-caching.md). Extraction
on a GPU container waited on them: in the 2026-10-12 pilot its GPU was idle
more than half the time. This stage reads the ~11,400 small files once, on
cheap CPU containers working in parallel (one per pack), and writes large
files that the GPU containers then read at full speed.

Pack ``j`` holds the prepared clips ``rows[j::n_packs]``, in that order:

- ``packs/pack-JJJ.bin``: each clip's parquet bytes, then its video bytes,
  concatenated;
- ``packs/pack-JJJ.index.json``: per clip, its prepared row and the offset and
  length of each file in the ``.bin``. Written last: it marks the pack as done.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.configs.pack import PackConfig

READ_WORKERS = 16  # Volume reads; more were slower (measured 2026-10-11)


def pack_paths(result_dir: Path, pack: int) -> dict[str, Path]:
    """Where pack ``pack`` keeps its two files."""
    base = result_dir / "packs" / f"pack-{pack:03d}"
    return {"bin": base.with_suffix(".bin"), "index": base.with_suffix(".index.json")}


def _read_raw(row: dict[str, Any], data_root: Path) -> tuple[bytes, bytes]:
    return (data_root / str(row["parquet"])).read_bytes(), (
        data_root / str(row["video"])
    ).read_bytes()


def run_pack(
    cfg: PackConfig, volume_root: Path, prepare_dir: Path, result_dir: Path, pack: int
) -> dict[str, Any]:
    """Pack the raw files of pack ``pack``'s clips; return a summary."""
    paths = pack_paths(result_dir, pack)
    if paths["index"].exists():  # written last: the pack is complete
        entries = json.loads(paths["index"].read_text())
        return {"pack": pack, "n_clips": len(entries), "cached": True}
    paths["bin"].parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = json.loads((prepare_dir / "clips.json").read_text())
    mine = rows[pack :: cfg.n_packs]
    data_root = volume_root / "gamewam"
    started = time.time()

    # Built on local disk, then copied to the Volume as one large file.
    work = tempfile.mkdtemp(prefix=f"pack-{pack:03d}-")
    local = os.path.join(work, "pack.bin")
    entries: list[dict[str, Any]] = []
    offset = 0
    with ThreadPoolExecutor(READ_WORKERS) as readers, open(local, "wb") as f:
        for row, (parquet, video) in zip(
            mine, readers.map(lambda r: _read_raw(r, data_root), mine), strict=True
        ):
            f.write(parquet)
            f.write(video)
            entries.append(
                {
                    "row": row,
                    "parquet": [offset, len(parquet)],
                    "video": [offset + len(parquet), len(video)],
                }
            )
            offset += len(parquet) + len(video)
    read_seconds = time.time() - started
    partial = paths["bin"].with_suffix(".partial")
    shutil.copyfile(local, partial)
    os.replace(partial, paths["bin"])
    shutil.rmtree(work, ignore_errors=True)
    partial = paths["index"].with_suffix(".partial")
    partial.write_text(json.dumps(entries))
    os.replace(partial, paths["index"])
    return {
        "pack": pack,
        "n_clips": len(entries),
        "bytes": offset,
        "read_seconds": round(read_seconds, 1),
        "seconds": round(time.time() - started, 1),
        "cached": False,
    }


def read_pack(result_dir: Path, pack: int) -> list[tuple[dict[str, Any], bytes, bytes]]:
    """Pack ``pack``'s clips, in order, as ``(prepared row, parquet bytes, video bytes)``."""
    paths = pack_paths(result_dir, pack)
    entries = json.loads(paths["index"].read_text())
    blob = paths["bin"].read_bytes()  # one large sequential read
    return [
        (
            e["row"],
            blob[e["parquet"][0] : e["parquet"][0] + e["parquet"][1]],
            blob[e["video"][0] : e["video"][0] + e["video"][1]],
        )
        for e in entries
    ]


def read_index(result_dir: Path, pack: int) -> list[dict[str, Any]]:
    """Pack ``pack``'s index entries (prepared rows and byte ranges), without the data."""
    return json.loads(pack_paths(result_dir, pack)["index"].read_text())
