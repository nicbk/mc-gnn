"""Stage 2 (grid variant): DINOv3's CLS plus a 9×16 pooled patch grid for every packed clip.

The graph-contrastive experiment (features/graph-contrastive-training/index.md)
reads 145 tokens per 5 Hz decision step (``mcgnn.features.grid``) instead of
the extract stage's 576 patches, so about 450k steps fit in host memory. It
leaves ``mcgnn.stages.extract`` untouched (its code hash keys every cached
extraction and the trainings built on them) and reuses its decoding: the same
packs, the same ``_decode_clip`` (the frame at the start of each step, and the
VPT action labels), the same int8 quantisation.

Shard ``k`` takes packs ``k, k + n_shards, …`` and writes into
``<result_dir>/shards/``:

- ``shard-KKK.grid.npy``: ``(N_steps, 145, D)`` int8 tokens (CLS first);
- ``shard-KKK.grid_scales.npy``: ``(N_steps, 145)`` fp16, one scale per token;
- ``shard-KKK.labels.npz``: exactly the extract stage's labels file (per step
  ``buttons``, ``camera`` ``(N_steps, ticks)`` int16 and ``gui_open``; per clip
  ``clip_ids``, ``events``, ``is_val``, ``starts``, ``n_steps``), so the
  camera-labels stage (``mcgnn.stages.labels``) runs on this result unchanged.

The labels file is written last and marks the shard as done.

Run as a script (``python -m mcgnn.stages.grid_extract <args.json>``), as the
extract stage is, so the spawned decode workers have an ordinary ``__main__``.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from mcgnn.features.grid import GRID_TOKENS
from mcgnn.stages.extract import GPU_BATCH, PACK_READERS, _decode_clip, _init_decoder
from mcgnn.stages.pack import read_index, read_pack


def grid_paths(result_dir: Path, shard: int) -> dict[str, Path]:
    """Where shard ``shard`` keeps its three files."""
    base = result_dir / "shards" / f"shard-{shard:03d}"
    return {
        "grid": base.with_suffix(".grid.npy"),
        "scales": base.with_suffix(".grid_scales.npy"),
        "labels": base.with_suffix(".labels.npz"),
    }


def run_shard(
    cfg: Any,
    pack_dir: Path,
    n_packs: int,
    result_dir: Path,
    shard: int,
    device: str,
    decode_workers: int,
) -> dict[str, Any]:
    """Encode shard ``shard`` of the clips packed under ``pack_dir``; return a summary.

    ``cfg`` is a ``GridFeatureConfig``. A finished shard (its labels file
    exists) is returned as cached.
    """
    import multiprocessing as mp

    import torch

    from mcgnn.features.encoders import FrozenEncoder
    from mcgnn.features.grid import grid_tokens
    from mcgnn.features.quantize import quantize

    paths = grid_paths(result_dir, shard)
    if paths["labels"].exists():
        with np.load(paths["labels"]) as z:
            return {
                "shard": shard,
                "n_clips": len(z["clip_ids"]),
                "n_steps": int(z["n_steps"].sum()),
                "cached": True,
            }
    if n_packs % cfg.n_shards:
        raise ValueError(f"n_shards={cfg.n_shards} does not divide n_packs={n_packs}")
    paths["labels"].parent.mkdir(parents=True, exist_ok=True)
    packs = list(range(shard, n_packs, cfg.n_shards))
    rows = [e["row"] for p in packs for e in read_index(pack_dir, p)]
    ticks = cfg.ticks_per_step
    max_steps = sum(int(r["length"]) // ticks for r in rows)
    started = time.time()
    encoder = FrozenEncoder(cfg.encoder, torch.device(device))

    tokens: np.ndarray | None = None  # (max_steps, 145, D) int8, created at the first batch
    scales = np.zeros((max_steps, GRID_TOKENS), dtype=np.float16)
    buttons = np.zeros((max_steps, ticks), dtype=np.int16)
    camera = np.zeros((max_steps, ticks), dtype=np.int16)
    gui_open = np.zeros(max_steps, dtype=np.uint8)
    per_clip: dict[str, list] = {
        "clip_ids": [],
        "events": [],
        "is_val": [],
        "starts": [],
        "n_steps": [],
    }
    skipped: list[str] = []
    pending: list[np.ndarray] = []  # frames waiting for the GPU, in step order
    written = cursor = 0

    def encode(flush_all: bool) -> None:
        nonlocal tokens, written, pending
        while pending and (flush_all or sum(len(p) for p in pending) >= GPU_BATCH):
            batch = np.concatenate(pending)
            take, rest = batch[:GPU_BATCH], batch[GPU_BATCH:]
            pending = [rest] if len(rest) else []
            q, s = quantize(grid_tokens(encoder, take))
            if tokens is None:
                tokens = np.zeros((max_steps, GRID_TOKENS, q.shape[-1]), dtype=np.int8)
            tokens[written : written + len(take)] = q.cpu().numpy()
            scales[written : written + len(take)] = s.cpu().numpy()
            written += len(take)

    spawn = mp.get_context("spawn")  # clean workers: no CUDA state, no inherited threads
    with (
        ThreadPoolExecutor(max_workers=PACK_READERS) as readers,
        ProcessPoolExecutor(decode_workers, mp_context=spawn, initializer=_init_decoder) as pool,
    ):
        reads = deque(readers.submit(read_pack, pack_dir, p) for p in packs)
        clips: deque = deque()
        decodes: deque = deque()
        while True:
            while len(decodes) < 2 * decode_workers and (clips or reads):
                if not clips:
                    clips.extend(reads.popleft().result())
                    continue
                row, parquet, video = clips.popleft()
                decodes.append((row, pool.submit(_decode_clip, parquet, video, ticks)))
            if not decodes:
                break
            row, done = decodes.popleft()
            clip = done.result()
            if clip is None:
                skipped.append(str(row["clip_id"]))
                continue
            n = len(clip["frames"])
            buttons[cursor : cursor + n] = clip["buttons"]
            camera[cursor : cursor + n] = clip["camera"]
            gui_open[cursor : cursor + n] = clip["gui_open"]
            per_clip["clip_ids"].append(str(row["clip_id"]))
            per_clip["events"].append(str(row["event_key"]))
            per_clip["is_val"].append(bool(row["is_validation"]))
            per_clip["starts"].append(cursor)
            per_clip["n_steps"].append(n)
            cursor += n
            pending.append(clip["frames"])
            encode(flush_all=False)
        encode(flush_all=True)
    if tokens is None or written != cursor:
        raise RuntimeError(f"shard {shard}: encoded {written} of {cursor} steps")

    for name, array in (("grid", tokens[:cursor]), ("scales", scales[:cursor])):
        partial = paths[name].with_suffix(".partial")
        with partial.open("wb") as f:
            np.save(f, array)
        os.replace(partial, paths[name])
    partial = paths["labels"].with_suffix(".partial")
    with partial.open("wb") as f:
        np.savez(
            f,
            buttons=buttons[:cursor],
            camera=camera[:cursor],
            gui_open=gui_open[:cursor],
            clip_ids=np.array(per_clip["clip_ids"]),
            events=np.array(per_clip["events"]),
            is_val=np.array(per_clip["is_val"], dtype=np.bool_),
            starts=np.array(per_clip["starts"], dtype=np.int64),
            n_steps=np.array(per_clip["n_steps"], dtype=np.int64),
        )
    os.replace(partial, paths["labels"])
    return {
        "shard": shard,
        "n_clips": len(per_clip["clip_ids"]),
        "n_steps": cursor,
        "skipped_mismatched": skipped,
        "seconds": round(time.time() - started, 1),
        "cached": False,
    }


def main() -> None:
    """Script entry point: ``python -m mcgnn.stages.grid_extract <args.json>``."""
    import sys

    from mcgnn.configs.grid_extract import GridFeatureConfig

    args = json.loads(Path(sys.argv[1]).read_text())
    summary = run_shard(
        GridFeatureConfig(**args["config"]),
        Path(args["pack_dir"]),
        int(args["n_packs"]),
        Path(args["result_dir"]),
        int(args["shard"]),
        args["device"],
        int(args["decode_workers"]),
    )
    Path(args["summary_path"]).write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
