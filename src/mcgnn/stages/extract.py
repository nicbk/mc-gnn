"""Stage 2: encode every prepared clip into 8-bit patch tokens, one shard at a time.

The clips are split into ``FeatureConfig.n_shards`` shards, each run on its
own GPU container, so wall time divides by ``n_shards``. Shard ``k`` takes the
raw-clip packs ``k, k + n_shards, …`` written by ``mcgnn.stages.pack``, so
``n_shards`` must divide the number of packs. Per shard, a three-step pipeline
keeps the GPU fed:

1. **read** the shard's packs from the Volume: a few large files, which the
   Volume serves fast (reading the clips' small files directly left the GPU
   idle more than half the time; Volume I/O rules in
   research/experiment-tracking/run-records-and-caching.md);
2. **decode** on a process pool: video decoding, with FFmpeg on a single thread
   per process (its default threading leaked native threads until the
   container ran out of memory), and action conversion to VPT labels;
3. **encode** on the GPU, frames batched across clips, then quantise to int8.

Each shard writes into ``<result_dir>/shards/``, in a few large files, which
is what the Volume reads fast:

- ``shard-KKK.features.npy``: ``(N_steps, 576, D)`` int8 tokens, one row per
  5 Hz decision step, for the frame at the start of that step;
- ``shard-KKK.scales.npy``: ``(N_steps, 576)`` fp16, one scale per token
  (``mcgnn.features.quantize``);
- ``shard-KKK.labels.npz``: per step ``buttons`` and ``camera``
  ``(N_steps, ticks)`` int16 VPT classes and ``gui_open`` ``(N_steps,)``; per
  clip ``clip_ids``, ``events``, ``is_val``, ``starts`` and ``n_steps``.

The arrays are built on the container's local disk and copied to the Volume
when complete; the labels file is written last and marks the shard as done,
so a restarted shard redoes only unfinished work.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.features.encoders import TOKENS_PER_STEP, FrozenEncoder
from mcgnn.features.quantize import quantize
from mcgnn.stages.pack import read_index, read_pack

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from mcgnn.configs.extract import FeatureConfig

PACK_READERS = 2  # threads reading the shard's packs (each ~67 MB)
GPU_BATCH = 64  # frames per encoder call
GUI_STATE_COLUMN = 5  # observation.state = [pitch, yaw, cursor_x, cursor_y, hotbar, is_gui_open]

_codec: Any = None  # one VPTActionCodec per decode process (see _init_decoder)


def shard_paths(result_dir: Path, shard: int) -> dict[str, Path]:
    """Where shard ``shard`` keeps its three files."""
    base = result_dir / "shards" / f"shard-{shard:03d}"
    return {
        "features": base.with_suffix(".features.npy"),
        "scales": base.with_suffix(".scales.npy"),
        "labels": base.with_suffix(".labels.npz"),
    }


def _init_decoder() -> None:
    global _codec  # per-process state, built once in each decode worker
    from mcgnn.actions import VPTActionCodec

    _codec = VPTActionCodec()


def _decode_clip(parquet: bytes, video: bytes, ticks: int) -> dict[str, Any] | None:
    """Decode one clip in a worker process; None if frame and label counts differ.

    Returns the frames starting each decision step, ``(S, 360, 640, 3)`` uint8,
    and per-step labels: ``buttons``/``camera`` ``(S, ticks)`` int16 and
    ``gui_open`` ``(S,)`` uint8.
    """
    import av
    import pandas as pd

    from mcgnn.actions import gamewam_to_env

    table = pd.read_parquet(io.BytesIO(parquet))
    actions = np.stack(list(table["action"])).astype(np.float32)  # (T, 22)
    state = np.stack(list(table["observation.state"])).astype(np.float32)  # (T, 6)
    kept: list[np.ndarray] = []  # the frame starting each decision step
    n_frames = 0
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"  # FFmpeg's default threading leaked threads
        stream.thread_count = 1
        # Every frame must be decoded, but only the encoded ones are converted to RGB.
        for frame in container.decode(stream):
            if n_frames % ticks == 0:
                kept.append(frame.to_ndarray(format="rgb24"))
            n_frames += 1
    if n_frames != len(actions):
        return None
    n_steps = n_frames // ticks
    buttons, camera = _codec.env_to_policy(gamewam_to_env(actions[: n_steps * ticks]))
    step_frames = np.arange(n_steps) * ticks
    return {
        "frames": np.stack(kept[:n_steps]),
        "buttons": buttons.astype(np.int16).reshape(n_steps, ticks),
        "camera": camera.astype(np.int16).reshape(n_steps, ticks),
        "gui_open": (state[step_frames, GUI_STATE_COLUMN] >= 0.5).astype(np.uint8),
    }


def run_shard(
    cfg: FeatureConfig,
    pack_dir: Path,
    n_packs: int,
    result_dir: Path,
    shard: int,
    device: torch.device,
    decode_workers: int,
) -> dict[str, Any]:
    """Encode shard ``shard`` of the clips packed under ``pack_dir``; return a summary."""
    import multiprocessing as mp

    paths = shard_paths(result_dir, shard)
    if paths["labels"].exists():  # written last: the shard is complete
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
    mine = [e["row"] for p in packs for e in read_index(pack_dir, p)]
    ticks = cfg.ticks_per_step
    max_steps = sum(int(r["length"]) // ticks for r in mine)
    started = time.time()

    encoder = FrozenEncoder(cfg.encoder, device)
    encoder_loaded = time.time()
    work = tempfile.mkdtemp(prefix=f"shard-{shard:03d}-")
    features: np.memmap | None = None
    scales = np.zeros((max_steps, TOKENS_PER_STEP), dtype=np.float16)
    buttons = np.zeros((max_steps, ticks), dtype=np.int16)
    camera = np.zeros((max_steps, ticks), dtype=np.int16)
    gui_open = np.zeros(max_steps, dtype=np.uint8)
    clip_ids: list[str] = []
    events: list[str] = []
    is_val: list[bool] = []
    starts: list[int] = []
    n_steps: list[int] = []
    skipped: list[str] = []
    pending: list[np.ndarray] = []  # frames waiting for the GPU, in step order
    written = 0  # steps already encoded
    cursor = 0  # steps assigned so far

    def encode(flush_all: bool) -> None:
        nonlocal features, written, pending
        while pending and (flush_all or sum(len(p) for p in pending) >= GPU_BATCH):
            batch = np.concatenate(pending)
            take, rest = batch[:GPU_BATCH], batch[GPU_BATCH:]
            pending = [rest] if len(rest) else []
            q, s = quantize(encoder.patch_tokens(take))
            if features is None:
                features = np.lib.format.open_memmap(
                    os.path.join(work, "features.npy"),
                    mode="w+",
                    dtype=np.int8,
                    shape=(max_steps, TOKENS_PER_STEP, q.shape[-1]),
                )
            features[written : written + len(take)] = q.cpu().numpy()
            scales[written : written + len(take)] = s.cpu().numpy()
            written += len(take)

    spawn = mp.get_context("spawn")  # clean workers: no CUDA state, no inherited threads
    with (
        ThreadPoolExecutor(max_workers=PACK_READERS) as readers,
        ProcessPoolExecutor(
            decode_workers, mp_context=spawn, initializer=_init_decoder
        ) as decoders,
    ):
        # The shard's packs (~0.5 GB in all) are read in the background, two at a time.
        pack_reads = deque(readers.submit(read_pack, pack_dir, p) for p in packs)
        clips: deque[tuple[dict[str, Any], bytes, bytes]] = deque()
        decodes: deque[tuple[dict[str, Any], Future[dict[str, Any] | None]]] = deque()
        while True:
            while len(decodes) < 2 * decode_workers and (clips or pack_reads):
                if not clips:
                    clips.extend(pack_reads.popleft().result())
                    continue
                row, parquet, video = clips.popleft()
                decodes.append((row, decoders.submit(_decode_clip, parquet, video, ticks)))
            if not decodes:
                break
            row, done = decodes.popleft()
            clip = done.result()
            if clip is None:
                skipped.append(str(row["clip_id"]))
                continue
            s = len(clip["frames"])
            buttons[cursor : cursor + s] = clip["buttons"]
            camera[cursor : cursor + s] = clip["camera"]
            gui_open[cursor : cursor + s] = clip["gui_open"]
            clip_ids.append(str(row["clip_id"]))
            events.append(str(row["event_key"]))
            is_val.append(bool(row["is_validation"]))
            starts.append(cursor)
            n_steps.append(s)
            cursor += s
            pending.append(clip["frames"])
            encode(flush_all=False)
        encode(flush_all=True)

    # Copy the finished arrays to the Volume as large files; labels last.
    if features is None or written != cursor:
        raise RuntimeError(f"shard {shard}: encoded {written} of {cursor} steps")
    encoded = time.time()
    for name, array in (("features", features[:cursor]), ("scales", scales[:cursor])):
        partial = paths[name].with_suffix(".partial")
        with partial.open("wb") as f:
            np.save(f, array)
        os.replace(partial, paths[name])
    del features
    shutil.rmtree(work, ignore_errors=True)
    partial = paths["labels"].with_suffix(".partial")
    with partial.open("wb") as f:
        np.savez(
            f,
            buttons=buttons[:cursor],
            camera=camera[:cursor],
            gui_open=gui_open[:cursor],
            clip_ids=np.array(clip_ids),
            events=np.array(events),
            is_val=np.array(is_val, dtype=np.bool_),
            starts=np.array(starts, dtype=np.int64),
            n_steps=np.array(n_steps, dtype=np.int64),
        )
    os.replace(partial, paths["labels"])
    return {
        "shard": shard,
        "n_clips": len(clip_ids),
        "n_steps": cursor,
        "skipped_mismatched": skipped,
        "seconds": round(time.time() - started, 1),
        # Where the time went: loading the encoder, reading, decoding and
        # encoding (overlapped), and writing the shard to the Volume.
        "encoder_load_seconds": round(encoder_loaded - started, 1),
        "encode_seconds": round(encoded - encoder_loaded, 1),
        "write_seconds": round(time.time() - encoded, 1),
        "cached": False,
    }


def main() -> None:
    """Script entry point: ``python -m mcgnn.stages.extract <args.json>``.

    The arguments file holds ``config`` (FeatureConfig fields), ``pack_dir``,
    ``n_packs``, ``result_dir``, ``shard``, ``device`` and
    ``decode_workers``; the summary is written to ``summary_path``. Running as
    a script gives the spawned decode workers an ordinary ``__main__`` (this
    module) to re-import, rather than whatever launched the shard (on Modal,
    its own container entrypoint).
    """
    import sys
    from pathlib import Path

    import torch

    from mcgnn.configs.extract import FeatureConfig

    args = json.loads(Path(sys.argv[1]).read_text())
    summary = run_shard(
        FeatureConfig(**args["config"]),
        Path(args["pack_dir"]),
        int(args["n_packs"]),
        Path(args["result_dir"]),
        int(args["shard"]),
        torch.device(args["device"]),
        int(args["decode_workers"]),
    )
    Path(args["summary_path"]).write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
