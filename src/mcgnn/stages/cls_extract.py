"""DINOv3's CLS token for every cached decision step, aligned to an existing feature cache.

The proposal's experiments read DINOv3's CLS token as the base transformer's
first token (user, 2026-11-03). The cached features (``mcgnn.stages.extract``)
kept only the 576 patch tokens, so this stage runs the same encoder over the
same frames once more and keeps the CLS alone. The cached patches, and
everything keyed on them, stay as they are.

One shard at a time, in exactly the extraction's order: the same packs of the
shard (``k, k + n_shards, …``), the same clips decoded by the same function
(``extract._decode_clip``; a clip whose frame and label counts differ is
skipped by both), the same frame at the start of each decision step, the same
encoder call (``features.cls.cls_and_patches``) and the same int8 quantisation.

**Checked before anything is written**, so a misaligned cache is never stored,
and each check stops the shard as soon as it can fail, so a mismatch costs
seconds of GPU time, not the shard:

- each clip and its step count, as it is decoded, equal the extraction's
  labels file at that position;
- the patches re-encoded for the first ``CHECK_BATCHES`` batches equal the
  cached ones: at least ``MIN_EQUAL`` of the int8 values identical (the
  encoder runs in bfloat16; the same GPU type and batches should give the
  same values), checked right after those batches.

Writes into ``<result_dir>/shards/``, in the patches' own format with one token:

- ``shard-KKK.cls.npy``: ``(N_steps, 1, D)`` int8, row ``i`` the CLS of the
  extraction's step ``i``;
- ``shard-KKK.cls_scales.npy``: ``(N_steps, 1)`` fp16;
- ``shard-KKK.cls.json``: the checks' results, written last as the shard's
  completion marker (a restarted shard redoes only unfinished work).

Run as a script, as the extraction is (``python -m mcgnn.stages.cls_extract
<args.json>``), so the spawned decode workers have an ordinary ``__main__``.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.features.cls import cls_and_patches
from mcgnn.features.encoders import FrozenEncoder
from mcgnn.features.quantize import quantize
from mcgnn.stages.extract import GPU_BATCH, PACK_READERS, _decode_clip, _init_decoder, shard_paths
from mcgnn.stages.pack import read_pack

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from mcgnn.configs.extract import FeatureConfig

CHECK_BATCHES = 4  # leading GPU batches whose re-encoded patches are compared with the cache
MIN_EQUAL = 0.99  # share of int8 patch values that must equal the cache's


def cls_paths(result_dir: Path, shard: int) -> dict[str, Path]:
    """Where shard ``shard`` keeps its CLS files."""
    base = result_dir / "shards" / f"shard-{shard:03d}"
    return {
        "cls": base.with_suffix(".cls.npy"),
        "scales": base.with_suffix(".cls_scales.npy"),
        "marker": base.with_suffix(".cls.json"),
    }


def run_shard(
    cfg: FeatureConfig,
    pack_dir: Path,
    n_packs: int,
    extract_dir: Path,
    result_dir: Path,
    shard: int,
    device: torch.device,
    decode_workers: int,
) -> dict[str, Any]:
    """The CLS of every step of extraction shard ``shard`` (module docstring); a summary."""
    import multiprocessing as mp

    out = cls_paths(result_dir, shard)
    if out["marker"].exists():  # written last: the shard is complete
        return {**json.loads(out["marker"].read_text()), "cached": True}
    cached = shard_paths(extract_dir, shard)
    with np.load(cached["labels"]) as z:
        want_clips = [str(c) for c in z["clip_ids"]]
        want_steps = [int(n) for n in z["n_steps"]]
    stored = np.load(cached["features"], mmap_mode="r")  # (N_steps, 576, D) int8
    n_total = sum(want_steps)
    if stored.shape[0] != n_total:
        raise ValueError(f"shard {shard}: {stored.shape[0]} cached steps, labels say {n_total}")
    started = time.time()
    encoder = FrozenEncoder(cfg.encoder, device)
    cls = np.zeros((n_total, 1, stored.shape[2]), dtype=np.int8)
    scales = np.zeros((n_total, 1), dtype=np.float16)
    clips: list[str] = []
    steps: list[int] = []
    pending: list[np.ndarray] = []  # frames waiting for the GPU, in step order
    written = 0
    batches = 0
    equal = compared = 0
    max_diff = 0

    def check_patches() -> float:
        """The share of re-encoded patch values equal to the cache's; raises below ``MIN_EQUAL``."""
        share = equal / max(compared, 1)
        if share < MIN_EQUAL:
            raise RuntimeError(
                f"shard {shard}: re-encoded patches match the cache on {share:.4f} of values "
                f"(at least {MIN_EQUAL} needed; largest difference {max_diff})"
            )
        return share

    def encode(flush_all: bool) -> None:
        nonlocal written, pending, batches, equal, compared, max_diff
        while pending and (flush_all or sum(len(p) for p in pending) >= GPU_BATCH):
            batch = np.concatenate(pending)
            take, rest = batch[:GPU_BATCH], batch[GPU_BATCH:]
            pending = [rest] if len(rest) else []
            c, patches = cls_and_patches(encoder, take)
            if batches < CHECK_BATCHES:  # the alignment check (module docstring)
                q_patch, _ = quantize(patches)
                mine = q_patch.cpu().numpy().astype(np.int16)
                theirs = np.asarray(stored[written : written + len(take)]).astype(np.int16)
                equal += int((mine == theirs).sum())
                compared += mine.size
                max_diff = max(max_diff, int(np.abs(mine - theirs).max()))
            q, s = quantize(c[:, None])  # (n, 1, D) int8, (n, 1) fp16: the patches' format
            cls[written : written + len(take)] = q.cpu().numpy()
            scales[written : written + len(take)] = s.cpu().numpy()
            written += len(take)
            batches += 1
            if batches == CHECK_BATCHES:
                check_patches()  # now, not after the whole shard has been paid for

    packs = list(range(shard, n_packs, cfg.n_shards))
    spawn = mp.get_context("spawn")
    with (
        ThreadPoolExecutor(max_workers=PACK_READERS) as readers,
        ProcessPoolExecutor(
            decode_workers, mp_context=spawn, initializer=_init_decoder
        ) as decoders,
    ):
        pack_reads = deque(readers.submit(read_pack, pack_dir, p) for p in packs)
        queued: deque[tuple[dict[str, Any], bytes, bytes]] = deque()
        decodes: deque[tuple[dict[str, Any], Future[dict[str, Any] | None]]] = deque()
        while True:
            while len(decodes) < 2 * decode_workers and (queued or pack_reads):
                if not queued:
                    queued.extend(pack_reads.popleft().result())
                    continue
                row, parquet, video = queued.popleft()
                decodes.append(
                    (row, decoders.submit(_decode_clip, parquet, video, cfg.ticks_per_step))
                )
            if not decodes:
                break
            row, done = decodes.popleft()
            clip = done.result()
            if clip is None:  # skipped by the extraction too (its labels hold no such clip)
                continue
            at = len(clips)
            clips.append(str(row["clip_id"]))
            steps.append(len(clip["frames"]))
            if at >= len(want_clips) or (clips[at], steps[at]) != (want_clips[at], want_steps[at]):
                raise RuntimeError(
                    f"shard {shard}: clip {at} is {clips[at]} with {steps[at]} steps; clips or "
                    "step counts differ from the extraction's"
                )
            pending.append(clip["frames"])
            encode(flush_all=False)
        encode(flush_all=True)
    if clips != want_clips or steps != want_steps:  # e.g. clips missing at the end
        raise RuntimeError(f"shard {shard}: clips or step counts differ from the extraction's")
    share = check_patches()  # again, for a shard of fewer than CHECK_BATCHES batches
    result_dir.joinpath("shards").mkdir(parents=True, exist_ok=True)
    for name, array in (("cls", cls), ("scales", scales)):
        partial = out[name].with_suffix(".partial")
        with partial.open("wb") as f:
            np.save(f, array)
        os.replace(partial, out[name])
    summary = {
        "shard": shard,
        "n_clips": len(clips),
        "n_steps": written,
        "patch_values_compared": compared,
        "patch_values_equal_share": round(share, 6),
        "patch_max_difference": max_diff,
        "seconds": round(time.time() - started, 1),
    }
    out["marker"].write_text(json.dumps(summary))  # last: the shard is complete
    return {**summary, "cached": False}


def main() -> None:
    """Script entry point: ``python -m mcgnn.stages.cls_extract <args.json>``.

    The arguments file holds ``config`` (the extraction's FeatureConfig fields),
    ``pack_dir``, ``n_packs``, ``extract_dir``, ``result_dir``, ``shard``,
    ``device`` and ``decode_workers``; the summary goes to ``summary_path``.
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
        Path(args["extract_dir"]),
        Path(args["result_dir"]),
        int(args["shard"]),
        torch.device(args["device"]),
        int(args["decode_workers"]),
    )
    Path(args["summary_path"]).write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
