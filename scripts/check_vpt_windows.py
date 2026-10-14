r"""Check windows cut from raw VPT segments against GameWAM's own clips (network, CPU, free).

For each GameWAM clip given, cut its window with ``mcgnn.data.vpt_windows``
(streaming the raw segment from OpenAI's storage) and compare the window's
last frames, which must be the GameWAM clip, against GameWAM's files:

1. actions, state and validity: must be exactly equal;
2. frames: mean absolute RGB difference per frame between the window's MP4
   and GameWAM's MP4, both decoded with PyAV. Both are lossy re-encodes of the
   same raw frames, so small differences are expected. The same measure at
   frame offsets of ±1 and ±2 must be larger, which shows the frames are
   aligned rather than merely similar;
3. the extract stage's decoding (``mcgnn.stages.extract._decode_clip``) of
   the window and of the GameWAM clip: buttons, camera classes and menu flags
   of the clip's 24 decision steps must be equal.

Usage::

    uv run --no-sync python scripts/check_vpt_windows.py \
        --cache-dir <dir for GameWAM files> --out-dir <dir for the windows> \
        75858 31162 36943 79238 71914 53638 32118

``--split`` names the GameWAM split of the episodes (default ``7xx``; the
window stage draws from every split, ``mcgnn.stages.windows``).

Exits non-zero if any comparison fails. Clips whose segment is no longer
served (HTTP 404) are reported and skipped.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

from mcgnn.configs.prepare import GAMEWAM_REVISION
from mcgnn.data import gamewam
from mcgnn.data.vpt_windows import SourceClip, VptWindow, cut_window
from mcgnn.data.vpt_windows.segments import HttpRangeFile, segment_urls
from mcgnn.data.vpt_windows.video import decode_rgb, window_frames

DEFAULT_SPLIT = "7xx"
TICKS = 4  # FeatureConfig.ticks_per_step
SHIFTS = (-2, -1, 1, 2)  # frame offsets that must match worse than 0


def _download(repo_path: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            gamewam.REPO_ID,
            repo_path,
            repo_type="dataset",
            revision=GAMEWAM_REVISION,
            cache_dir=str(cache_dir),
        )
    )


def _rows(split: str, cache_dir: Path, wanted: set[int]) -> dict[int, dict]:
    path = _download(f"vpt_event/{split}/meta/episodes.jsonl", cache_dir)
    rows = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if int(row["episode_index"]) in wanted:
                rows[int(row["episode_index"])] = row
    return rows


def _columns(parquet: bytes | Path) -> dict[str, np.ndarray]:
    table = pd.read_parquet(parquet if isinstance(parquet, Path) else io.BytesIO(parquet))
    return {name: np.stack(list(table[name])) for name in (
        "action", "observation.state", "observation.state_field_valid",
        "observation.state_dim_is_pad",
    )}  # fmt: skip


def _frame_diffs(window_rgb: np.ndarray, clip_rgb: np.ndarray, start: int) -> dict[int, float]:
    """Mean |window - clip| over the clip's frames, at each offset of the window's frames."""
    out = {}
    n = len(clip_rgb)
    for shift in (0, *SHIFTS):
        lo, hi = max(0, -shift - start), min(n, len(window_rgb) - start - shift)
        a = window_rgb[start + shift + lo : start + shift + hi].astype(np.int16)
        out[shift] = float(np.abs(a - clip_rgb[lo:hi].astype(np.int16)).mean())
    return out


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two equally shaped uint8 frame stacks."""
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _forced_frames(actions: np.ndarray, raw_frames: np.ndarray) -> int:
    """Window frames kept only because an event happens there.

    A frame with an all-zero action is null; GameWAM keeps it only if one of
    the two raw frames before it was not null (those are kept, so they are in
    the window) or an event forces it.
    """
    active = {int(f) for f, a in zip(raw_frames, actions, strict=True) if np.any(a != 0)}
    return sum(
        1
        for f, a in zip(raw_frames, actions, strict=True)
        if not np.any(a != 0) and not ({int(f) - 1, int(f) - 2} & active)
    )


def check(source: SourceClip, row: dict, cache_dir: Path, out_dir: Path) -> dict:
    """Cut one window and compare it with its GameWAM clip; return the measurements."""
    from mcgnn.stages import extract

    clip = gamewam.Clip(source.split, source.episode_index, source.event_key, source.raw_file_name,
                        source.length)  # fmt: skip
    parquet_path = _download(clip.parquet_path, cache_dir)
    video_path = _download(clip.video_path, cache_dir)
    reference = pd.read_parquet(parquet_path)
    started = time.time()
    raw_video = HttpRangeFile(segment_urls(source.raw_file_name).video)
    window: VptWindow = cut_window(
        source,
        video=raw_video,
        task_index=int(reference["task_index"].iloc[0]),
        coarse_task_index=int(reference["coarse_task_index"].iloc[0]),
    )
    seconds = time.time() - started
    target = out_dir / window.clip.clip_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "episode.parquet").write_bytes(window.parquet)
    (target / "episode.mp4").write_bytes(window.video)
    (target / "record.json").write_text(json.dumps(window.record, indent=1))

    start = window.plan.clip_start
    mine, theirs = _columns(window.parquet), _columns(parquet_path)
    equal = {
        name: bool(np.array_equal(mine[name][start:], theirs[name]))
        for name in theirs
    }  # fmt: skip
    window_rgb, clip_rgb = decode_rgb(window.video), decode_rgb(str(video_path))
    diffs = _frame_diffs(window_rgb, clip_rgb, start)
    # The raw frames themselves (decoded, cursor drawn, not re-encoded): how far
    # each lossy re-encode is from them.
    raw_rgb = np.stack(list(window_frames(
        raw_video, window.plan.clip_frames, window.cursors[start:]
    )))  # fmt: skip
    per_frame = np.abs(window_rgb[start:].astype(np.int16) - clip_rgb.astype(np.int16)).mean(
        axis=(1, 2, 3)
    )

    extract._init_decoder()
    decoded_window = extract._decode_clip(window.parquet, window.video, TICKS)
    decoded_clip = extract._decode_clip(parquet_path.read_bytes(), video_path.read_bytes(), TICKS)
    if decoded_window is None or decoded_clip is None:
        raise ValueError("_decode_clip found frame and label counts that differ")
    steps = len(decoded_clip["buttons"])
    # Earlier events of the same key inside the clip: GameWAM's list, in window frames.
    in_clip = [
        (t, i) for t, i in zip(
            window.record["pre_anchor_event_times"],
            window.record["pre_anchor_event_frame_idxs_in_clip"],
            strict=True,
        )
        if i >= start
    ]  # fmt: skip
    expected = list(zip(
        row["pre_anchor_event_times"],
        [i + start for i in row["pre_anchor_event_frame_idxs_in_clip"]],
        strict=True,
    ))  # fmt: skip
    pre_anchor_equal = in_clip == expected
    decode_equal = {
        key: bool(np.array_equal(decoded_window[key][-steps:], decoded_clip[key]))
        for key in ("buttons", "camera", "gui_open")
    }
    return {
        "clip": source.clip_id,
        "window": window.clip.clip_id,
        "event": source.event_key,
        "window_frames": window.clip.length,
        "raw_span": [window.record["raw_frame_first"], window.record["raw_frame_last"]],
        "raw_skipped": window.record["raw_frames_skipped"],
        "columns_equal": equal,
        "pixel_mad_aligned": round(diffs[0], 3),
        "pixel_mad_max_frame": round(float(per_frame.max()), 3),
        "pixel_mad_shifted": {s: round(d, 3) for s, d in diffs.items() if s != 0},
        "pixel_mad_raw_vs_gamewam": round(_mad(raw_rgb, clip_rgb), 3),
        "pixel_mad_raw_vs_window": round(_mad(raw_rgb, window_rgb[start:]), 3),
        "gui_frames": int((theirs["observation.state"][:, 5] > 0.5).sum()),
        "decode_steps": steps,
        "decode_equal": decode_equal,
        "pre_anchor_equal": pre_anchor_equal,
        "pre_anchor_events": len(row["pre_anchor_event_times"]),
        "forced_frames_in_clip": _forced_frames(mine["action"][start:], window.plan.clip_frames),
        "decoded_window_steps": len(decoded_window["buttons"]),
        "bytes_downloaded": window.bytes_downloaded,
        "mp4_bytes": len(window.video),
        "seconds": round(seconds, 1),
    }


def _passed(result: dict) -> bool:
    aligned = result["pixel_mad_aligned"]
    return (
        all(result["columns_equal"].values())
        and all(result["decode_equal"].values())
        and result["pre_anchor_equal"]
        and all(aligned < shifted for shifted in result["pixel_mad_shifted"].values())
    )


def main() -> int:
    """Check every clip given on the command line; print one JSON line per clip."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episodes", type=int, nargs="+", help="GameWAM episode indices")
    parser.add_argument("--split", default=DEFAULT_SPLIT, choices=gamewam.SPLITS)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = _rows(args.split, args.cache_dir, set(args.episodes))
    failures = skipped = 0
    for episode in args.episodes:
        source = SourceClip.from_row(args.split, rows[episode])
        try:
            result = check(source, rows[episode], args.cache_dir, args.out_dir)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            print(json.dumps({"clip": source.clip_id, "skipped": "HTTP 404"}))
            skipped += 1
            continue
        except Exception as error:  # report it as a failure and check the other clips
            print(json.dumps({"clip": source.clip_id, "failed": repr(error)}), flush=True)
            failures += 1
            continue
        result["passed"] = _passed(result)
        failures += not result["passed"]
        print(json.dumps(result), flush=True)
    print(f"{len(args.episodes)} clips: {skipped} skipped (segment gone), {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
