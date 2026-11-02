"""Longer windows (e.g. 30 s) cut from the raw VPT segments, in GameWAM's clip format.

GameWAM's ``vpt_event`` clips are 96 frames (4.8 s) ending 8 frames after a
game event. For tasks that take longer (crafting chains, obsidian), this
package cuts a longer window from the clip's raw OpenAI VPT segment, ending
exactly where the GameWAM clip ends, and writes it as GameWAM writes a clip:
a parquet table of actions and state plus an H.264 MP4. The project's pack →
extract → labels stages then process windows like clips (decision:
features/system2-graph/e5-design.md, "Window length", option 3).

The conversion reproduces GameWAM's own code (``ticks``: actions, state,
null frames, events; ``window``: null-frame filter and clip bounds;
``video``: frames and cursor), so a window's last 96 frames are GameWAM's
clip. ``scripts/check_vpt_windows.py`` verifies that against GameWAM's files.

Modules:

- ``segments``: segment URLs; byte-range and streamed reads.
- ``ticks``: raw ticks → GameWAM action/state/null flag/events.
- ``window``: keep mask and the window's raw frames.
- ``video``: frame cutting, cursor drawing, MP4 encoding.
- ``clip_format``: parquet, ids, index records.

Two data files ship with the code, under ``assets/``: GameWAM's event-key
list (which events GameWAM keeps, so which frames are never dropped) and
VPT's cursor sprite. Both shape the windows, so ``assets_digest`` is part of
the window stage's cache key, and the Modal images ship them
(``mcgnn.modal_app.package_ignore``).

Typical use::

    source = SourceClip.from_row("7xx", row)  # a GameWAM episodes.jsonl line
    window = cut_window(source)  # 600 frames, fetched from OpenAI's storage
    (data_root / window.clip.parquet_path).write_bytes(window.parquet)
    (data_root / window.clip.video_path).write_bytes(window.video)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.data.vpt_windows.clip_format import (
    SourceClip,
    prepared_row,
    window_clip,
    window_episode_record,
    window_parquet,
)
from mcgnn.data.vpt_windows.segments import (
    VPT_BASE_URL,
    HttpRangeFile,
    JsonlLines,
    segment_urls,
)
from mcgnn.data.vpt_windows.ticks import (
    GAMEWAM_BIAS,
    GAMEWAM_WIN_LEN,
    ConvertedTick,
    TickConverter,
)
from mcgnn.data.vpt_windows.video import cut_video, video_frame_count
from mcgnn.data.vpt_windows.window import NULL_TAIL_FRAMES, WindowPlan, keep_mask, plan_window

if TYPE_CHECKING:
    from mcgnn.data.gamewam import Clip

__all__ = [
    "ASSETS_DIR",
    "SourceClip",
    "VptWindow",
    "assets_digest",
    "cut_window",
    "prepared_row",
]

ASSETS_DIR = Path(__file__).parent / "assets"

WINDOW_FRAMES = 600  # 30 s at 20 fps, in GameWAM's frame space (null frames skipped)
# The extract stage cuts a clip into 4-frame decision steps from its first
# frame (FeatureConfig.ticks_per_step). A window starts a multiple of 4 frames
# before its GameWAM clip, so its last steps are exactly the clip's steps.
STEP_FRAMES = 4


def assets_digest() -> str:
    """SHA-256 over the files in ``assets/`` (names and contents), in name order.

    The cache keys hash only ``.py`` sources (``mcgnn.runs.stage_code_hash``),
    so a stage that depends on these files adds this digest to its key.
    """
    digest = hashlib.sha256()
    files = sorted(p for p in ASSETS_DIR.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no asset files under {ASSETS_DIR}")
    for path in files:
        digest.update(path.relative_to(ASSETS_DIR).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class VptWindow:
    """One window, ready to be written beside GameWAM's clips.

    Attributes:
        clip: the window as a ``Clip`` (its id, split, file paths, length).
        parquet: the parquet file's bytes (GameWAM's schema).
        video: the MP4 file's bytes (GameWAM's format).
        record: the window's ``episodes.jsonl`` line (GameWAM's shape plus
            source and raw-frame fields; ``clip_format.window_episode_record``).
        plan: the raw segment frames of the window.
        cursors: per window frame, the menu cursor's top-left pixel or None.
        bytes_downloaded: bytes read per raw file: ``{"video": …, "actions": …}``.
    """

    clip: Clip
    parquet: bytes
    video: bytes
    record: dict[str, Any]
    plan: WindowPlan
    cursors: tuple[tuple[int, int] | None, ...]
    bytes_downloaded: dict[str, int]


def cut_window(
    source: SourceClip,
    n_frames: int = WINDOW_FRAMES,
    *,
    video: Any = None,
    actions: str | None = None,
    base_url: str = VPT_BASE_URL,
    task_index: int = -1,
    coarse_task_index: int = -1,
) -> VptWindow:
    """Cut the ``n_frames`` window ending where GameWAM clip ``source`` ends.

    Args:
        source: the GameWAM clip.
        n_frames: window length in GameWAM's frame space; the segment start
            can make it shorter.
        video: the raw segment MP4 as a local path or seekable file; by
            default read by byte ranges from OpenAI's storage.
        actions: the raw segment JSONL as a local path or URL; by default
            streamed from OpenAI's storage up to the window's last tick.
        base_url: OpenAI's storage root (``segments.VPT_BASE_URL``).
        task_index: GameWAM fine task index to record (``window_parquet``).
        coarse_task_index: GameWAM coarse task index to record.

    Raises:
        urllib.error.HTTPError: the segment is no longer served (404).
        ValueError: the segment does not reproduce the source clip's
            position (its event frame is not kept, or the clip found has a
            different length or anchor than GameWAM recorded).
    """
    urls = segment_urls(source.raw_file_name, base_url)
    video_file = HttpRangeFile(urls.video) if video is None else video
    n_video = video_frame_count(video_file)
    with JsonlLines(actions or urls.actions) as lines:
        ticks = _read_ticks(lines, source.event_anchor_time, n_video)
        actions_bytes = lines.bytes_read

    is_null = np.array([t.is_null for t in ticks], dtype=np.bool_)
    forced = np.array([bool(t.events) for t in ticks], dtype=np.bool_)
    keep = keep_mask(is_null, forced)
    plan = plan_window(keep, source.event_anchor_time, n_frames, step_frames=STEP_FRAMES)
    clip_length = len(plan.clip_frames)
    if plan.anchor - plan.clip_start != GAMEWAM_WIN_LEN - 1 - GAMEWAM_BIAS or (
        clip_length != source.length
    ):
        raise ValueError(
            f"{source.clip_id}: segment gives a {clip_length}-frame clip with the event at "
            f"{plan.anchor - plan.clip_start}; GameWAM has {source.length} frames"
        )

    frames = [int(f) for f in plan.frames]
    parquet = window_parquet(
        np.stack([ticks[f].action for f in frames]),
        np.stack([ticks[f].state for f in frames]),
        np.stack([ticks[f].state_valid for f in frames]),
        episode_index=source.episode_index,
        task_index=task_index,
        coarse_task_index=coarse_task_index,
    )
    cursors = tuple(ticks[f].cursor_px for f in frames)
    video_bytes = cut_video(video_file, plan.frames, cursors)
    clip = dataclasses.replace(window_clip(source, n_frames), length=len(frames))
    earlier_events = [
        (frame, i) for i, frame in enumerate(frames[: plan.anchor])
        if source.event_key in ticks[frame].events
    ]  # fmt: skip
    record = window_episode_record(
        source, clip, plan.anchor, plan.clip_start, plan.frames, earlier_events
    )
    fetched = getattr(video_file, "bytes_fetched", 0)
    return VptWindow(
        clip=clip,
        parquet=parquet,
        video=video_bytes,
        record=record,
        plan=plan,
        cursors=cursors,
        bytes_downloaded={"video": int(fetched), "actions": actions_bytes},
    )


def _read_ticks(lines: JsonlLines, anchor_frame: int, n_video: int) -> list[ConvertedTick]:
    """Convert ticks from the segment start until the GameWAM clip's last frame.

    That is ``BIAS`` kept frames after the anchor, or the end of the segment
    (GameWAM uses ``min(video frames, JSONL lines)`` frames). Lines are parsed
    as GameWAM's ``_load_vpt_jsonl`` does (trailing commas and blank lines
    ignored).
    """
    converter = TickConverter()
    ticks: list[ConvertedTick] = []
    kept_from_anchor = 0
    for line in lines:
        text = line.strip().rstrip(b",")
        if not text:
            continue
        tick = converter.step(json.loads(text))
        ticks.append(tick)
        frame = len(ticks) - 1
        if frame >= anchor_frame:
            # keep[frame] depends only on the last NULL_TAIL_FRAMES + 1 ticks.
            recent = ticks[max(0, frame - NULL_TAIL_FRAMES) :]
            recent_keep = keep_mask(
                np.array([t.is_null for t in recent]), np.array([bool(t.events) for t in recent])
            )
            kept_from_anchor += int(recent_keep[-1])
            if kept_from_anchor == GAMEWAM_BIAS + 1:
                break
        if len(ticks) >= n_video:
            break
    return ticks
