"""Write a window in GameWAM's clip format: its parquet table and its index records.

GameWAM's clip parquet (LeRobot v2.1) has one row per frame and the columns
``observation.state`` (6 × float32), ``observation.state_field_valid`` (6 ×
bool), ``observation.state_dim_is_pad`` (6 × bool, all False), ``action``
(22 × float32), ``timestamp`` (float32 seconds), ``frame_index``,
``episode_index``, ``index``, ``coarse_task_index`` and ``task_index`` (int64),
with the Hugging Face ``datasets`` schema in the file metadata. Windows are
written with the same schema.

**Ids.** A window is filed as a ``mcgnn.data.gamewam.Clip`` in its own split,
the source split plus ``-w<seconds>`` (e.g. ``7xx-w30``), under the source
clip's episode index. So window ``7xx-w30-012345`` is cut around GameWAM clip
``7xx-012345``; its files sit at ``vpt_event/7xx-w30/...``, beside GameWAM's
own layout and never on top of it; and it falls on the same side of the
train/validation split as its source clip (the split is by player).
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from mcgnn.data.gamewam import Clip, is_validation, player_of
from mcgnn.data.vpt_windows.video import FPS

# Hugging Face `datasets` features, as stored in GameWAM's parquet metadata.
_HF_FEATURES = {
    "observation.state": {
        "feature": {"dtype": "float32", "_type": "Value"}, "length": 6, "_type": "Sequence",
    },
    "observation.state_field_valid": {
        "feature": {"dtype": "bool", "_type": "Value"}, "length": 6, "_type": "Sequence",
    },
    "observation.state_dim_is_pad": {
        "feature": {"dtype": "bool", "_type": "Value"}, "length": 6, "_type": "Sequence",
    },
    "action": {
        "feature": {"dtype": "float32", "_type": "Value"}, "length": 22, "_type": "Sequence",
    },
    "timestamp": {"dtype": "float32", "_type": "Value"},
    "frame_index": {"dtype": "int64", "_type": "Value"},
    "episode_index": {"dtype": "int64", "_type": "Value"},
    "index": {"dtype": "int64", "_type": "Value"},
    "coarse_task_index": {"dtype": "int64", "_type": "Value"},
    "task_index": {"dtype": "int64", "_type": "Value"},
}  # fmt: skip


@dataclass(frozen=True)
class SourceClip:
    """The GameWAM clip a window is cut around: its ``episodes.jsonl`` fields used here."""

    split: str  # GameWAM split, e.g. "7xx"
    episode_index: int
    raw_file_name: str  # the raw VPT segment, e.g. "data_7.6_<player>-<hex>-<date>-<time>"
    event_key: str  # e.g. "craft_item:crafting_table"
    event_anchor_time: int  # raw segment frame of the event
    length: int  # frames in the GameWAM clip (96 unless clamped at the segment end)
    tasks: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, split: str, row: dict[str, Any]) -> SourceClip:
        """Read one line of GameWAM's ``vpt_event/<split>/meta/episodes.jsonl``."""
        return cls(
            split=split,
            episode_index=int(row["episode_index"]),
            raw_file_name=str(row["raw_file_name"]),
            event_key=str(row["event_key"]),
            event_anchor_time=int(row["event_anchor_time"]),
            length=int(row["length"]),
            tasks=tuple(str(t) for t in row.get("tasks", ())),
        )

    @property
    def clip_id(self) -> str:
        """GameWAM clip id as ``mcgnn.data.gamewam.Clip`` writes it, e.g. ``7xx-012345``."""
        return f"{self.split}-{self.episode_index:06d}"

    def as_clip(self) -> Clip:
        """The GameWAM clip itself, as ``mcgnn.data.gamewam.load_index`` gives it."""
        return Clip(
            split=self.split,
            episode_index=self.episode_index,
            event_key=self.event_key,
            raw_file_name=self.raw_file_name,
            length=self.length,
        )


def window_split(source_split: str, n_frames: int) -> str:
    """The split windows of ``n_frames`` from ``source_split`` are filed under, e.g. ``7xx-w30``."""
    if n_frames % FPS:
        raise ValueError(f"window length must be whole seconds at {FPS} fps, got {n_frames}")
    return f"{source_split}-w{n_frames // FPS}"


def window_parquet(
    actions: npt.NDArray[np.float32],
    states: npt.NDArray[np.float32],
    state_valid: npt.NDArray[np.bool_],
    episode_index: int,
    task_index: int = -1,
    coarse_task_index: int = -1,
) -> bytes:
    """A window's frames as a parquet file with GameWAM's schema.

    Args:
        actions: ``(W, 22)`` float32 GameWAM action vectors.
        states: ``(W, 6)`` float32 GameWAM state vectors.
        state_valid: ``(W, 6)`` bool state validity.
        episode_index: the window's episode index (its source clip's).
        task_index: index into GameWAM's ``meta/tasks.jsonl`` of the fine
            task; -1 when not known. Copied from the source clip by callers
            that have its parquet.
        coarse_task_index: likewise for the coarse task.

    ``frame_index`` counts the window's frames from 0, ``timestamp`` is
    ``frame_index / 20`` s, and ``index`` (a dataset-wide running row number in
    LeRobot) equals ``frame_index``: windows are not part of GameWAM's table.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(actions)
    if actions.shape != (n, 22) or states.shape != (n, 6) or state_valid.shape != (n, 6):
        raise ValueError(
            f"expected (W, 22), (W, 6), (W, 6); got {actions.shape}, {states.shape}, "
            f"{state_valid.shape}"
        )
    frame_index = np.arange(n, dtype=np.int64)

    def fixed(values: npt.NDArray[Any], width: int, kind: pa.DataType) -> pa.Array:
        flat = pa.array(np.ascontiguousarray(values).reshape(-1), type=kind)
        return pa.FixedSizeListArray.from_arrays(flat, width)

    columns = {
        "observation.state": fixed(states.astype(np.float32), 6, pa.float32()),
        "observation.state_field_valid": fixed(state_valid.astype(np.bool_), 6, pa.bool_()),
        "observation.state_dim_is_pad": fixed(np.zeros((n, 6), np.bool_), 6, pa.bool_()),
        "action": fixed(actions.astype(np.float32), 22, pa.float32()),
        "timestamp": pa.array((frame_index / FPS).astype(np.float32)),
        "frame_index": pa.array(frame_index),
        "episode_index": pa.array(np.full(n, episode_index, dtype=np.int64)),
        "index": pa.array(frame_index),
        "coarse_task_index": pa.array(np.full(n, coarse_task_index, dtype=np.int64)),
        "task_index": pa.array(np.full(n, task_index, dtype=np.int64)),
    }
    table = pa.table(columns).replace_schema_metadata(
        {"huggingface": json.dumps({"info": {"features": _HF_FEATURES}})}
    )
    out = io.BytesIO()
    pq.write_table(table, out)
    return out.getvalue()


def window_clip(source: SourceClip, n_frames: int) -> Clip:
    """The window around ``source``, filed as a GameWAM clip of its own split."""
    return Clip(
        split=window_split(source.split, n_frames),
        episode_index=source.episode_index,
        event_key=source.event_key,
        raw_file_name=source.raw_file_name,
        length=n_frames,
    )


def window_episode_record(
    source: SourceClip,
    clip: Clip,
    anchor_in_window: int,
    clip_start_in_window: int,
    raw_frames: npt.NDArray[np.int64],
    pre_anchor_events: list[tuple[int, int]],
) -> dict[str, Any]:
    """The window's line for an ``episodes.jsonl``, in GameWAM's record shape.

    GameWAM's fields keep their meaning, now relative to the window
    (``length``, ``win_len``, ``event_anchor_frame_idx_in_clip``, the
    pre-anchor lists). GameWAM's whole-segment ``minecraft_state_stats`` and
    ``cursor_mapping_stats`` are left out: a window reads only part of the
    segment. Added: the window's split and clip id, the source clip's split,
    episode index and clip id, where the source clip sits in the window, and
    the raw segment frames the window spans.

    Args:
        source: the source clip.
        clip: the window (``window_clip``, with ``length`` its actual frames).
        anchor_in_window: window frame of the event.
        clip_start_in_window: window frame where the source clip starts.
        raw_frames: ``(W,)`` raw segment frame of each window frame.
        pre_anchor_events: ``(raw frame, window frame)`` of earlier events of
            the same key inside the window.
    """
    return {
        "episode_index": clip.episode_index,
        "tasks": list(source.tasks),
        "length": clip.length,
        "raw_file_name": clip.raw_file_name,
        "event_key": clip.event_key,
        "event_anchor_time": source.event_anchor_time,
        "event_anchor_frame_idx_in_clip": anchor_in_window,
        "pre_anchor_event_times": [t for t, _ in pre_anchor_events],
        "pre_anchor_event_frame_idxs_in_clip": [i for _, i in pre_anchor_events],
        "win_len": clip.length,
        "split": clip.split,
        "clip_id": clip.clip_id,
        "source_split": source.split,
        "source_episode_index": source.episode_index,
        "source_clip_id": source.clip_id,
        "source_clip_start_in_window": clip_start_in_window,
        "raw_frame_first": int(raw_frames[0]),
        "raw_frame_last": int(raw_frames[-1]),
        "raw_frames_skipped": int(raw_frames[-1] - raw_frames[0] + 1 - len(raw_frames)),
    }


def prepared_row(clip: Clip, val_fraction: float) -> dict[str, Any]:
    """The window as a row of the prepare stage's ``clips.json``.

    Same fields as ``mcgnn.stages.prepare`` writes for a GameWAM clip, so the
    pack, extract and labels stages read windows unchanged.
    """
    return {
        **asdict(clip),
        "clip_id": clip.clip_id,
        "parquet": clip.parquet_path,
        "video": clip.video_path,
        "player": player_of(clip),
        "is_validation": is_validation(clip, val_fraction),
    }
