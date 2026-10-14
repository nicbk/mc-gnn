"""Which raw frames of a segment form a window, in GameWAM's frame space.

GameWAM drops "null" frames (no key, button or mouse movement) before cutting
clips, except the two frames after any non-null frame and the frames of kept
events (``vpt.py: _build_null_action_keep_mask``). A clip's frames are
consecutive *kept* frames, so in raw-segment terms they can have gaps.

**Mapping from GameWAM's episode fields to raw frames** (``vpt_event.py``):
``event_anchor_time`` is the event's raw frame index in the segment (the tick
whose stat counter increased; that frame is always kept). With ``rank(t)`` =
the number of kept frames before raw frame ``t``, the clip is the kept frames
of rank ``[rank(anchor) + 9 - 96, rank(anchor) + 9)``, the end clamped at the
segment's last kept frame. So ``event_anchor_frame_idx_in_clip`` is always
``96 - 1 - 8 = 87``, and ``length`` is 96 unless the end was clamped.

A window of ``n_frames`` ends where its GameWAM clip ends and takes the
``n_frames`` kept frames up to there, clamped at the segment start. It is in
the same frame space as GameWAM's clips (null frames skipped), so 600 frames
are 30 s of play plus the idle time that was skipped. The frames before the
clip can be trimmed to a multiple of the decision step (``step_frames``), so
that the window's steps and its clip's steps fall on the same frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mcgnn.data.vpt_windows.ticks import GAMEWAM_BIAS, GAMEWAM_WIN_LEN

NULL_TAIL_FRAMES = 2  # GameWAM keeps this many frames after every non-null frame


def keep_mask(
    is_null: npt.NDArray[np.bool_], forced: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """GameWAM's null-frame filter.

    Args:
        is_null: ``(N,)`` bool, per raw frame: no key, button or mouse movement.
        forced: ``(N,)`` bool, per raw frame: a kept event happens there.

    Returns:
        ``(N,)`` bool, True for frames GameWAM keeps. ``keep[t]`` depends only
        on frames ``t - 2 … t``, so a prefix of a segment gives the same mask
        as the whole segment on that prefix.
    """
    if is_null.shape != forced.shape or is_null.ndim != 1:
        raise ValueError(f"expected two equal (N,) arrays, got {is_null.shape}, {forced.shape}")
    keep = forced.copy()
    for lag in range(NULL_TAIL_FRAMES + 1):
        keep[lag:] |= ~is_null[: len(is_null) - lag]
    return keep


@dataclass(frozen=True)
class WindowPlan:
    """The raw frames of one window, and where its GameWAM clip sits in it.

    Attributes:
        frames: ``(W,)`` int64 raw frame indices of the window, ascending; the
            window's frame ``i`` is the segment's raw frame ``frames[i]``.
        clip_start: index in ``frames`` of the GameWAM clip's first frame.
        anchor: index in ``frames`` of the event frame.
    """

    frames: npt.NDArray[np.int64]
    clip_start: int
    anchor: int

    @property
    def clip_frames(self) -> npt.NDArray[np.int64]:
        """``(L,)`` raw frame indices of the GameWAM clip (the window's tail)."""
        return self.frames[self.clip_start :]


def plan_window(
    keep: npt.NDArray[np.bool_], anchor_frame: int, n_frames: int, step_frames: int = 1
) -> WindowPlan:
    """The window ending where the GameWAM clip of ``anchor_frame`` ends.

    Args:
        keep: ``(N,)`` bool keep mask (``keep_mask``) of the segment's first
            ``N`` raw frames. It must reach the clip's end: ``BIAS`` kept frames
            after the anchor, or the end of the segment.
        anchor_frame: the clip's ``event_anchor_time`` (raw frame index).
        n_frames: window length in kept frames, at least GameWAM's 96.
        step_frames: the frames before the clip are a multiple of this, so
            steps of ``step_frames`` frames counted from the window's start
            fall on the same frames as steps counted from the clip's start.

    Returns:
        The window: ``n_frames`` frames, fewer when the segment start or end
        clamps it or ``step_frames`` does not divide ``n_frames`` minus the
        clip's length.
    """
    if n_frames < GAMEWAM_WIN_LEN:
        raise ValueError(f"a window must hold its {GAMEWAM_WIN_LEN}-frame clip, got {n_frames}")
    if not 0 <= anchor_frame < len(keep) or not keep[anchor_frame]:
        raise ValueError(f"event frame {anchor_frame} is not a kept frame of the segment")
    kept = np.flatnonzero(keep).astype(np.int64)  # raw index of each kept frame, by rank
    anchor_rank = int(np.searchsorted(kept, anchor_frame))
    clip_end = min(anchor_rank + 1 + GAMEWAM_BIAS, len(kept))  # exclusive rank
    clip_start = anchor_rank + 1 + GAMEWAM_BIAS - GAMEWAM_WIN_LEN
    if clip_start < 0:
        raise ValueError(f"event frame {anchor_frame} is too early for a GameWAM clip")
    # Frames before the clip: as many as fit, clamped at the segment start.
    before = min(n_frames - (clip_end - clip_start), clip_start) // step_frames * step_frames
    window_start = clip_start - before
    return WindowPlan(
        frames=kept[window_start:clip_end],
        clip_start=before,
        anchor=anchor_rank - window_start,
    )
