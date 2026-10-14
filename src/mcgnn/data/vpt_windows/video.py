"""Cut a window's frames from a raw VPT MP4 and encode them as a GameWAM clip MP4.

GameWAM (``vpt_event.py: _extract_clips_single_pass``) decodes the raw video
frame by frame, keeps the frames of its keep mask, draws the menu cursor on
frames where a menu is open, and encodes with
``ffmpeg -c:v libx264 -pix_fmt yuv420p -crf 18`` at 20 fps. This module does
the same with PyAV: it seeks to the keyframe before the window (raw VPT MP4s
are constant 20 fps with a keyframe every 30 frames), decodes forward, keeps
the window's frames, draws the cursor and streams them into the encoder, so
at most one frame is held in memory.

The cursor is OpenAI VPT's ``cursors/mouse_cursor_white_16x16.png`` (MIT
license; GameWAM ships the identical file), alpha-blended exactly as VPT's
``composite_images_with_alpha`` does.
"""

from __future__ import annotations

import io
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

FPS = 20
CRF = 18  # GameWAM's x264 quality setting
_CURSOR_FILE = Path(__file__).parent / "assets" / "mouse_cursor_white_16x16.png"


@cache
def cursor_sprite() -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """The cursor: ``(16, 16, 3)`` uint8 RGB and ``(16, 16, 1)`` float64 alpha in [0, 1]."""
    import av

    with av.open(str(_CURSOR_FILE)) as container:
        rgba = next(container.decode(video=0)).to_ndarray(format="rgba")[:16, :16]
    return rgba[:, :, :3].copy(), rgba[:, :, 3:] / 255.0


def draw_cursor(frame: npt.NDArray[np.uint8], x: int, y: int) -> None:
    """Alpha-blend the cursor onto ``frame`` (``(H, W, 3)`` uint8, in place).

    ``(x, y)`` is the cursor's top-left pixel; the part outside the frame is
    clipped. Arithmetic as VPT/GameWAM: float64 blend, truncated to uint8.
    """
    image, alpha = cursor_sprite()
    src_y, src_x = max(0, -y), max(0, -x)
    dst_y, dst_x = max(0, y), max(0, x)
    height = min(frame.shape[0] - dst_y, image.shape[0] - src_y)
    width = min(frame.shape[1] - dst_x, image.shape[1] - src_x)
    if height <= 0 or width <= 0:
        return
    region = frame[dst_y : dst_y + height, dst_x : dst_x + width, :]
    a = alpha[src_y : src_y + height, src_x : src_x + width]
    sprite = image[src_y : src_y + height, src_x : src_x + width, :]
    region[...] = (region * (1 - a) + sprite * a).astype(np.uint8)


def window_frames(
    video_file: Any,
    frames: npt.NDArray[np.int64],
    cursors: Sequence[tuple[int, int] | None],
) -> Iterator[npt.NDArray[np.uint8]]:
    """Yield raw frames ``frames`` of a segment, with the cursor drawn, in order.

    Args:
        video_file: the raw segment MP4, as a path or a seekable binary file
            (e.g. ``HttpRangeFile``).
        frames: ``(W,)`` int64 raw frame indices, ascending (``WindowPlan.frames``).
        cursors: per window frame, the cursor's top-left pixel, or None.

    Yields:
        ``(360, 640, 3)`` uint8 RGB frames, W of them.
    """
    import av

    if len(frames) != len(cursors) or len(frames) == 0:
        raise ValueError(f"need one cursor per frame, got {len(frames)} and {len(cursors)}")
    if np.any(np.diff(frames) <= 0):
        raise ValueError("frames must be strictly ascending")
    wanted = {int(f): i for i, f in enumerate(frames)}
    _rewind(video_file)
    produced = 0
    with av.open(video_file) as source:
        stream = source.streams.video[0]
        stream.thread_type = "NONE"  # as in mcgnn.stages.extract: FFmpeg threads leaked there
        time_base = stream.time_base
        if time_base is None:
            raise ValueError("raw video stream has no time base")
        # Seek to the last keyframe at or before the first wanted frame.
        source.seek(int(int(frames[0]) / FPS / time_base), stream=stream, backward=True)
        last_index = -1
        for frame in source.decode(stream):
            if frame.pts is None:
                raise ValueError("raw video frame without a timestamp")
            index = round(float(frame.pts * time_base) * FPS)  # constant 20 fps
            if last_index >= 0 and index != last_index + 1:
                raise ValueError(f"raw video skips from frame {last_index} to {index}")
            last_index = index
            if index > int(frames[-1]):
                break
            if index not in wanted:
                continue
            if produced == 0 and index != int(frames[0]):
                raise ValueError(f"seek landed after frame {int(frames[0])}")
            rgb = frame.to_ndarray(format="rgb24")
            cursor = cursors[wanted[index]]
            if cursor is not None:
                draw_cursor(rgb, *cursor)
            produced += 1
            yield rgb
    if produced != len(frames):
        raise ValueError(f"raw video ended after {produced} of {len(frames)} window frames")


def encode_mp4(frames: Iterable[npt.NDArray[np.uint8]]) -> bytes:
    """Encode RGB frames (each ``(H, W, 3)`` uint8) as GameWAM does.

    Returns:
        MP4 bytes: H.264 (libx264, CRF 18), yuv420p, 20 fps.
    """
    import av

    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as target:
        encoder: Any = None
        for rgb in frames:
            if encoder is None:
                encoder = target.add_stream("libx264", rate=FPS)
                encoder.height, encoder.width = rgb.shape[:2]
                encoder.pix_fmt = "yuv420p"
                encoder.options = {"crf": str(CRF)}
            for packet in encoder.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                target.mux(packet)
        if encoder is None:
            raise ValueError("no frames to encode")
        for packet in encoder.encode():
            target.mux(packet)
    return out.getvalue()


def cut_video(
    video_file: Any,
    frames: npt.NDArray[np.int64],
    cursors: Sequence[tuple[int, int] | None],
) -> bytes:
    """Raw frames ``frames`` of a segment as a GameWAM-format MP4 (640×360 like the source).

    Frames stream from the decoder into the encoder; see ``window_frames``
    for the arguments.
    """
    return encode_mp4(window_frames(video_file, frames, cursors))


def video_frame_count(video_file: Any) -> int:
    """Number of frames the MP4's index declares (``nb_frames``; OpenCV's frame count)."""
    import av

    _rewind(video_file)
    with av.open(video_file) as container:
        return int(container.streams.video[0].frames)


def _rewind(video_file: Any) -> None:
    """Put a file object back at its start: FFmpeg probes the container from there."""
    if hasattr(video_file, "seek"):
        video_file.seek(0)


def decode_rgb(video: bytes | str) -> npt.NDArray[np.uint8]:
    """All frames of an MP4 as ``(T, H, W, 3)`` uint8 RGB (for checks and tests)."""
    import av

    source = io.BytesIO(video) if isinstance(video, bytes) else video
    with av.open(source) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
