"""Where the encoder's patch tokens sit in the frame, and screen offsets as camera angles.

The encoder sees the whole 640×360 frame resized to 512×288 (no crop), as
an 18 × 32 grid of tokens, so token ``(row, col)`` covers 20×20 px of the
original frame (``mcgnn.features.encoders``). Points here are in pixels of
the 640×360 frame, the unit of GameWAM's cursor labels.

Angles follow the camera action's convention ([pitch, yaw] degrees; positive
pitch looks down, positive yaw turns right). The **bearing** of a point is
the camera move that would bring it to the screen centre. A camera move of
``d`` therefore changes every bearing by about ``-d``. The targets stage
checks this against tracked targets (its ``bearing_slope``), which also
tests ``VFOV_DEG``.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from mcgnn.features.encoders import COLS, ROWS, TOKENS_PER_STEP

FRAME_W, FRAME_H = 640, 360
PATCH_PX = FRAME_W / COLS  # 20.0 px of the 640×360 frame per token side
# Minecraft's default vertical field of view. Not verified for the VPT
# recordings or the simulator; the targets stage reports the bearing slope.
VFOV_DEG = 70.0
FOCAL_PX = (FRAME_H / 2) / math.tan(math.radians(VFOV_DEG / 2))  # ~257 px

assert ROWS * COLS == TOKENS_PER_STEP


def patch_of_point(x: float, y: float) -> int:
    """Index (``row * COLS + col``) of the token containing pixel ``(x, y)``, clamped."""
    col = min(max(int(x // PATCH_PX), 0), COLS - 1)
    row = min(max(int(y // PATCH_PX), 0), ROWS - 1)
    return row * COLS + col


def patch_centres() -> npt.NDArray[np.float32]:
    """``(576, 2)`` [x, y] pixel centre of every token."""
    rows, cols = np.divmod(np.arange(TOKENS_PER_STEP), COLS)
    return np.stack([(cols + 0.5) * PATCH_PX, (rows + 0.5) * PATCH_PX], 1).astype(np.float32)


def centre_patches() -> list[int]:
    """The 2 × 2 tokens around the crosshair (the frame centre falls on their corner)."""
    r, c = ROWS // 2, COLS // 2  # 9, 16
    return [(r - 1) * COLS + c - 1, (r - 1) * COLS + c, r * COLS + c - 1, r * COLS + c]


def bearing_of_point(x: float, y: float) -> tuple[float, float]:
    """``(pitch, yaw)`` degrees that would centre pixel ``(x, y)`` (pinhole camera)."""
    yaw = math.degrees(math.atan((x - FRAME_W / 2) / FOCAL_PX))
    pitch = math.degrees(math.atan((y - FRAME_H / 2) / FOCAL_PX))
    return pitch, yaw


def point_of_bearing(pitch: float, yaw: float) -> tuple[float, float]:
    """Inverse of ``bearing_of_point``; may fall outside the frame (|angle| < 90°)."""
    x = FRAME_W / 2 + FOCAL_PX * math.tan(math.radians(max(min(yaw, 89.0), -89.0)))
    y = FRAME_H / 2 + FOCAL_PX * math.tan(math.radians(max(min(pitch, 89.0), -89.0)))
    return x, y


def offset_features() -> npt.NDArray[np.float32]:
    """``(576, 2)`` each token's offset from the frame centre, as [dy, dx] in [-1, 1].

    Used as an edge attribute on patch edges in the graph.
    """
    centres = patch_centres()
    dx = (centres[:, 0] - FRAME_W / 2) / (FRAME_W / 2)
    dy = (centres[:, 1] - FRAME_H / 2) / (FRAME_H / 2)
    return np.stack([dy, dx], 1).astype(np.float32)
