"""Camera (and menu-cursor) action representations for the policy's camera heads.

Minecraft has a single mouse action: with a menu open it moves the cursor,
otherwise it turns the camera (camera labels and cursor motion correlate at
1.00 in the training data). Every head here therefore covers both.

Three representations, all built on the simulator's own camera quantiser
(MineStudio's ``CameraConfig``: mu-law, ``maxval`` 10°, ``mu`` 10, 11 bins per
axis):

- ``joint``: VPT's 121 classes, one per (pitch bin, yaw bin) pair;
- ``factorised``: an 11-way pitch class and an 11-way yaw class;
- ``flow``: continuous degrees, clipped to ±10° and mu-law scaled to [-1, 1],
  for the flow-matching head.

Whether the camera moves at all is part of the 8,641-way button class (VPT's
camera meta-action), so every camera head is trained only on ticks where the
camera moved, and its output is used only when the button class turns the
camera on.

This module builds its tables from MineStudio directly rather than through
``mcgnn.actions``: the extract stage's cache key covers ``mcgnn.actions``, and
leaving it untouched keeps the cached extractions valid. A test checks that
the tables agree with ``VPTActionCodec``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    import numpy.typing as npt

MAXVAL = 10.0  # degrees per tick; larger moves are clipped, as in the simulator's quantiser
MU = 10.0
BINSIZE = 2.0  # in mu-law-encoded degrees
N_BINS = 11  # per axis
CAMERA_HEADS = ("joint", "factorised", "flow")


def encode_degrees(degrees: torch.Tensor) -> torch.Tensor:
    """``(..., 2)`` [pitch, yaw] degrees → mu-law values in [-1, 1] (the flow head's space)."""
    x = degrees.clamp(-MAXVAL, MAXVAL) / MAXVAL
    return torch.sign(x) * torch.log1p(MU * x.abs()) / math.log1p(MU)


def decode_degrees(encoded: torch.Tensor) -> torch.Tensor:
    """Inverse of ``encode_degrees`` (inputs are clamped to [-1, 1] first)."""
    x = encoded.clamp(-1.0, 1.0)
    return torch.sign(x) * ((1.0 + MU) ** x.abs() - 1.0) / MU * MAXVAL


def degrees_to_bins(degrees: torch.Tensor) -> torch.Tensor:
    """``(..., 2)`` degrees → ``(..., 2)`` int64 bins, exactly as ``CameraQuantizer.discretize``."""
    encoded = encode_degrees(degrees) * MAXVAL
    return torch.round((encoded + MAXVAL) / BINSIZE).long()


def bin_centres() -> torch.Tensor:
    """``(11,)`` degrees at each bin's centre, as ``CameraQuantizer.undiscretize``."""
    encoded = torch.arange(N_BINS, dtype=torch.float64) * BINSIZE - MAXVAL
    return decode_degrees(encoded / MAXVAL).float()


@dataclass(frozen=True)
class CameraTables:
    """Lookup tables between VPT's joint classes and per-axis bins.

    ``joint_to_bins``: ``(121, 2)`` [pitch bin, yaw bin] of each joint class;
    ``bins_to_joint``: ``(11, 11)`` the joint class of each (pitch, yaw) pair;
    ``camera_off``: ``(8641,)`` True where a button class turns the camera off.
    """

    joint_to_bins: npt.NDArray[np.int64]
    bins_to_joint: npt.NDArray[np.int64]
    camera_off: npt.NDArray[np.bool_]
    null_joint: int

    @classmethod
    def build(cls) -> CameraTables:
        """Read the tables from MineStudio's ``CameraHierarchicalMapping``."""
        from minestudio.simulator.entry import CameraConfig
        from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping

        camera = CameraConfig()
        kwargs: dict[str, Any] = camera.action_transformer_kwargs
        if (camera.n_camera_bins, kwargs["camera_maxval"], kwargs["camera_mu"]) != (
            N_BINS,
            MAXVAL,
            MU,
        ):
            raise ValueError(f"simulator camera config changed: {kwargs}")
        mapper: Any = CameraHierarchicalMapping(n_camera_bins=camera.n_camera_bins)
        joint_to_bins = np.asarray(mapper.CAMERA_IDX_TO_FACTORED, dtype=np.int64).reshape(-1, 2)
        bins_to_joint = np.full((N_BINS, N_BINS), -1, dtype=np.int64)
        for joint, (pitch, yaw) in enumerate(joint_to_bins):
            bins_to_joint[pitch, yaw] = joint
        if (bins_to_joint < 0).any():
            raise ValueError("camera classes do not cover every (pitch, yaw) bin pair")
        camera_off = np.asarray(mapper.BUTTON_IDX_TO_CAMERA_META_OFF, dtype=np.bool_).reshape(-1)
        return cls(joint_to_bins, bins_to_joint, camera_off, int(mapper.camera_null_idx))
