"""Training losses and validation metrics for every camera head.

The button term is the same for all heads: cross-entropy over the 8,641 VPT
button classes, on every tick. The camera term counts only ticks where the
camera (or menu cursor) moved, as in VPT, where it is masked when the camera
meta-action is off:

- ``joint``: cross-entropy over the 121 classes;
- ``factorised``: pitch cross-entropy plus yaw cross-entropy (11 bins each);
- ``flow``: the flow-matching loss (``FlowCameraHead.loss``).

The heads' losses are not on a common scale, so heads are compared on the
validation metrics instead: ``camera_acc`` (the predicted joint class equals
the label's; for the flow head, its deterministic output, quantised by the
simulator's own bins) and ``camera_mae_deg`` (mean absolute error per axis,
in degrees, against the label clipped to ±10°).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mcgnn.camera import N_BINS, CameraTables, bin_centres, decode_degrees, degrees_to_bins
from mcgnn.camera import encode_degrees as _encode

if TYPE_CHECKING:
    from mcgnn.policy import FlowCameraHead, Policy


@dataclass(frozen=True)
class CameraLookup:
    """``CameraTables`` as tensors on the training device."""

    joint_to_bins: torch.Tensor  # (121, 2)
    bins_to_joint: torch.Tensor  # (11, 11)
    centres: torch.Tensor  # (11,) degrees
    null_joint: int
    camera_on: torch.Tensor  # (8641,) bool: button classes that move the camera

    @classmethod
    def build(cls, device: torch.device) -> CameraLookup:
        """Build the simulator's tables and move them to ``device``."""
        tables = CameraTables.build()
        return cls(
            torch.from_numpy(tables.joint_to_bins).to(device),
            torch.from_numpy(tables.bins_to_joint).to(device),
            bin_centres().to(device),
            tables.null_joint,
            torch.from_numpy(~tables.camera_off).to(device),
        )


@dataclass(frozen=True)
class BCCounts:
    """Loss denominators for one effective batch, before splitting into micro-batches.

    ``button_ticks`` counts every tick. ``camera_ticks`` is a scalar int64
    tensor on the labels' device, counting only ticks with camera movement.
    """

    button_ticks: int
    camera_ticks: torch.Tensor

    @classmethod
    def from_batch(cls, batch: dict[str, torch.Tensor], lookup: CameraLookup) -> BCCounts:
        """Count the labels of the whole batch once, without a device-to-host transfer."""
        return cls(batch["buttons"].numel(), (batch["camera"] != lookup.null_joint).sum())


def bc_terms(
    policy: Policy,
    button_logits: torch.Tensor,
    camera_out: torch.Tensor,
    batch: dict[str, torch.Tensor],
    lookup: CameraLookup,
    *,
    counts: BCCounts | None = None,
) -> dict[str, torch.Tensor]:
    """Training loss: ``loss`` = button NLL + the head's camera term.

    ``batch`` holds ``buttons`` and ``camera`` ``(B, S, ticks)`` int64 classes
    and ``camera_deg`` ``(B, S, ticks, 2)`` float degrees.
    With ``counts``, each term is this micro-batch's contribution to the
    whole batch's mean. Sum/backpropagate these contributions directly,
    without another batch-size weight. Without it, return this batch's means.
    """
    buttons, camera = batch["buttons"], batch["camera"]
    b_nll = F.cross_entropy(button_logits.flatten(0, 2).float(), buttons.flatten())
    moved = camera != lookup.null_joint
    head = policy.cfg.camera_head
    if head == "flow":
        flow: FlowCameraHead = policy.camera_head  # pyright: ignore[reportAssignmentType]
        target = _encode(batch["camera_deg"]).flatten(0, 1)
        c_term = flow.loss(camera_out.flatten(0, 1), target, moved.flatten(0, 1))
    elif not moved.any():
        c_term = b_nll.new_zeros(())
    elif head == "joint":
        c_term = F.cross_entropy(camera_out[moved].float(), camera[moved])
    else:
        bins = lookup.joint_to_bins[camera[moved]]
        logits = camera_out[moved].float()
        c_term = F.cross_entropy(logits[:, :N_BINS], bins[:, 0]) + F.cross_entropy(
            logits[:, N_BINS:], bins[:, 1]
        )
    if counts is not None:
        b_nll = b_nll * (buttons.numel() / counts.button_ticks)
        # Camera movement is uneven across pieces, so window counts are not
        # its denominator. This also preserves flow's mean over two axes.
        c_term = c_term * (moved.sum() / counts.camera_ticks.clamp_min(1))
    return {"loss": b_nll + c_term, "button_nll": b_nll, "camera_loss": c_term}


@torch.no_grad()
def eval_sums(
    policy: Policy,
    button_logits: torch.Tensor,
    camera_out: torch.Tensor,
    batch: dict[str, torch.Tensor],
    lookup: CameraLookup,
) -> dict[str, float]:
    """Sums for validation metrics (divide by the returned counts).

    Returns ``b_nll``, ``b_hit``, ``b_n`` over all ticks; ``c_loss`` (the
    training camera term, times the moved-tick count), ``c_hit``,
    ``c_abs_deg`` (summed over both axes) and ``c_n`` over moved ticks.
    """
    buttons, camera, degrees = batch["buttons"], batch["camera"], batch["camera_deg"]
    bl = button_logits.float()
    moved = camera != lookup.null_joint
    n_moved = int(moved.sum())
    sums = {
        "b_nll": float(F.cross_entropy(bl.flatten(0, 2), buttons.flatten(), reduction="sum")),
        "b_hit": float((bl.argmax(-1) == buttons).sum()),
        "b_n": float(buttons.numel()),
        "c_loss": 0.0,
        "c_hit": 0.0,
        "c_abs_deg": 0.0,
        "c_n": float(n_moved),
    }
    if n_moved == 0:
        return sums
    head = policy.cfg.camera_head
    if head == "flow":
        flow: FlowCameraHead = policy.camera_head  # pyright: ignore[reportAssignmentType]
        cond = camera_out.flatten(0, 1)
        fixed = torch.Generator(device=cond.device).manual_seed(0)
        sums["c_loss"] = (
            float(flow.loss(cond, _encode(degrees).flatten(0, 1), moved.flatten(0, 1), fixed))
            * n_moved
        )
        predicted = decode_degrees(flow.sample(cond, temperature=0.0)).reshape(degrees.shape)
        bins = degrees_to_bins(predicted)
        joint = lookup.bins_to_joint[bins[..., 0], bins[..., 1]]
    else:
        logits = camera_out.float()
        if head == "joint":
            sums["c_loss"] = float(F.cross_entropy(logits[moved], camera[moved], reduction="sum"))
            joint = logits.argmax(-1)
            bins = lookup.joint_to_bins[joint]
        else:
            target_bins = lookup.joint_to_bins[camera[moved]]
            sums["c_loss"] = float(
                F.cross_entropy(logits[moved][:, :N_BINS], target_bins[:, 0], reduction="sum")
                + F.cross_entropy(logits[moved][:, N_BINS:], target_bins[:, 1], reduction="sum")
            )
            bins = torch.stack(
                [logits[..., :N_BINS].argmax(-1), logits[..., N_BINS:].argmax(-1)], dim=-1
            )
            joint = lookup.bins_to_joint[bins[..., 0], bins[..., 1]]
        predicted = lookup.centres[bins]
    sums["c_hit"] = float((joint[moved] == camera[moved]).sum())
    truth = degrees.clamp(-10.0, 10.0)
    sums["c_abs_deg"] = float((predicted[moved] - truth[moved]).abs().sum()) / 2
    return sums
