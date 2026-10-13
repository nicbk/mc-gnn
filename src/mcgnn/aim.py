"""Aiming metrics: does the policy turn the camera (or move the cursor) the right way?

The gate's diagnosis (features/feasibility-gate/status.md, 2026-10-12): per-tick
bin accuracy has a low ceiling, because 31–38% of camera motion is jitter
within a 0.2 s step. What can be fixed is direction. These metrics therefore
score each **step's expected total move**: per tick, P(camera moves) (from the
button head) × the camera head's expected degrees, summed over the step's
ticks. Joint camera head only.

Sums returned by ``aim_sums`` (divide by the matching ``*_n``):

- ``step_err`` / ``never_err``: |expected step move - actual step move|, and
  |actual step move| (the error of never moving), in degrees, all steps;
- ``dir_cos``: cosine between expected and actual step move, steps that
  turned at least 2°;
- ``entropy``: the camera head's entropy (nats) on ticks that moved;
  ``big_share`` / ``human_big_share``: P(a tick's move exceeds 5°) under the
  policy, and the share in the labels (jitter);
- ``off_*``: ``step_err``, ``never_err`` and ``dir_cos`` on steps whose entity
  target is off-screen with a known bearing;
- ``click_cos`` / ``human_click_cos``: in menus, the cosine between the
  expected cursor move and the direction to the next click (and the same for
  the player's own move), on steps at least 20 px away from it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mcgnn.targets.geometry import FRAME_H, FRAME_W
from mcgnn.targets.tracker import KIND_ENTITY, KIND_GUI

if TYPE_CHECKING:
    from mcgnn.fusion import Targets
    from mcgnn.objectives import CameraLookup

MIN_TURN_DEG = 2.0
BIG_MOVE_DEG = 5.0
MIN_CLICK_DIST_PX = 20.0
AIM_KEYS = (
    "step_err", "never_err", "step_n", "dir_cos", "dir_n",
    "entropy", "big_share", "human_big_share", "moved_n",
    "off_step_err", "off_never_err", "off_n", "off_dir_cos", "off_dir_n",
    "click_cos", "human_click_cos", "click_n",
)  # fmt: skip


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-6)


@torch.no_grad()
def aim_sums(
    button_logits: torch.Tensor,
    camera_logits: torch.Tensor,
    camera_deg: torch.Tensor,
    camera: torch.Tensor,
    lookup: CameraLookup,
    targets: Targets | None,
    cursor: torch.Tensor | None,
) -> dict[str, float]:
    """Sums of the aiming metrics for one batch (see the module docstring).

    Args:
        button_logits: ``(B, S, T, 8641)``.
        camera_logits: ``(B, S, T, 121)`` joint-head logits.
        camera_deg: ``(B, S, T, 2)`` label [pitch, yaw] degrees per tick.
        camera: ``(B, S, T)`` label joint classes (null = no move).
        lookup: the simulator's camera tables (``mcgnn.objectives.CameraLookup``).
        targets: the batch's targets (as stored, not as the arm saw them).
        cursor: ``(B, S, 2)`` cursor [x, y] px at each step's frame.
    """
    class_deg = lookup.centres[lookup.joint_to_bins]  # (121, 2) [pitch, yaw]
    p_cam = camera_logits.float().softmax(-1)
    p_move = button_logits.float().softmax(-1)[..., lookup.camera_on].sum(-1)  # (B, S, T)
    expected = (p_move[..., None] * (p_cam @ class_deg)).sum(2)  # (B, S, 2)
    actual = camera_deg.clamp(-10.0, 10.0).sum(2)  # (B, S, 2)
    err = (expected - actual).norm(dim=-1)
    size = actual.norm(dim=-1)
    turned = size >= MIN_TURN_DEG
    cos = _cos(expected, actual)
    moved = camera != lookup.null_joint
    entropy = -(p_cam * p_cam.clamp_min(1e-12).log()).sum(-1)
    big = (class_deg.norm(dim=-1) > BIG_MOVE_DEG).float()
    sums = {
        "step_err": float(err.sum()),
        "never_err": float(size.sum()),
        "step_n": float(err.numel()),
        "dir_cos": float(cos[turned].sum()),
        "dir_n": float(turned.sum()),
        "entropy": float(entropy[moved].sum()),
        "big_share": float((p_cam @ big)[moved].sum()),
        "human_big_share": float((camera_deg[moved].norm(dim=-1) > BIG_MOVE_DEG).sum()),
        "moved_n": float(moved.sum()),
    }
    sums |= dict.fromkeys(AIM_KEYS[9:], 0.0)
    if targets is None:
        return sums
    off = (targets.kind[..., 0] == KIND_ENTITY) & ~targets.visible[..., 0]
    off &= targets.has_bearing[..., 0]
    sums["off_step_err"] = float(err[off].sum())
    sums["off_never_err"] = float(size[off].sum())
    sums["off_n"] = float(off.sum())
    sums["off_dir_cos"] = float(cos[off & turned].sum())
    sums["off_dir_n"] = float((off & turned).sum())
    if cursor is not None:
        gui = (targets.kind[..., 0] == KIND_GUI) & targets.visible[..., 0]
        goal = (targets.screen[..., 0, :] + 1) / 2 * cursor.new_tensor([FRAME_W, FRAME_H])
        to_goal = goal - cursor  # (B, S, 2) [dx, dy] px
        far = gui & (to_goal.norm(dim=-1) >= MIN_CLICK_DIST_PX)
        # The cursor moves with the camera: yaw → x, pitch → y (correlation 1.00).
        pred_xy, human_xy = expected.flip(-1), actual.flip(-1)
        sums["click_cos"] = float(_cos(pred_xy, to_goal)[far].sum())
        sums["human_click_cos"] = float(_cos(human_xy, to_goal)[far].sum())
        sums["click_n"] = float(far.sum())
    return sums


def aim_metrics(sums: dict[str, float]) -> dict[str, float | None]:
    """Means from summed ``aim_sums`` (None where a subset was empty)."""

    def ratio(a: str, n: str) -> float | None:
        return sums[a] / sums[n] if sums[n] else None

    return {
        "aim_step_err_deg": ratio("step_err", "step_n"),
        "aim_never_move_err_deg": ratio("never_err", "step_n"),
        "aim_dir_cos": ratio("dir_cos", "dir_n"),
        "cam_entropy": ratio("entropy", "moved_n"),
        "cam_big_move_share": ratio("big_share", "moved_n"),
        "human_big_move_share": ratio("human_big_share", "moved_n"),
        "off_step_err_deg": ratio("off_step_err", "off_n"),
        "off_never_move_err_deg": ratio("off_never_err", "off_n"),
        "off_dir_cos": ratio("off_dir_cos", "off_dir_n"),
        "off_steps": sums["off_n"],
        "click_cos": ratio("click_cos", "click_n"),
        "human_click_cos": ratio("human_click_cos", "click_n"),
        "click_steps": sums["click_n"],
    }
