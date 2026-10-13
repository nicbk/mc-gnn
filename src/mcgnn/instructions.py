"""Text instructions for System 1: a fixed vocabulary of camera "language motions" (E4-min).

Experiment E4-min of features/system2-graph (e4-design.md). System 2 tells
System 1 what to do with the camera next, in words, every System 2 tick
(``TargetConfig().period_steps`` steps, 1 s). The phrases are embedded once
by a frozen text encoder (Qwen3-Embedding-0.6B; ``scripts/embed_instructions.py``)
and enter the policy's graph as a text node (``mcgnn.fusion``).

**Training labels come from hindsight**, as RT-H's language motions do
(Belkhale et al., arXiv 2403.01823): at each tick, the instruction is the
bin of the player's own net camera move over the next ``period`` steps.
The policy therefore learns to follow instructions from every clip, which
has plenty of turns (37% of 1 s windows turn by 30° or more on the sheep
calibration clips). It could not learn "the sheep left the view, so turn"
from the sheep clips alone: only 20 exits in 77 clips (status.md,
2026-10-12).

**At evaluation the instruction comes from System 2:** either Qwen's
answer about where the sheep is or went, or the tracker's bearing. Both are
mapped by ``instruction_of_bearing``, with the same thresholds.

Units: degrees as recorded (pitch first, then yaw). Negative pitch looks
up; negative yaw turns left (``mcgnn.targets.geometry.bearing_of_point``).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# Index 0 is "no instruction" (System 2 said nothing, or the label was dropped):
# a learned vector in the policy, not a phrase.
# "Turn ... a lot" was dropped on 2026-10-12: the first E4-min policy did not tell it
# apart from the plain turn (G2: 7.8 against 6.7 deg/step), so it only split the data.
#
# T3 (2026-10-12) adds a second slot per tick for actions, "Attack." and "Walk forward."
# (indices 6, 7), labelled from the attack and forward keys. The camera slot uses rows
# 0-5 only, so T2 (6 phrases) still loads: PolicyConfig.instruction_vocab.
PHRASES = (
    "",
    "Keep looking ahead.",
    "Turn the camera left.",
    "Turn the camera right.",
    "Look up.",
    "Look down.",
    "Attack.",
    "Walk forward.",
)
NONE, AHEAD, LEFT, RIGHT, UP, DOWN, ATTACK, FORWARD = range(len(PHRASES))
N_INSTRUCTIONS = len(PHRASES)
N_CAMERA_PHRASES = 6  # rows 0-5: the vocabulary of one-slot (camera-only) policies
ATTACK_SHARE = 0.25  # "Attack." if attack is held on at least this share of the next 1 s
FORWARD_SHARE = 0.5  # else "Walk forward." if forward is held on at least this share
# At evaluation, "Attack." is for a target near the crosshair that is close enough to hit.
# Calibrated on 2026-10-13 from the SAM 2 masks of the 77 sheep calibration clips at the
# hit step (status.md): the sheep is 152 px tall at the median (25th percentile 117 px) and
# covers 32 patches (25th percentile 20); two seconds before the hit, 74 px and 16 patches.
# The first rule (6 patches, any size of tracker region) attacked sheep far away: the agent
# stood swinging instead of walking (E4-min 30-trial run, trial 2's video).
CLOSE_PX = 80.0  # the target's centre within this of the crosshair (both axes) ...
CLOSE_HEIGHT_PX = 100.0  # ... and Qwen's box at least this tall (the Qwen arm), or
CLOSE_PATCHES = 20  # ... the tracked region at least this many patches (the tracker arm)
TURN_DEG = 15.0  # a net move of at least this (over 1 s) is a turn


def instruction_of_move(pitch: float, yaw: float) -> int:
    """The phrase index for a net camera move (degrees), or for the move a bearing calls for.

    Vertical wins when it is the larger part of a move of at least
    ``TURN_DEG``; otherwise the yaw decides: ahead, or turn left or right.
    """
    if abs(pitch) >= TURN_DEG and abs(pitch) > abs(yaw):
        return UP if pitch < 0 else DOWN
    if abs(yaw) < TURN_DEG:
        return AHEAD
    return LEFT if yaw < 0 else RIGHT


# At evaluation a bearing (the move that would centre the target) is mapped the same way.
instruction_of_bearing = instruction_of_move


def clip_instructions(camera_deg: npt.NDArray[np.floating], period: int) -> npt.NDArray[np.int64]:
    """Hindsight instructions for one clip: at each tick, the bin of the next ``period`` steps.

    Args:
        camera_deg: ``(S, ticks, 2)`` [pitch, yaw] degrees turned on each tick
            of each step (the training data's ``camera_deg``).
        period: steps per System 2 tick; ticks are steps ``0, period, …``
            of the clip, as the targets are refreshed.

    Returns:
        ``(S,)`` int64 phrase indices, constant within each tick's
        ``period`` steps. A tick near the clip's end uses the steps left.
    """
    steps = np.asarray(camera_deg, dtype=np.float64).sum(1)  # (S, 2) per-step move
    out = np.empty(len(steps), dtype=np.int64)
    for start in range(0, len(steps), period):
        pitch, yaw = steps[start : start + period].sum(0)
        out[start : start + period] = instruction_of_move(float(pitch), float(yaw))
    return out


def button_masks() -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """``(8641,)`` bool each: VPT button classes that hold attack, and that hold forward."""
    from mcgnn.graphs.commands import key_masks  # one table of keys per class (E5)

    masks = key_masks()
    return masks["attack"], masks["forward"]


def clip_action_instructions(
    buttons: npt.NDArray[np.integer],
    period: int,
    attack: npt.NDArray[np.bool_],
    forward: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int64]:
    """Hindsight action instructions for one clip, per tick, like ``clip_instructions``.

    Args:
        buttons: ``(S, ticks)`` VPT button class of each tick of each step.
        period: steps per System 2 tick.
        attack: ``button_masks()[0]``.
        forward: ``button_masks()[1]``.

    Returns:
        ``(S,)`` ``ATTACK``, ``FORWARD`` or ``NONE``, constant within each tick:
        attack held on ``ATTACK_SHARE`` of the next period's ticks wins, then
        forward held on ``FORWARD_SHARE``.
    """
    b = np.asarray(buttons, dtype=np.int64)
    out = np.empty(len(b), dtype=np.int64)
    for start in range(0, len(b), period):
        block = b[start : start + period].reshape(-1)
        if attack[block].mean() >= ATTACK_SHARE:
            out[start : start + period] = ATTACK
        elif forward[block].mean() >= FORWARD_SHARE:
            out[start : start + period] = FORWARD
        else:
            out[start : start + period] = NONE
    return out


def action_instruction(point: tuple[float, float] | None, close: bool) -> int:
    """At evaluation: "Attack." for a close target at the crosshair, "Walk forward." for a seen one.

    Args:
        point: the target in the current frame (pixels), or None if not seen.
        close: whether the target is near enough to hit: Qwen's box at least
            ``CLOSE_HEIGHT_PX`` tall, or the tracked region at least
            ``CLOSE_PATCHES`` patches (``close_enough``).
    """
    from mcgnn.targets.geometry import FRAME_H, FRAME_W

    if point is None:
        return NONE
    near = abs(point[0] - FRAME_W / 2) <= CLOSE_PX and abs(point[1] - FRAME_H / 2) <= CLOSE_PX
    return ATTACK if near and close else FORWARD


def close_enough(box: tuple[float, float, float, float] | None, n_patches: int | None) -> bool:
    """Whether a target is near enough to hit, from Qwen's box or else the tracked region's size."""
    if box is not None:
        return box[3] - box[1] >= CLOSE_HEIGHT_PX
    return n_patches is not None and n_patches >= CLOSE_PATCHES


def dropped(
    instructions: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    period: int,
    drop: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int64]:
    """Windows' instructions with whole ticks replaced by ``NONE``.

    Args:
        instructions: ``(B, W)`` per-step indices of each window.
        starts: ``(B,)`` each window's first step within its clip (ticks
            are clip steps ``0, period, …``).
        period: steps per tick.
        drop: ``(B, n_ticks)`` bool, one draw per tick of the clip (at least
            ``(max start + W) // period + 1`` columns).

    Returns:
        A copy of ``instructions`` with every step of a dropped tick set to ``NONE``.
    """
    if instructions.ndim == 3:  # (B, W, slots): each slot dropped with its own draws
        return np.stack(
            [
                dropped(instructions[..., k], starts, period, drop[..., k])
                for k in range(instructions.shape[2])
            ],
            axis=-1,
        )
    width = instructions.shape[1]
    tick = (starts[:, None] + np.arange(width)[None, :]) // period  # (B, W) clip tick of each step
    hit = np.take_along_axis(drop, tick, axis=1)
    return np.where(hit, NONE, instructions)


def load_embeddings() -> tuple[npt.NDArray[np.float32], dict[str, str]]:
    """The phrases' text embeddings ``(N_INSTRUCTIONS, D)`` float32 and how they were made.

    Read from the generated ``mcgnn.instruction_embeddings`` module. Row 0 (no
    instruction) is zeros; the policy learns its own vector for it. Checks
    that the stored phrases are exactly ``PHRASES``.
    """
    import base64

    from mcgnn import instruction_embeddings as table

    if tuple(table.PHRASES) != PHRASES:
        raise ValueError(f"the embeddings were made for other phrases: {table.PHRASES}")
    raw = np.frombuffer(base64.b64decode(table.DATA), dtype="<f2").reshape(table.SHAPE)
    return raw.astype(np.float32), {"model": table.MODEL, "revision": table.REVISION}


# -- Instruction sources at evaluation (E4-min arms) -------------------------------------------
EXIT_SIDES = ("left", "right", "up", "down")
_EXIT_INSTRUCTION = {"left": LEFT, "right": RIGHT, "up": UP, "down": DOWN}


def instruction_from_targets(observed: dict[str, npt.NDArray]) -> int:
    """The tracker arm: slot 0's bearing (in view or dead-reckoned) as an instruction.

    Args:
        observed: ``TargetSet.observe()`` arrays (one row per slot).

    Returns:
        The phrase for the move that would centre slot 0's entity, or
        ``NONE`` if it holds no entity with a known bearing.
    """
    from mcgnn.targets.tracker import KIND_ENTITY

    if int(observed["kind"][0]) != KIND_ENTITY or not bool(observed["has_bearing"][0]):
        return NONE
    pitch, yaw = (float(v) for v in observed["bearing"][0])
    return instruction_of_bearing(pitch, yaw)


def instruction_from_view(point: tuple[float, float] | None, exit_side: str | None) -> int:
    """The Qwen arm: where System 2 sees the target, or which side it left the view by.

    Args:
        point: the target in the current frame (pixels), or None if not seen.
        exit_side: one of ``EXIT_SIDES`` when the target is not seen and
            System 2 says (from the frames since its last call, or its
            memory) which side it went out of view; else None.

    Returns:
        A seen target: the phrase for the move that centres it (same
        thresholds as the training labels). An unseen one: a turn toward
        the side it left by. Neither: ``NONE``.
    """
    from mcgnn.targets.geometry import bearing_of_point

    if point is not None:
        return instruction_of_bearing(*bearing_of_point(*point))
    if exit_side in _EXIT_INSTRUCTION:
        return _EXIT_INSTRUCTION[exit_side]
    return NONE
