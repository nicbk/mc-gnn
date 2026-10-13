"""Training targets from a clip's own future (hindsight), delivered as System 2 would.

Every GameWAM clip ends at its event (tick 87), so the clip itself says what
the player was acting on:

- **World events** (``kill_entity:*``, ``mine_block:*``): at the last attack
  press before the event, the target is under the crosshair (ROCKET-1's
  relabelling rule). It is seeded there and tracked *backward* through the
  clip (``hindsight_masks``), giving where it was at every earlier step.
- **Menu events** (``craft_item:*``, which includes smelting): the cursor
  positions of the next clicks, from the clip's own cursor labels.

The policy must not learn from information System 2 could not give it. So
the hindsight only supplies the *points* at System 2 ticks (every
``period_steps`` steps): which object, and where it is now; which slots
come next. Between ticks the targets are carried by the same ``TargetSet``
the agent uses at evaluation, run forward from the tick
(``clip_targets``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch

from mcgnn.actions import GAMEWAM_BINARY_KEYS
from mcgnn.targets.geometry import centre_patches
from mcgnn.targets.tracker import KIND_ENTITY, TargetSet, centroid, empty_targets

if TYPE_CHECKING:
    from mcgnn.configs.targets import TrackerConfig

EVENT_FRAME = 87  # every GameWAM vpt_event clip's event falls on this frame (gate notes)
# Kills only. Mined blocks sit among identical blocks, so the appearance tracker
# drifts onto neighbours and stays put (base data's yaw bearing slope -0.15 with
# them, against SAM's -0.38 on sheep; 2026-10-12). Mine clips get no targets.
WORLD_FAMILIES = ("kill_entity:",)
MENU_FAMILIES = ("craft_item:",)
ATTACK = 2 + GAMEWAM_BINARY_KEYS.index("attack")  # columns of the 22-D action vector
USE = 2 + GAMEWAM_BINARY_KEYS.index("use")
CURSOR_X, CURSOR_Y, GUI_OPEN = 2, 3, 5  # observation.state = [pitch, yaw, cx, cy, hotbar, gui]


def press_onsets(pressed: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Frames where a button goes from released to pressed."""
    before = np.concatenate([[False], pressed[:-1]])
    return np.nonzero(pressed & ~before)[0]


def hit_frame(actions: npt.NDArray[np.floating]) -> int:
    """The last attack press at or before the event frame (the event frame if none)."""
    onsets = press_onsets(actions[:, ATTACK] >= 0.5)
    last = min(EVENT_FRAME, len(actions) - 1)
    before = onsets[onsets <= last]
    return int(before[-1]) if len(before) else last


def menu_clicks(
    actions: npt.NDArray[np.floating], state: npt.NDArray[np.floating]
) -> list[tuple[int, float, float]]:
    """``(frame, x, y)`` of every click (attack or use press) made with a menu open."""
    gui = state[:, GUI_OPEN] >= 0.5
    frames = np.union1d(
        press_onsets(actions[:, ATTACK] >= 0.5), press_onsets(actions[:, USE] >= 0.5)
    )
    return [
        (int(f), float(state[f, CURSOR_X]), float(state[f, CURSOR_Y])) for f in frames if gui[f]
    ]


def hindsight_masks(
    feats: torch.Tensor, camera: npt.NDArray[np.float32], hit_step: int, cfg: TrackerConfig
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Where the acted-on entity is at every step, tracked out from ``hit_step``.

    Args:
        feats: ``(S, 576, D)`` unit-norm tokens.
        camera: ``(S, 2)`` degrees turned during each step (step ``s`` takes
            frame ``s`` to ``s + 1``).
        hit_step: the step whose frame shows the target under the crosshair.
        cfg: tracker thresholds.

    Returns:
        ``masks`` ``(S, 576)`` bool and ``visible`` ``(S,)`` bool.
    """
    n = len(feats)
    masks = np.zeros((n, feats.shape[1]), dtype=np.bool_)
    tracker = TargetSet(1, cfg)
    tracker.seed_entity(feats[hit_step], centre_patches())
    masks[hit_step] = tracker.slots[0].mask.numpy()
    for s in range(hit_step - 1, -1, -1):  # backward: undo the move made during step s
        tracker.advance(feats[s], (-float(camera[s, 0]), -float(camera[s, 1])))
        masks[s] = tracker.slots[0].mask.numpy()
    tracker = TargetSet(1, cfg)
    tracker.seed_entity(feats[hit_step], centre_patches())
    for s in range(hit_step + 1, n):
        tracker.advance(feats[s], (float(camera[s - 1, 0]), float(camera[s - 1, 1])))
        masks[s] = tracker.slots[0].mask.numpy()
    return masks, masks.any(1)


def clip_targets(
    feats: torch.Tensor,
    actions: npt.NDArray[np.floating],
    state: npt.NDArray[np.floating],
    event_key: str,
    ticks: int,
    period_steps: int,
    max_targets: int,
    cfg: TrackerConfig,
) -> dict[str, Any]:
    """Per-step targets for one clip, as the agent would hold them at each step.

    Args:
        feats: ``(S, 576, D)`` unit-norm tokens, one row per decision step.
        actions: ``(T, 22)`` GameWAM action vectors (T ≥ S × ticks).
        state: ``(T, 6)`` GameWAM state vectors.
        event_key: the clip's event, e.g. ``kill_entity:sheep``.
        ticks: 20 Hz frames per decision step.
        period_steps: System 2's period, in steps.
        max_targets: slots per step (K).
        cfg: tracker thresholds.

    Returns:
        The ``TARGET_FIELDS`` arrays with a leading ``(S, max_targets)``, plus
        ``cursor`` ``(S, 2)`` px, ``hind_mask`` ``(S, 576)``, ``hind_visible``
        ``(S,)``, ``hit_step`` and ``calibration`` (bearing change against
        camera move, for consecutive tracked steps).
    """
    n = len(feats)
    camera = np.zeros((n, 2), dtype=np.float32)
    camera[:] = np.asarray(actions[: n * ticks, 0:2], dtype=np.float32).reshape(n, ticks, 2).sum(1)
    step_frames = np.arange(n) * ticks
    out: dict[str, Any] = empty_targets(max_targets, n)
    out["cursor"] = state[step_frames, CURSOR_X : CURSOR_Y + 1].astype(np.float32)
    out["hind_mask"] = np.zeros((n, feats.shape[1]), dtype=np.bool_)
    out["hind_visible"] = np.zeros(n, dtype=np.bool_)
    out["hit_step"] = -1
    calibration: list[tuple[float, float, float, float]] = []

    entity_at: dict[int, tuple[float, float] | None] = {}
    clicks_at: dict[int, list[tuple[float, float]]] = {}
    ticks_steps = range(0, n, period_steps)
    if event_key.startswith(WORLD_FAMILIES):
        hit = min(hit_frame(actions) // ticks, n - 1)
        masks, visible = hindsight_masks(feats, camera, hit, cfg)
        out["hind_mask"], out["hind_visible"], out["hit_step"] = masks, visible, hit
        for s in ticks_steps:
            entity_at[s] = centroid(torch.from_numpy(masks[s])) if visible[s] else None
    elif event_key.startswith(MENU_FAMILIES):
        clicks = menu_clicks(actions, state)
        gui = state[:, GUI_OPEN] >= 0.5
        for s in ticks_steps:
            frame = s * ticks
            upcoming = [(x, y) for f, x, y in clicks if f >= frame]
            clicks_at[s] = upcoming[:max_targets] if gui[frame] else []

    targets = TargetSet(max_targets, cfg)
    previous: tuple[bool, tuple[float, float] | None] = (False, None)
    for s in range(n):
        if s > 0:
            targets.advance(feats[s], (float(camera[s - 1, 0]), float(camera[s - 1, 1])))
        reseeded = False
        if s % period_steps == 0:
            targets.refresh(feats[s], entity_at.get(s), clicks_at.get(s, []))
            reseeded = entity_at.get(s) is not None
        slot = targets.slots[0]
        seen = slot.kind == KIND_ENTITY and slot.visible
        if seen and previous[0] and not reseeded and slot.bearing and previous[1]:
            calibration.append(
                (
                    slot.bearing[0] - previous[1][0],
                    slot.bearing[1] - previous[1][1],
                    float(camera[s - 1, 0]),
                    float(camera[s - 1, 1]),
                )
            )
        previous = (seen, slot.bearing if seen else None)
        for name, value in targets.observe().items():
            out[name][s] = value
    out["calibration"] = np.asarray(calibration, dtype=np.float32).reshape(-1, 4)
    return out
