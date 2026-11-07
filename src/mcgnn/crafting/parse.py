"""A scripted episode's clicks → the move-edge decisions the policy learns (C5).

The dataset's script (features/relational-crafting/data-findings.md) crafts
by hand with left (``attack``) and right (``use``) clicks on slot centres. A
**decision** is one move edge ``(source, target)`` or stop, carried out by
the executor (``executor``) with the same clicks:

| Decision | Clicks | Game effect |
|---|---|---|
| slot → grid cell | L slot, R cell | pick the stack up, place one |
|  | (data also: L slot, L cell) | a single item: the same effect |
| held → grid cell | R cell | place one more from the held stack |
| held → inv. slot | L slot | put the held stack down |
| output → inv. slot | L output, L slot | take the crafted item |
| stop | — | end |

Parsing walks the clicks keeping whether a stack is held. A left click on an
inventory slot is a **pick-up** when the next click is on the grid (picking
up is always followed by placing), and otherwise a **put-down** of the held
stack. The script places with a right click, or, for an item that is alone in
its slot, with a left click (the whole one-item stack); both leave one item in
the cell, so both are the same decision, and the executor always uses the
right click. A held stack that runs out (its last item placed) is
noticed the same way: the next left click is then a pick-up (or a click on
the output). Anything else
(a right click outside the grid, a left click on the grid, a click while the
pattern does not fit) raises ``ParseError``: gate 1 requires none.

Each decision also has the tick of its **decision frame** (the first tick of
the cursor's move to the decision's first click) and of that first click
(``press``). Nothing is clicked in between, so every frame of that span shows
the state the decision is made on (``frames.clean_crops`` takes its crops from
it). ``holding`` follows one rule, which the executor keeps too: a stack is
held from a pick-up until it is put down or the output is taken. A stack that
runs out on its last placement still counts as held (the parser, like the
executor, cannot see counts).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcgnn.crafting.layout import GRID, HELD_NODE, HOTBAR, INVENTORY, OUTPUT, ROLES, slot_at

STOP = -1  # a decision's source and target when it is "stop"
LEFT, RIGHT = 9, 10  # GameWAM action columns: attack (left click), use (right click)


class ParseError(ValueError):
    """An episode whose clicks do not follow the script's pattern."""


@dataclass(frozen=True)
class Click:
    """One left or right click of an episode, on a layout slot."""

    tick: int  # the tick the button goes down
    button: str  # "L" or "R"
    slot: int  # layout slot id


@dataclass(frozen=True)
class Decision:
    """One move edge (or stop) and the tick of the frame it is decided on."""

    source: int  # slot id, HELD_NODE, or STOP
    target: int  # slot id or STOP
    tick: int  # decision frame
    holding: bool  # whether a stack is on the cursor in that frame (see the module docstring)
    press: int  # the tick its first click goes down (the episode's length for stop)


def clicks(actions: np.ndarray, cursor: np.ndarray) -> list[Click]:
    """The episode's clicks in order.

    Args:
        actions: ``(T, 22)`` float32 GameWAM actions.
        cursor: ``(T, 2)`` float32 cursor pixel (x, y) at each tick.
    """
    out = []
    for col, name in ((LEFT, "L"), (RIGHT, "R")):
        down = actions[:, col] > 0.5
        starts = np.flatnonzero(np.r_[down[0], down[1:] & ~down[:-1]])
        for t in starts:
            slot = slot_at(*cursor[t])
            if slot < 0:
                raise ParseError(f"{name} click at {tuple(cursor[t])} on no slot (tick {t})")
            out.append(Click(int(t), name, slot))
    return sorted(out, key=lambda c: c.tick)


def _move_start(actions: np.ndarray, after: int, before: int) -> int:
    """The tick the cursor starts moving toward a click at ``before`` (frames ``after``-``before``).

    The last tick in ``[after, before)`` with no camera movement before the move;
    ``after`` itself if the cursor moves at once.
    """
    moving = np.abs(actions[after:before, :2]).sum(1) > 0
    first = np.flatnonzero(moving)
    return after + int(first[0]) if len(first) else before


def decisions(actions: np.ndarray, cursor: np.ndarray) -> list[Decision]:
    """The episode as move-edge decisions, ending with stop (module docstring)."""
    cl = clicks(actions, cursor)
    out: list[Decision] = []
    holding = False  # whether a stack is on the cursor, as the clicks show (for parsing)
    held = False  # the reported rule (module docstring): from a pick-up to a put-down or output
    released = 0  # the tick after which the next decision's movement can start
    i = 0
    while i < len(cl):
        c = cl[i]
        nxt = cl[i + 1] if i + 1 < len(cl) else None
        role = ROLES[c.slot]
        tick = _move_start(actions, released, c.tick)
        in_inventory = role in (INVENTORY, HOTBAR)
        if c.button == "L" and in_inventory and nxt and ROLES[nxt.slot] == GRID:
            # Pick up, then place: one item (R; the rest stays held) or the whole stack (L, which
            # the script does only with single items, so nothing stays held).
            out.append(Decision(c.slot, nxt.slot, tick, held, c.tick))
            holding, held, i = nxt.button == "R", True, i + 2
        elif c.button == "R" and role == GRID and holding:
            out.append(Decision(HELD_NODE, c.slot, tick, held, c.tick))  # one more from the stack
            i += 1
        elif c.button == "L" and in_inventory and holding:
            out.append(Decision(HELD_NODE, c.slot, tick, held, c.tick))  # put the stack down
            holding, held, i = False, False, i + 1
        elif c.button == "L" and role == OUTPUT:  # a held stack must have run out
            if not (nxt and nxt.button == "L" and ROLES[nxt.slot] in (INVENTORY, HOTBAR)):
                raise ParseError(f"output taken at tick {c.tick} but not put in the inventory")
            out.append(Decision(c.slot, nxt.slot, tick, held, c.tick))
            holding, held, i = False, False, i + 2
        else:
            raise ParseError(
                f"{c.button} click on slot {c.slot} (holding={holding}, tick {c.tick})"
            )
        released = cl[i - 1].tick + 1
        while released < len(actions) and actions[released, [LEFT, RIGHT]].max() > 0.5:
            released += 1  # wait for the button to come up
    out.append(Decision(STOP, STOP, len(actions) - 1, held, len(actions)))
    return out
