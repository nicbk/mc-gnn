"""The fixed executor (C5): a move-edge decision → the ticks of cursor moves and clicks.

It reproduces the dataset's script (features/relational-crafting/
data-findings.md), so the frames the policy decides on in evaluation look like
the training frames:

- the cursor moves in a straight line to a slot's centre, the same camera
  delta each tick, over ``move_ticks(distance)`` ticks (the data: 6-13);
- it rests ``REST_TICKS``, holds the button ``PRESS_TICKS``, then waits
  ``AFTER_TICKS`` with the button up;
- in GUI mode the simulator moves the cursor ``yaw / YAW_PER_PX`` px right and
  ``pitch / PITCH_PER_PX`` px down per tick: the ratios fitted on the data
  (0.144 and 0.145, 1st-99th percentile within 1e-6) and checked by replaying an
  episode in MineStudio.

Clicks per decision (``parse`` module docstring): a slot → grid cell is left on the
slot, right on the cell; held → grid cell is right on the cell; held →
inventory is left on the slot; output → inventory is left on the output, left
on the slot. Stop takes no ticks.

The executor does not observe the cursor: it keeps the position it moved it to
(``Executor.cursor``), starting at the screen centre, where the GUI opens it.

**Parking** (``park``): before the first decision and after each decision's
clicks the cursor moves to ``PARK``, blank GUI panel between the grid and the
output (the pointer and a held stack drawn there cover no slot, and nothing is
hovered, so no tooltip), so the frame the policy then sees has every slot clean
(``frames`` module docstring).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mcgnn.crafting.layout import CENTRES, GRID, HELD_NODE, ROLES
from mcgnn.crafting.parse import STOP

YAW_PER_PX, PITCH_PER_PX = 0.144, 0.145
REST_TICKS, PRESS_TICKS, AFTER_TICKS = 2, 4, 1
START = (320.0, 180.0)  # where the GUI opens the cursor (the data's first state)
PARK = (330.0, 106.0)
PARK_WAIT = 2  # ticks at the park before the frame is used


def move_ticks(distance: float) -> int:
    """Ticks for a move of ``distance`` px: 6 up to 78 px, then 13 px per tick (the data's range)."""
    return max(6, int(np.ceil(distance / 13.0)))


@dataclass
class Executor:
    """Turns decisions into simulator actions, keeping the cursor position."""

    cursor: tuple[float, float] = START
    log: list[tuple[str, int]] = field(default_factory=list)  # (button, slot) clicked, in order

    def clicks(self, source: int, target: int) -> list[tuple[str, int]]:
        """The ``(button, slot)`` clicks of a decision (module docstring)."""
        if source == STOP:
            return []
        to_grid = ROLES[target] == GRID
        place = ("R" if to_grid else "L", target)
        if source == HELD_NODE:
            return [place]
        return [("L", source), place]

    def _move(self, x: float, y: float, noop: dict[str, Any]) -> list[dict[str, Any]]:
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        n = move_ticks(float(np.hypot(dx, dy)))
        out = []
        for _ in range(n):
            a = dict(noop)
            a["camera"] = np.array([dy / n * PITCH_PER_PX, dx / n * YAW_PER_PX])
            out.append(a)
        self.cursor = (x, y)
        return out

    def park(self, noop: dict[str, Any]) -> list[dict[str, Any]]:
        """Ticks that move the cursor to ``PARK`` and wait there."""
        return self._move(*PARK, noop) + [dict(noop) for _ in range(PARK_WAIT)]

    def ticks(self, source: int, target: int, noop: dict[str, Any]) -> list[dict[str, Any]]:
        """The simulator actions (MineStudio env actions) of one decision, parking at the end."""
        out = []
        for button, slot in self.clicks(source, target):
            out += self._move(float(CENTRES[slot][0]), float(CENTRES[slot][1]), noop)
            out += [dict(noop) for _ in range(REST_TICKS)]
            key = "attack" if button == "L" else "use"
            for _ in range(PRESS_TICKS):
                a = dict(noop)
                a[key] = 1
                out.append(a)
            out += [dict(noop) for _ in range(AFTER_TICKS)]
            self.log.append((button, slot))
        return out + self.park(noop)
