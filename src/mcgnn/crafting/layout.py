"""The crafting table GUI's slots at 640×360: ids, roles, pixel centres and crops.

Measured on the dataset (features/relational-crafting/data-findings.md): every
one of the scripted episodes' 30,033 clicks lands exactly on one of these
centres, and MineStudio renders the same GUI at the same place.

Slot ids (the policy's nodes, ``N_SLOTS`` of them, then the held stack):

| ids | role | where |
|---|---|---|
| 0-8 | grid | the 3×3 crafting grid, row-major from the top left |
| 9 | output | the result slot |
| 10-36 | inventory | the main inventory, row-major from the top left |
| 37-45 | hotbar | the hotbar, left to right |
| 46 | held | the stack on the cursor (no slot of its own) |

MineStudio's inventory numbering (``InitInventoryCallback``) is hotbar 0-8, then
the main inventory 9-35 row-major: ``mc_slot`` maps between them.
"""

from __future__ import annotations

import numpy as np

GRID, OUTPUT, INVENTORY, HOTBAR, HELD = range(5)
ROLE_NAMES = ("grid", "output", "inventory", "hotbar", "held")
N_SLOTS = 46  # real slots; the held stack is node N_SLOTS
HELD_NODE = N_SLOTS
N_NODES = N_SLOTS + 1
PITCH = 18  # px between slot centres
CROP = 16  # px: a slot's item area (the icon is 16×16 inside the 18 px slot)


def _centres() -> np.ndarray:
    xy = [(270 + PITCH * c, 122 + PITCH * r) for r in range(3) for c in range(3)]
    xy.append((364, 140))
    xy += [(248 + PITCH * c, 189 + PITCH * r) for r in range(3) for c in range(9)]
    xy += [(248 + PITCH * c, 247) for c in range(9)]
    return np.array(xy, dtype=np.int64)


CENTRES = _centres()  # (N_SLOTS, 2) int64 pixel (x, y) of each slot's centre
ROLES = np.array([GRID] * 9 + [OUTPUT] + [INVENTORY] * 27 + [HOTBAR] * 9 + [HELD])  # (N_NODES,)


def slot_at(x: float, y: float) -> int:
    """The slot whose centre is within half a pitch of ``(x, y)``; -1 for none."""
    d = np.abs(CENTRES - np.array([x, y])).max(1)
    i = int(d.argmin())
    return i if d[i] <= PITCH / 2 else -1


def grid_cell(slot: int) -> tuple[int, int]:
    """``(row, col)`` of a grid slot (0-8)."""
    if not 0 <= slot < 9:
        raise ValueError(f"slot {slot} is not in the grid")
    return divmod(slot, 3)


def mc_slot(slot: int) -> int:
    """MineStudio's inventory index of an inventory or hotbar slot id."""
    if ROLES[slot] == INVENTORY:
        return 9 + (slot - 10)
    if ROLES[slot] == HOTBAR:
        return slot - 37
    raise ValueError(f"slot {slot} ({ROLE_NAMES[ROLES[slot]]}) is not in the player's inventory")


def slot_of_mc(index: int) -> int:
    """The slot id of MineStudio inventory index ``index`` (0-35)."""
    return 37 + index if index < 9 else 10 + (index - 9)


def crops(frame: np.ndarray) -> np.ndarray:
    """``(N_SLOTS, CROP, CROP, 3)`` uint8: each slot's item area from ``frame`` ``(360, 640, 3)``.

    The crop is the 16×16 px centred on the slot (the icon and its count digits);
    the held stack is not a slot and has no crop here (``frames.held_crop``).
    """
    half = CROP // 2
    return np.stack([frame[y - half : y + half, x - half : x + half] for x, y in CENTRES])
