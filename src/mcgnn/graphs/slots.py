"""Lettered slots (Set-of-Mark) for System 2: the hotbar always, and an open menu (E5).

Qwen cannot locate menu slots by coordinates: in E2b its answers for the
crafting result slot did not move with the slot at all (slope about 0,
status.md). Set-of-Mark prompting (Yang et al., arXiv 2310.11441) instead
marks regions on the image and lets the model answer a mark. Here the
regions are Minecraft's slots, and Qwen's object nodes name the slot an item
is on (``Node.slot``). System 1 then gets the slot's exact patches.

**Letters, not numbers** (user, 2026-10-13). Numbered slots were confused
with the stack counts Minecraft draws on them (stage 1: "oak log [16]", 16
being a count), and Qwen named "slot 1" for things outside any menu. A slot
is marked with letters (``slot_label``), which no count can look like.

**The hotbar is lettered A to I at all times** (user, 2026-10-13), so Qwen
can name the held item's slot and the slot the player switches to, and the
command for switching names the same letter (``commands.HOTBAR_LETTERS``).
Without a menu, a close-up of the HUD hotbar (``hud_hotbar``) follows the
frames; in a menu, the menu's own hotbar row (its bottom row) carries the
same letters A to I (``_letter_menu``), and every other slot gets a letter
from J on, in reading order.

**What a slot looks like** (measured on recorded 640×360 crafting frames,
2026-10-13): an 18-pixel square at GUI scale 1 (26 pixels for a large
result slot) with a bevelled border: a
dark top row and left column (grey about 51), a light bottom row and right
column (about 250), each a 17-pixel run, around a grey interior (about 135)
that an item icon may cover completely. The border is therefore detected,
not the interior. Other GUI scales repeat the pattern ``scale`` times larger.

``detect`` returns a menu's slots in reading order (top to bottom, then left
to right), lettered. **Qwen is shown the letters on a close-up, never on the
game frame** (user, 2026-10-13: marks drawn on the 640×360 frame covered the
slots' contents). A slot is about 18 pixels there, smaller than one of
Qwen's image tokens (about 32×32 pixels), so a mark small enough to leave
the item visible would be unreadable. ``closeup`` crops the slots, enlarges
them ``CLOSEUP_SCALE``× and letters each slot in a small corner label, so
both the item and its letter are legible; the game frames stay unmarked.
Both System 2 at evaluation and the annotation of training clips call
``slot_closeup``, so the marks are the same in both.

**Menu slots only when a menu is open.** Border-like edges occur in the world (white
wool or birch bark against a dark background), so slots are looked for only
when the game reports an open menu: the recordings' ``gui_open`` state, the
simulator's ``isGuiOpen``.

**Checked (2026-10-13)** on E2b's 150 crafting frames, each from a different
clip, whose true result-slot click is known:
- the click lies in a detected slot in 123 of 150;
- of the 27 misses, 15 are result slots under an item tooltip (hidden from
  Qwen too), 11 are clicks on recipe-book entries (buttons, not slots, not
  numbered), and 1 is unexplained;
- most frames give 43-48 slots (the inventory has 46);
- one dim inventory frame among the sheep frames gave only 4 slots.

**Two fixes after the legibility probe (2026-10-13)**, checked on the 177
menu frames of stage 1's sample: a dark area framed in light is not a slot
(``OUTSIDE_DARK``: the player preview's corner, tooltips; 124 false slots
removed, among them one real armour slot in 2 frames), and the inventory's
regular grid fills in slots whose border a stack count or the cursor hides
(``_complete_inventory``; 254 slots added, e.g. 3 occupied slots of 36 in
7xx-035028).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

DARK_MAX = 80  # a border's dark side: grey level at most this (measured about 51)
LIGHT_MIN = 225  # its light side: at least this (measured about 250)
GREY_SPREAD = 24  # both sides are grey: the channels differ by at most this
# Share of a border side that must match. The dark sides (top, left) are only covered by
# the cursor; the light sides (bottom, right) also by stack counts drawn over the corner.
DARK_SHARE = 0.85
LIGHT_SHARE = 0.5
OUTSIDE_DARK = 0.5  # share of the line just outside a dark side that may be dark too
SCALES = (1, 2)  # GUI scales searched; the one with the most slots wins
# Slot sizes in GUI pixels: the ordinary slot, and the large result slot of the crafting
# table, furnace, anvil and the like (missed until 2026-10-13: the user saw it unlettered).
SLOT_SIZES = (18, 26)
ROW_TOLERANCE = 6  # px: slots whose tops differ by less are on the same row


HOTBAR_SLOTS = 9


def slot_label(index: int) -> str:
    """The letters of the ``index``-th slot label (0-based): A … Z, then AA, AB, ….

    The first ``HOTBAR_SLOTS`` (A to I) are the hotbar's; a menu's other slots
    start at J.
    """
    label = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        label = chr(ord("A") + rest) + label
    return label


@dataclass(frozen=True)
class Slot:
    """A slot: its letters (``slot_label``) and its square in game-frame pixels."""

    label: str
    x: int  # top-left corner (the dark border's corner)
    y: int
    size: int  # 18 × the GUI scale

    @property
    def centre(self) -> tuple[float, float]:
        """The slot's centre in pixels."""
        return self.x + self.size / 2, self.y + self.size / 2

    def contains(self, x: float, y: float) -> bool:
        """Whether pixel ``(x, y)`` is inside the slot."""
        return self.x <= x < self.x + self.size and self.y <= y < self.y + self.size


def _runs(mask: npt.NDArray[np.bool_], length: int, axis: int) -> npt.NDArray[np.float32]:
    """Share of ``mask`` True over the ``length`` pixels from each position along ``axis``."""
    c = np.cumsum(
        np.pad(mask.astype(np.int32), [(1, 0) if a == axis else (0, 0) for a in (0, 1)]), axis=axis
    )
    if axis == 1:
        out = c[:, length:] - c[:, :-length]
        out = np.pad(out, [(0, 0), (0, length - 1)])
    else:
        out = c[length:, :] - c[:-length, :]
        out = np.pad(out, [(0, length - 1), (0, 0)])
    return out.astype(np.float32) / length


def _candidates(
    dark: npt.NDArray[np.bool_], light: npt.NDArray[np.bool_], scale: int, gui_size: int = 18
) -> list[tuple[float, int, int]]:
    """``(score, x, y)`` of every top-left corner of a ``gui_size`` slot matching at ``scale``."""
    side = (gui_size - 1) * scale  # each border run
    size = gui_size * scale
    h, w = dark.shape
    if size >= min(h, w):
        return []  # the frame is smaller than the slot
    top = _runs(dark, side, axis=1)  # [y, x]: dark run rightward from (x, y)
    left = _runs(dark, side, axis=0)  # dark run downward from (x, y)
    right = _runs(light, side, axis=0)  # light run downward
    bottom = _runs(light, side, axis=1)  # light run rightward
    ys, xs = np.mgrid[0 : h - size, 0 : w - size]
    dark_sides = np.minimum(top[ys, xs], left[ys, xs])
    light_sides = np.minimum(
        right[ys + scale, xs + size - scale], bottom[ys + size - scale, xs + scale]
    )
    # Just outside the dark top and left sides lies the menu's background or a
    # neighbour's light side, never more dark: a dark area framed in light (the
    # inventory's black player preview, stage 1) is not a slot.
    above = top[np.maximum(ys - scale, 0), xs]
    beside = left[ys, np.maximum(xs - scale, 0)]
    outside_dark = np.maximum(above, beside)
    s = dark_sides + light_sides
    hit = np.argwhere(
        (dark_sides >= DARK_SHARE) & (light_sides >= LIGHT_SHARE) & (outside_dark < OUTSIDE_DARK)
    )
    return [(float(s[y, x]), int(x), int(y)) for y, x in hit]


def detect(frame: npt.NDArray[np.uint8]) -> list[Slot]:
    """The menu slots in ``frame`` ``(H, W, 3)`` uint8 RGB, in reading order, lettered.

    Empty when no menu is open (no slot borders are found). Letters as
    ``_letter_menu`` gives them.
    """
    f = frame.astype(np.int16)
    grey = f.mean(-1)
    neutral = (f.max(-1) - f.min(-1)) <= GREY_SPREAD
    dark, light = neutral & (grey <= DARK_MAX), neutral & (grey >= LIGHT_MIN)
    best: list[tuple[int, int, int]] = []
    for scale in SCALES:
        kept: list[tuple[int, int, int]] = []
        for gui_size in SLOT_SIZES:
            found = _candidates(dark, light, scale, gui_size)
            found.sort(reverse=True)
            for _, x, y in found:  # one corner per slot: drop near-duplicates of a better one
                if all(abs(x - kx) > 2 * scale or abs(y - ky) > 2 * scale for kx, ky, _ in kept):
                    kept.append((x, y, gui_size * scale))
        if len(kept) > len(best):
            best = kept
    rows: list[list[tuple[int, int, int]]] = []
    for x, y, size in sorted(best, key=lambda s: (s[1], s[0])):
        if rows and abs(rows[-1][0][1] - y) < ROW_TOLERANCE:
            rows[-1].append((x, y, size))
        else:
            rows.append([(x, y, size)])
    rows = [sorted(row) for row in rows]
    return _letter_menu(_complete_inventory(rows, dark))


INVENTORY_GAP = 4  # GUI pixels between the main inventory's last row and the hotbar
WEAK_SIDE = 0.5  # a filled-in slot shows at least this share of its dark top or left side


def _complete_inventory(
    rows: list[list[tuple[int, int, int]]], dark: npt.NDArray[np.bool_]
) -> list[list[tuple[int, int, int]]]:
    """Rows of slots ``(x, y, size)`` with the inventory's grid filled in where slots were missed.

    A stack count drawn over a slot's bottom border, the cursor, or video
    compression can hide enough of a border that the slot is not found (stage
    1: 3 of 36 inventory slots in 7xx-035028, all holding items). Every menu
    showing the player's inventory ends with the same grid: 3 rows of 9
    slots one slot apart, then the hotbar ``INVENTORY_GAP`` GUI pixels
    lower. When the four bottom rows have that spacing and their columns
    are found (``_hotbar_columns``), each missing grid position is added if
    at least ``WEAK_SIDE`` of its dark top or left side is there. Otherwise
    the rows are returned unchanged.
    """
    if len(rows) < 4:
        return rows
    block = rows[-4:]
    size = block[-1][0][2]
    scale = size // 18
    tops = [int(np.median([y for _, y, _ in row])) for row in block]
    gaps = np.diff(tops)
    expected = (size, size, size + INVENTORY_GAP * scale)
    if any(abs(g - e) > ALIGN_PX for g, e in zip(gaps, expected, strict=True)):
        return rows
    columns = _hotbar_columns([slot for row in block for slot in row])
    if not columns:
        return rows
    side = 17 * scale
    filled = []
    for row, y in zip(block, tops, strict=True):
        row = list(row)
        for x in columns:
            if any(abs(x - rx) <= ALIGN_PX for rx, _, _ in row):
                continue
            top_side = dark[y, x : x + side].mean()
            left_side = dark[y : y + side, x].mean()
            if max(top_side, left_side) >= WEAK_SIDE:
                row.append((x, y, size))
        filled.append(sorted(row))
    return rows[:-4] + filled


def _letter_menu(rows: list[list[tuple[int, int, int]]]) -> list[Slot]:
    """Slots ``(x, y, size)`` in rows (top to bottom, each left to right), lettered.

    Every menu that shows the player's inventory has the hotbar as its bottom
    row, under the 3 rows of the main inventory and in the same 9 columns. The
    columns are found as 9 positions one slot apart among the four bottom
    rows' slots (``_hotbar_columns``), so a slot hidden by the cursor or a
    tooltip does not shift the others, and a stray square beside them (a
    recipe-book tab, stage 1) is not counted. The bottom row's slots in those columns get the
    hotbar letters A to I; every other slot a letter from J on, in reading
    order. Without such columns no slot is called a hotbar slot.
    """
    hotbar: dict[tuple[int, int, int], str] = {}
    if len(rows) >= 2:
        columns = _hotbar_columns([slot for row in rows[-4:] for slot in row])
        for x, y, size in rows[-1]:
            k = next((k for k, cx in enumerate(columns) if abs(x - cx) <= ALIGN_PX), None)
            if k is not None:
                hotbar[(x, y, size)] = slot_label(k)
    out: list[Slot] = []
    others = HOTBAR_SLOTS  # J is the first label after the hotbar's
    for row in rows:
        for x, y, size in row:
            if (x, y, size) in hotbar:
                out.append(Slot(hotbar[(x, y, size)], x, y, size))
            else:
                out.append(Slot(slot_label(others), x, y, size))
                others += 1
    return out


ALIGN_PX = 2  # slots in one column have left edges within this many pixels


def _hotbar_columns(slots: list[tuple[int, int, int]]) -> list[int]:
    """The left edges of 9 columns one slot apart among ``slots``, or [] if there are none.

    The distinct left edges are chained wherever the next is one slot width
    further (within ``ALIGN_PX``); the hotbar's columns are a chain of exactly
    ``HOTBAR_SLOTS``.
    """
    if not slots:
        return []
    size = Counter(size for _, _, size in slots).most_common(1)[0][0]  # the ordinary slot
    edges: list[int] = []
    for x in sorted(x for x, _, _ in slots):
        if not edges or x - edges[-1] > ALIGN_PX:
            edges.append(x)
    chains: list[list[int]] = [[edges[0]]]
    for x in edges[1:]:
        if abs(x - chains[-1][-1] - size) <= ALIGN_PX:
            chains[-1].append(x)
        else:
            chains.append([x])
    nine = [c for c in chains if len(c) == HOTBAR_SLOTS]
    return nine[0] if len(nine) == 1 else []


def slot_at(slots: list[Slot], x: float, y: float) -> Slot | None:
    """The slot containing pixel ``(x, y)``, if any (e.g. under the cursor)."""
    return next((s for s in slots if s.contains(x, y)), None)


CLOSEUP_SCALE = 3  # an 18 px slot becomes 54 px: larger than one image token
CLOSEUP_SLOT_PX = 54  # smaller slots (a GUI scale below 1) are enlarged more, to this
CLOSEUP_MARGIN = 6  # game pixels of menu kept around the outermost slots
LABEL_PX = 13  # label font size on the close-up: about a quarter of a slot's width per digit


def closeup(frame: npt.NDArray[np.uint8], slots: list[Slot]) -> npt.NDArray[np.uint8]:
    """``(h, w, 3)`` uint8: the frame around ``slots``, enlarged, each slot lettered.

    The crop spans every slot plus ``CLOSEUP_MARGIN`` game pixels, enlarged
    ``CLOSEUP_SCALE``× with nearest-neighbour sampling (pixel art stays
    sharp). Each label sits in its slot's top-left corner on a small black
    backing, covering a corner of the slot rather than the item; stack
    counts are drawn at the bottom right, away from it.
    """
    from PIL import Image, ImageDraw, ImageFont

    h, w = frame.shape[:2]
    x0 = max(min(s.x for s in slots) - CLOSEUP_MARGIN, 0)
    y0 = max(min(s.y for s in slots) - CLOSEUP_MARGIN, 0)
    x1 = min(max(s.x + s.size for s in slots) + CLOSEUP_MARGIN, w)
    y1 = min(max(s.y + s.size for s in slots) + CLOSEUP_MARGIN, h)
    k = max(CLOSEUP_SCALE, math.ceil(CLOSEUP_SLOT_PX / min(s.size for s in slots)))
    image = Image.fromarray(frame[y0:y1, x0:x1]).resize(
        ((x1 - x0) * k, (y1 - y0) * k), Image.Resampling.NEAREST
    )
    d = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=LABEL_PX)
    for s in slots:
        x, y = (s.x - x0) * k + 2, (s.y - y0) * k + 1
        left, top, right, bottom = d.textbbox((x, y), s.label, font=font)
        d.rectangle((left - 1, top - 1, right + 1, bottom + 1), fill=(0, 0, 0))
        d.text((x, y), s.label, fill=(255, 230, 0), font=font)
    return np.asarray(image)


MIN_SLOTS = 9  # an open menu shows at least the hotbar's 9; fewer found means none usable

# The HUD hotbar (no menu open): Minecraft draws it 182 × 22 GUI pixels, centred at the
# bottom of the screen, with a 1-pixel dark outline and 9 slots of 20 pixels from x = 1.
# On the 640×360 recordings and rollouts, one GUI pixel is usually one frame pixel (the
# outline's bottom row is 182 px long in 20 of 23 stage-1 clips); one clip shows it 122 px
# long (GUI scale 2/3), so the scale is measured, not assumed.
HUD_WIDTH, HUD_HEIGHT, HUD_PITCH = 182, 22, 20
OUTLINE_MAX = 25  # the outline's grey level is at most this (measured about 1)
CENTRE_TOLERANCE = 6  # px: the outline is centred on the screen within this


def hud_scale(frames: list[npt.NDArray[np.uint8]], previous: float = 1.0) -> float:
    """Frame pixels per GUI pixel of the HUD hotbar, measured on ``frames`` ``(H, W, 3)``.

    The hotbar's dark outline runs along the frame's bottom row, centred,
    ``HUD_WIDTH`` GUI pixels long. Frames where no such run is found (a menu
    over it, a dark scene merging with it) are skipped; with none found,
    ``previous`` is kept (the GUI scale does not change within an episode;
    callers pass the last measured value, and 1.0 at the start).
    """
    found = []
    for frame in frames:
        f = frame[-1].astype(np.int16)  # the bottom row, (W, 3)
        w = f.shape[0]
        dark = ((f.max(-1) - f.min(-1)) <= GREY_SPREAD) & (f.mean(-1) <= OUTLINE_MAX)
        x = 0
        while x < w:  # each run of dark pixels
            if not dark[x]:
                x += 1
                continue
            start = x
            while x < w and dark[x]:
                x += 1
            length = x - start
            centred = abs(start + length / 2 - w / 2) <= CENTRE_TOLERANCE
            if centred and 0.1 * w <= length <= 0.6 * w:
                found.append(length / HUD_WIDTH)
    return float(np.median(found)) if found else previous


def hud_hotbar(frame: npt.NDArray[np.uint8], scale: float) -> list[Slot]:
    """The 9 HUD hotbar slots A to I of ``frame`` ``(H, W, 3)``, at GUI ``scale``.

    Each slot is the 20 GUI pixels square of the hotbar texture around one
    item, in frame pixels.
    """
    h, w = frame.shape[:2]
    x0 = w / 2 - HUD_WIDTH * scale / 2
    y0 = h - HUD_HEIGHT * scale
    size = round(HUD_PITCH * scale)
    return [
        Slot(slot_label(k), round(x0 + (1 + HUD_PITCH * k) * scale), round(y0 + scale), size)
        for k in range(HOTBAR_SLOTS)
    ]


def slot_closeup(
    frame: npt.NDArray[np.uint8], menu_open: bool, scale: float = 1.0
) -> tuple[npt.NDArray[np.uint8], list[Slot]]:
    """The lettered close-up for ``frame`` and its slots (in game-frame pixels).

    With a menu open and at least ``MIN_SLOTS`` of its slots found: the
    menu's close-up, its hotbar row lettered A to I. Otherwise the HUD
    hotbar's close-up (``hud_hotbar`` at GUI ``scale``), lettered A to I.
    The game frame itself is never marked.
    """
    if menu_open:
        slots = detect(frame)
        if len(slots) >= MIN_SLOTS:
            return closeup(frame, slots), slots
    slots = hud_hotbar(frame, scale)
    return closeup(frame, slots), slots
