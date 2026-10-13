"""Numbered menu slots (Set-of-Mark) for System 2 in menus (E5; user decision 2026-10-13).

Qwen cannot locate menu slots by coordinates: in E2b its answers for the
crafting result slot did not move with the slot at all (slope about 0,
status.md). Set-of-Mark prompting (Yang et al., arXiv 2310.11441) instead
marks regions on the image with numbers and lets the model answer a number.
Here the regions are Minecraft's menu slots, found by their drawn border, and
Qwen's object nodes name the slot an item is on (``Node.slot``). System 1 then
gets the slot's exact patches.

**What a slot looks like** (measured on recorded 640×360 crafting frames,
2026-10-13): an 18-pixel square at GUI scale 1 with a bevelled border: a
dark top row and left column (grey about 51), a light bottom row and right
column (about 250), each a 17-pixel run, around a grey interior (about 135)
that an item icon may cover completely. The border is therefore detected,
not the interior. Other GUI scales repeat the pattern ``scale`` times larger.

``detect`` returns the slots in reading order (top to bottom, then left to
right), numbered from 1; ``mark`` draws the numbers on a copy of the frame
for Qwen. Both System 2 at evaluation and the annotation of training clips
call ``menu_marks``, so the marks are the same in both.

**Only when a menu is open.** Border-like edges occur in the world (white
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
"""

from __future__ import annotations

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
SCALES = (1, 2)  # GUI scales searched; the one with the most slots wins
ROW_TOLERANCE = 6  # px: slots whose tops differ by less are on the same row


@dataclass(frozen=True)
class Slot:
    """A detected slot: its number (1-based, reading order) and its square in pixels."""

    number: int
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
    dark: npt.NDArray[np.bool_], light: npt.NDArray[np.bool_], scale: int
) -> list[tuple[float, int, int]]:
    """``(score, x, y)`` of every top-left corner whose four border sides match at ``scale``."""
    side = 17 * scale  # each border run
    size = 18 * scale
    h, w = dark.shape
    top = _runs(dark, side, axis=1)  # [y, x]: dark run rightward from (x, y)
    left = _runs(dark, side, axis=0)  # dark run downward from (x, y)
    right = _runs(light, side, axis=0)  # light run downward
    bottom = _runs(light, side, axis=1)  # light run rightward
    ys, xs = np.mgrid[0 : h - size, 0 : w - size]
    dark_sides = np.minimum(top[ys, xs], left[ys, xs])
    light_sides = np.minimum(
        right[ys + scale, xs + size - scale], bottom[ys + size - scale, xs + scale]
    )
    s = dark_sides + light_sides
    hit = np.argwhere((dark_sides >= DARK_SHARE) & (light_sides >= LIGHT_SHARE))
    return [(float(s[y, x]), int(x), int(y)) for y, x in hit]


def detect(frame: npt.NDArray[np.uint8]) -> list[Slot]:
    """The menu slots in ``frame`` ``(H, W, 3)`` uint8 RGB, numbered in reading order.

    Empty when no menu is open (no slot borders are found).
    """
    f = frame.astype(np.int16)
    grey = f.mean(-1)
    neutral = (f.max(-1) - f.min(-1)) <= GREY_SPREAD
    dark, light = neutral & (grey <= DARK_MAX), neutral & (grey >= LIGHT_MIN)
    best: list[tuple[int, int, int]] = []
    for scale in SCALES:
        found = _candidates(dark, light, scale)
        found.sort(reverse=True)
        kept: list[tuple[int, int, int]] = []
        for _, x, y in found:  # one corner per slot: drop near-duplicates of a better one
            if all(abs(x - kx) > 2 * scale or abs(y - ky) > 2 * scale for kx, ky, _ in kept):
                kept.append((x, y, 18 * scale))
        if len(kept) > len(best):
            best = kept
    rows: list[list[tuple[int, int, int]]] = []
    for x, y, size in sorted(best, key=lambda s: (s[1], s[0])):
        if rows and abs(rows[-1][0][1] - y) < ROW_TOLERANCE:
            rows[-1].append((x, y, size))
        else:
            rows.append([(x, y, size)])
    ordered = [s for row in rows for s in sorted(row)]
    return [Slot(i + 1, x, y, size) for i, (x, y, size) in enumerate(ordered)]


def slot_at(slots: list[Slot], x: float, y: float) -> Slot | None:
    """The slot containing pixel ``(x, y)``, if any (e.g. under the cursor)."""
    return next((s for s in slots if s.contains(x, y)), None)


def mark(frame: npt.NDArray[np.uint8], slots: list[Slot]) -> npt.NDArray[np.uint8]:
    """A copy of ``frame`` with each slot's number drawn in its top-left corner.

    Small yellow digits on a black backing, so they stay readable over items
    and do not hide the item's middle.
    """
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    d = ImageDraw.Draw(image)
    for s in slots:
        text = str(s.number)
        left, top, right, bottom = d.textbbox((s.x + 1, s.y), text)
        d.rectangle((left - 1, top, right, bottom), fill=(0, 0, 0))
        d.text((s.x + 1, s.y), text, fill=(255, 230, 0))
    return np.asarray(image)


MIN_SLOTS = 9  # an open menu shows at least the hotbar's 9; fewer found means none usable


def menu_marks(
    frame: npt.NDArray[np.uint8], menu_open: bool
) -> tuple[npt.NDArray[np.uint8], list[Slot]]:
    """The frame System 2 is shown, and the slots numbered on it.

    No menu open, or fewer than ``MIN_SLOTS`` slots found: the frame
    unchanged and no slots.
    """
    if not menu_open:
        return frame, []
    slots = detect(frame)
    if len(slots) < MIN_SLOTS:
        return frame, []
    return mark(frame, slots), slots
