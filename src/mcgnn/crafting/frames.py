"""What the policy sees at a decision: a clean crop of every slot, and the held stack.

**Occlusion.** At the dataset's decision frames the cursor rests on the slot it
just clicked: the pointer covers part of it, the slot is drawn highlighted,
and an item under an empty hand gets a tooltip that covers its neighbours.
Gate 3 found every remaining misidentified crop to be one of these (2026-11-06),
so the policy never sees an occluded crop:

- **training** (``clean_crops``): each slot's crop comes from the first frame,
  between the decision frame and the next click, in which neither the pointer
  (``pointer_box``) nor a tooltip (``has_tooltip``) covers it. Nothing is
  clicked in that span, so every slot shows the decision-time state; the
  decision frame is the fallback for a slot never clean in it;
- **evaluation**: the executor parks the cursor on blank GUI panel after its
  clicks (``executor.PARK``), so one frame has every slot clean.

**The held stack** is not cropped at the cursor (where it is drawn over whatever
is under it): its node shows the crop of the slot it was picked up from, as
that crop was at the pick-up decision; with nothing held, the empty-slot crop.
Whether a stack is held follows the parser's rule (``parse.Decision.holding``),
which the executor also keeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mcgnn.crafting.layout import CENTRES, CROP, crops

if TYPE_CHECKING:
    from pathlib import Path

POINTER = (-1, -1, 12, 18)  # the arrow sprite's box (x0, y0, x1, y1) relative to the hotspot, px
TOOLTIP_SHARE = 0.03  # a crop whose share of tooltip-coloured pixels exceeds this is covered


def pointer_box(cursor: tuple[float, float]) -> tuple[float, float, float, float]:
    """The pointer sprite's box ``(x0, y0, x1, y1)`` px for a cursor at ``(x, y)``."""
    x, y = cursor
    return (x + POINTER[0], y + POINTER[1], x + POINTER[2], y + POINTER[3])


def under_pointer(cursor: tuple[float, float]) -> np.ndarray:
    """``(N_SLOTS,)`` bool: slots whose crop box the pointer sprite overlaps."""
    x0, y0, x1, y1 = pointer_box(cursor)
    half = CROP / 2
    cx, cy = CENTRES[:, 0], CENTRES[:, 1]
    return (cx - half < x1) & (cx + half > x0) & (cy - half < y1) & (cy + half > y0)


def has_tooltip(slot_crops: np.ndarray) -> np.ndarray:
    """``(N,)`` bool: crops ``(N, 16, 16, 3)`` covered by a tooltip.

    A tooltip is a near-black purple box (RGB about (16, 0, 16)): green near 0,
    red and blue low and equal. No ingredient icon has such pixels (a stick's
    dark brown has red well above blue).
    """
    c = slot_crops.astype(np.int16)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    tip = (g < 12) & (r < 48) & (b < 48) & (np.abs(r - b) < 16)
    return tip.mean((1, 2)) > TOOLTIP_SHARE


def clean_crops(
    frames: dict[int, np.ndarray], cursors: np.ndarray, start: int, stop: int
) -> np.ndarray:
    """``(N_SLOTS, 16, 16, 3)``: each slot's first clean crop in frames ``start``..``stop - 1``.

    ``frames``: ``{tick: (360, 640, 3) uint8}`` covering the span; ``cursors``:
    ``(T, 2)`` the episode's cursor pixel per tick. A slot never clean in the
    span keeps its crop at ``start``.
    """
    out = crops(frames[start]).copy()
    done = np.zeros(len(out), dtype=bool)
    for t in range(start, max(stop, start + 1)):
        c = crops(frames[t])
        # The recorded cursor can be a tick off the rendered frame (pointer fragments were left
        # in crops judged clean, 2026-11-06): a slot counts as covered if the pointer was over
        # it at the tick before, at, or after.
        near = [tuple(cursors[u]) for u in (t - 1, t, t + 1) if 0 <= u < len(cursors)]
        pointer = np.any([under_pointer(xy) for xy in near], axis=0)
        clean = ~pointer & ~has_tooltip(c) & ~done
        out[clean] = c[clean]
        done |= clean
        if done.all():
            break
    return out


def read_all(video: Path) -> dict[int, np.ndarray]:
    """``{tick: (360, 640, 3) uint8 RGB}`` for every frame of an episode's MP4."""
    import av

    with av.open(str(video)) as container:
        return {i: f.to_ndarray(format="rgb24") for i, f in enumerate(container.decode(video=0))}
