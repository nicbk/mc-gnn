"""Can Qwen read the slot letters? A probe with known answers (E5; user question 2026-10-13).

The belief and choose calls show Qwen a lettered close-up (``slots.slot_closeup``)
and expect it to name the slot an item is on by its letters. The letters are
about 10 pixels tall, inside one of Qwen's 32-pixel image tokens, so whether
Qwen reads them is measured, not assumed. On each close-up of a sample, Qwen
answers three questions whose answers code knows from the pixels:

- **read:** every letter code, row by row; the truth is the slots' labels in
  reading order (the close-up's own order);
- **items** (menus): which slots of the inventory's four bottom rows (the
  main inventory and the hotbar) hold an item; the truth compares each
  slot's interior with the empty-slot grey (``occupied``), which links the
  letters to what is under them. Other slots are left out: empty armour,
  shield and fuel slots show outline icons that would count as items;
- **held** (the HUD hotbar): which slot is highlighted; the truth is the slot
  under Minecraft's white selection frame (``highlighted``), the slot Qwen
  must name for the item in hand.

Questions are asked one per call, on the close-up alone, with the same
decoding as the annotation.
"""

from __future__ import annotations

import difflib
import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

    from mcgnn.graphs.slots import Slot

INTRO = (
    "This is an enlarged close-up of part of a Minecraft screen: the hotbar, or an open "
    "menu. Each slot has a letter code (one or two capital letters) in a small black box at "
    "its top-left corner; a number at a slot's bottom right is how many items it holds."
)
QUESTIONS = {
    "read": "List every letter code you can see, row by row from the top, each row from left "
    "to right, separated by spaces. Reply with the codes only.",
    "items": "Which slots hold an item? Reply with their letter codes separated by spaces, or "
    '"none". Reply with the codes only.',
    "held": "Which slot is highlighted with a white frame (the selected slot)? Reply with its "
    "letter code only.",
}
MAX_TOKENS = 200  # a menu has up to about 48 codes of 1-2 letters

EMPTY_TOLERANCE = 24  # grey levels: a pixel this close to the empty-slot colour is empty
ITEM_SHARE = 0.08  # a slot holds an item when more of its interior than this is not empty
HIGHLIGHT_MIN = 150  # the selection frame's grey level is at least this (measured 210-245)
OTHERS_MAX = 100  # and the hotbar's outline elsewhere at most this (measured about 1)


def codes(answer: str) -> list[str]:
    """The letter codes in an answer, in order (1-2 capital letters each)."""
    return re.findall(r"\b[A-Z]{1,2}\b", answer)


ROW_TOLERANCE = 6  # px: slots whose tops differ by less are on the same row (as slots.py)


def inventory_rows(slots: list[Slot]) -> list[Slot]:
    """The slots of the four lowest rows of a menu: the main inventory and the hotbar."""
    tops: list[int] = []
    for y in sorted({s.y for s in slots}, reverse=True):
        if all(abs(y - t) >= ROW_TOLERANCE for t in tops):
            tops.append(y)
    lowest = tops[:4]
    return [s for s in slots if any(abs(s.y - t) < ROW_TOLERANCE for t in lowest)]


def occupied(frame: npt.NDArray[np.uint8], slots: list[Slot]) -> list[str]:
    """The labels of menu ``slots`` that hold an item in ``frame`` ``(H, W, 3)`` uint8.

    A slot's interior (inside its 1-GUI-pixel border) is compared with the
    empty-slot colour, taken as the median interior colour over all slots
    (most menu slots are empty). A slot whose interior differs on more than
    ``ITEM_SHARE`` of its pixels holds something.
    """
    interiors = []
    for s in slots:
        b = max(1, s.size // 18)  # the border is one GUI pixel
        interiors.append(frame[s.y + b : s.y + s.size - b, s.x + b : s.x + s.size - b])
    empty = np.median(np.concatenate([i.reshape(-1, 3) for i in interiors]), axis=0)
    out = []
    for s, interior in zip(slots, interiors, strict=True):
        far = np.abs(interior.astype(np.int16) - empty).max(-1) > EMPTY_TOLERANCE
        if far.mean() > ITEM_SHARE:
            out.append(s.label)
    return out


def highlighted(frame: npt.NDArray[np.uint8], hotbar: list[Slot]) -> str | None:
    """The label of the HUD hotbar slot under the white selection frame, or None if unclear.

    The selection frame covers the hotbar's dark top outline (one GUI pixel
    above the slots) over its slot only. The top outline's brightness is
    measured above each slot; exactly one must be bright.
    """
    tops = []
    for s in hotbar:
        y = s.y - max(1, round(s.size / 20))  # the outline row just above the slot
        tops.append(float(frame[y, s.x + 2 : s.x + s.size - 2].mean()))
    bright = [i for i, t in enumerate(tops) if t >= HIGHLIGHT_MIN]
    others_dark = all(t <= OTHERS_MAX for i, t in enumerate(tops) if i not in bright)
    return hotbar[bright[0]].label if len(bright) == 1 and others_dark else None


def score_read(answer: str, truth: list[str]) -> dict[str, Any]:
    """Exact match of the codes read, and their similarity to the truth in order (0-1)."""
    got = codes(answer)
    return {
        "exact": got == truth,
        "similarity": difflib.SequenceMatcher(a=got, b=truth).ratio(),
    }


def score_set(answer: str, truth: list[str]) -> dict[str, Any]:
    """Precision and recall of the codes named against the true set (None where undefined)."""
    got, want = set(codes(answer)), set(truth)
    hits = len(got & want)
    return {
        "exact": got == want,
        "precision": hits / len(got) if got else None,
        "recall": hits / len(want) if want else None,
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per question and close-up kind (hotbar or menu): counts and mean scores."""
    out: dict[str, Any] = {}
    for question in QUESTIONS:
        for kind in ("hotbar", "menu"):
            part = [r for r in rows if r["question"] == question and r["kind"] == kind]
            if not part:
                continue
            entry: dict[str, Any] = {"n": len(part)}
            for metric in ("exact", "similarity", "precision", "recall"):
                values = [r[metric] for r in part if r.get(metric) is not None]
                if values:
                    entry[metric] = round(float(np.mean(values)), 3)
            out[f"{question}_{kind}"] = entry
    return out


def probe_items(clips: list[Any], period: int) -> list[dict[str, Any]]:
    """The probe's questions on every tick's close-up of ``clips`` (``annotate.ClipInput``).

    Each item: ``clip_id``, ``step``, ``kind`` ("hotbar" or "menu"),
    ``question``, ``image`` (the close-up, ``(h, w, 3)`` uint8) and ``truth``
    (labels). The close-ups are made as the annotation makes them
    (``annotate.causal_images``, the hotbar scale chained per clip). A menu
    asks "read" and "items"; the hotbar "read" and, where the selection
    frame is clear, "held".
    """
    from mcgnn.graphs.annotate import causal_images, watch_frame_steps
    from mcgnn.graphs.slots import HOTBAR_SLOTS

    items: list[dict[str, Any]] = []
    for clip in clips:
        scale = 1.0
        for step in range(0, clip.n_steps, period):
            steps = watch_frame_steps(step, period)
            images, slots, scale = causal_images(clip, steps, scale)
            frame, closeup = clip.frame_at(steps[-1]), images[-1]
            menu = clip.menu_open(steps[-1]) and len(slots) > HOTBAR_SLOTS
            base = {"clip_id": clip.clip_id, "step": step, "kind": "menu" if menu else "hotbar"}
            items.append({**base, "question": "read", "image": closeup,
                          "truth": [s.label for s in slots]})  # fmt: skip
            if menu:
                truth = occupied(frame, inventory_rows(slots))
                items.append({**base, "question": "items", "image": closeup, "truth": truth})
            elif (held := highlighted(frame, slots)) is not None:
                items.append({**base, "question": "held", "image": closeup, "truth": [held]})
    return items


def score(item: dict[str, Any], answer: str) -> dict[str, Any]:
    """One stored row: the item without its image, the answer, and its scores."""
    scorer = score_read if item["question"] == "read" else score_set
    row = {k: v for k, v in item.items() if k != "image"}
    return {**row, "answer": answer, **scorer(answer, item["truth"])}
