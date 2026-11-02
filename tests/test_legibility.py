"""The slot-letter legibility probe (mcgnn.graphs.legibility): truths, scores, the engine call.

The probe's truths come from pixels, so each is checked here on frames
drawn the way Minecraft draws them, with known answers.
"""

from __future__ import annotations

import numpy as np

from mcgnn.graphs import legibility
from mcgnn.graphs.slots import detect, hud_hotbar


def _menu(rows: int = 4, filled: tuple[tuple[int, int], ...] = ()) -> np.ndarray:
    """A grey menu of ``rows`` × 9 bevelled 18 px slots; ``filled`` (row, col) hold an item."""
    frame = np.full((360, 640, 3), 198, dtype=np.uint8)
    for r in range(rows):
        for c in range(9):
            x, y = 100 + 18 * c, 80 + 18 * r + (4 if r == rows - 1 else 0)  # hotbar gap
            frame[y, x : x + 17] = 51
            frame[y : y + 17, x] = 51
            frame[y + 17, x + 1 : x + 18] = 250
            frame[y + 1 : y + 18, x + 17] = 250
            frame[y + 1 : y + 17, x + 1 : x + 17] = 139
            if (r, c) in filled:
                frame[y + 3 : y + 15, x + 3 : x + 15] = (180, 40, 40)
    return frame


def test_codes_are_read_from_an_answer():
    assert legibility.codes("A B, C\nAA and AB.") == ["A", "B", "C", "AA", "AB"]
    assert legibility.codes("none") == []


def test_occupied_finds_the_filled_inventory_slots():
    frame = _menu(filled=((0, 2), (3, 0)))
    slots = detect(frame)
    assert len(slots) == 36
    inv = legibility.inventory_rows(slots)
    assert len(inv) == 36
    assert legibility.occupied(frame, inv) == ["L", "A"]  # row 0 col 2 is J+2; hotbar A


def test_the_highlighted_hotbar_slot_is_found_or_left_unclear():
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    hotbar = hud_hotbar(frame, 1.0)
    frame[338, 229 : 640 - 229] = 1  # the hotbar's dark top outline
    assert legibility.highlighted(frame, hotbar) is None  # no selection frame drawn
    frame[338, 268:292] = 240  # the white frame over slot C (x 270-290)
    assert legibility.highlighted(frame, hotbar) == "C"
    frame[338, 308:332] = 240  # a second bright run: unclear
    assert legibility.highlighted(frame, hotbar) is None


def test_scores_have_known_answers():
    assert legibility.score_read("A B C", ["A", "B", "C"]) == {"exact": True, "similarity": 1.0}
    assert legibility.score_read("A C", ["A", "B", "C"])["similarity"] == 0.8
    s = legibility.score_set("A Q", ["A", "B"])
    assert (s["exact"], s["precision"], s["recall"]) == (False, 0.5, 0.5)
    assert legibility.score_set("none", [])["exact"]


def test_probe_items_ask_each_question_where_its_truth_is_known():
    from mcgnn.graphs.annotate import ClipInput

    menu = _menu(filled=((1, 1),))
    clip = ClipInput("m", "Make a crafting table.", 10, lambda s: menu, lambda s: True, None)
    items = legibility.probe_items([clip], 5)
    assert [i["question"] for i in items] == ["read", "items"] * 2
    assert items[0]["truth"][:2] == ["J", "K"]
    assert items[1]["truth"] == ["T"]  # row 1 col 1: J + 9 + 1
    row = legibility.score(items[1], "T")
    assert "image" not in row
    assert row["exact"]
