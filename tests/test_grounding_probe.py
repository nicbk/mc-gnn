"""Known-answer checks for scripts/modal_grounding_probe.py (truths and scores; no model)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "modal_grounding_probe", Path(__file__).parents[1] / "scripts" / "modal_grounding_probe.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
gp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gp)


def _state(n: int, cursor: tuple[float, float], gui: bool = True) -> np.ndarray:
    state = np.zeros((n, 6), np.float32)
    state[:, 2:4] = cursor
    state[:, 5] = float(gui)
    return state


def test_slot_grey_share_tells_an_empty_slot_from_an_item():
    frame = np.full((360, 640, 3), 139, np.uint8)  # empty-slot grey everywhere
    assert gp.slot_grey_share(frame, 390, 133) == 1.0
    frame[130:137, 387:394] = (120, 85, 50)  # a wooden item over the box
    assert gp.slot_grey_share(frame, 390, 133) == 0.0


def test_result_slot_frames_keep_only_the_unbroken_run_with_the_cursor_away():
    click = (82, 390.0, 133.0)
    state = _state(96, (300.0, 200.0))
    state[78:82, 2:4] = (392.0, 134.0)  # cursor on the slot (tooltip) just before the click
    grey = dict.fromkeys(range(0, 82), 1.0)
    for f in range(70, 82):
        grey[f] = 0.0  # the item shows from frame 70
    for f in range(41, 50):
        grey[f] = 0.0  # an earlier, different layout: not part of the run
    assert gp.result_slot_frames(state, click, grey) == list(range(70, 78))
    state[74, 5] = 0.0  # the menu closed at 74: the run stops there
    assert gp.result_slot_frames(state, click, grey) == list(range(75, 78))


def test_result_slot_frames_look_back_at_most_two_seconds():
    click = (82, 390.0, 133.0)
    grey = dict.fromkeys(range(82), 0.0)
    kept = gp.result_slot_frames(_state(96, (100.0, 100.0)), click, grey)
    assert kept[0] == 82 - 1 - gp.LOOKBACK_FRAMES + 1
    assert kept[-1] == 81
    assert len(kept) == gp.LOOKBACK_FRAMES


def test_last_menu_click_ignores_clicks_after_the_event_and_without_a_menu():
    actions = np.zeros((96, 22), np.float32)
    state = _state(96, (390.0, 133.0))
    from mcgnn.targets.hindsight import ATTACK

    for f in (30, 82, 90):
        actions[f, ATTACK] = 1.0
    assert gp.last_menu_click(actions, state)[0] == 82
    state[82, 5] = 0.0
    assert gp.last_menu_click(actions, state)[0] == 30


def test_sheep_steps_need_enough_mask_pixels():
    masks = np.zeros((3, 360, 640), bool)
    masks[1, 100:105, 100:110] = True  # 50 px
    masks[2, 100:102, 100:110] = True  # 20 px
    packed = np.packbits(masks, axis=-1)
    assert gp.sheep_steps(packed, np.array([0, 3]), 0) == [1]


def test_score_point_known_answers():
    mask = np.zeros((360, 640), bool)
    mask[100:120, 200:240] = True
    inside = gp.score_point(gp.SHEEP, (210.0, 110.0), mask, None)
    assert inside == {"sheep_in_mask": True, "sheep_10px": True, "dist_px": 0.0}
    near = gp.score_point(gp.SHEEP, (248.0, 110.5), mask, None)  # 8.5 px right of pixel centres
    assert not near["sheep_in_mask"]
    assert near["sheep_10px"]
    assert near["dist_px"] == pytest.approx(8.5)
    far = gp.score_point(gp.SHEEP, (300.0, 110.0), mask, None)
    assert not far["sheep_10px"]
    assert gp.score_point(gp.SHEEP, None, mask, None)["dist_px"] is None
    slot = gp.score_point(gp.SLOT, (396.0, 141.0), None, (390.0, 133.0))  # 10 px away
    assert slot == {"slot_8px": False, "slot_20px": True, "dist_px": pytest.approx(10.0)}


def test_summarise_passes_on_the_last_round_only():
    hit_s = {"sheep_in_mask": True, "sheep_10px": True, "dist_px": 0.0}
    miss_s = {"sheep_in_mask": False, "sheep_10px": False, "dist_px": 50.0}
    hit_c = {"slot_8px": True, "slot_20px": True, "dist_px": 2.0}
    miss_c = {"slot_8px": False, "slot_20px": False, "dist_px": None}
    records = [{"task": gp.SHEEP, "rounds": [miss_s, hit_s]}] * 9 + [
        {"task": gp.SHEEP, "rounds": [miss_s, miss_s]}
    ]
    records += [{"task": gp.SLOT, "rounds": [hit_c, miss_c]}] * 10
    out = gp.summarise(records, rounds=1)
    assert out["tasks"][gp.SHEEP][0]["sheep_10px"]["rate"] == 0.0
    assert out["observed"] == {"sheep_10px": 0.9, "slot_8px": 0.0}
    assert out["pass"] == {"sheep_10px": True, "slot_8px": False, "all": False}
    assert out["tasks"][gp.SLOT][1]["no_point"]["rate"] == 1.0
