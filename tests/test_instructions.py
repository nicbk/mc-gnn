"""Known-answer checks for the E4-min instruction labels (mcgnn.instructions)."""

import numpy as np
import pytest

from mcgnn import instructions as ins


@pytest.mark.parametrize(
    ("pitch", "yaw", "expected"),
    [
        (0.0, 0.0, ins.AHEAD),
        (5.0, -14.9, ins.AHEAD),
        (0.0, -15.0, ins.LEFT),
        (0.0, -59.0, ins.LEFT),
        (0.0, -60.0, ins.LEFT),
        (0.0, 20.0, ins.RIGHT),
        (10.0, 75.0, ins.RIGHT),
        (-30.0, 10.0, ins.UP),  # negative pitch looks up
        (30.0, -20.0, ins.DOWN),
        (20.0, -40.0, ins.LEFT),  # yaw is the larger part
    ],
)
def test_instruction_of_move_bins(pitch, yaw, expected):
    assert ins.instruction_of_move(pitch, yaw) == expected


def test_signs_match_the_bearing_convention():
    """A target right of centre has a positive yaw bearing, so it calls for "turn right"."""
    from mcgnn.targets.geometry import bearing_of_point

    pitch, yaw = bearing_of_point(600.0, 180.0)
    assert ins.instruction_of_bearing(pitch, yaw) == ins.RIGHT
    pitch, yaw = bearing_of_point(320.0, 10.0)
    assert ins.instruction_of_bearing(pitch, yaw) == ins.UP


def test_clip_instructions_use_the_next_period_and_hold_it():
    camera = np.zeros((12, 4, 2), np.float32)
    camera[0:5, :, 1] = -4.0  # steps 0-4: 5 x 4 ticks x -4 deg = -80 deg yaw
    camera[5:10, 0, 1] = 5.0  # steps 5-9: +25 deg
    camera[10:12, :, 0] = -3.0  # steps 10-11: -24 deg pitch (tick near the end: steps left)
    out = ins.clip_instructions(camera, period=5)
    assert out.tolist() == [ins.LEFT] * 5 + [ins.RIGHT] * 5 + [ins.UP] * 2


def test_dropped_removes_whole_ticks_by_clip_position():
    instr = np.full((2, 6), ins.LEFT)
    starts = np.array([3, 0])
    drop = np.zeros((2, 5), bool)
    drop[0, 1] = True  # window 0 covers clip steps 3-8; tick 1 = steps 5-9
    drop[1, 0] = True  # window 1 covers steps 0-5; tick 0 = steps 0-4
    out = ins.dropped(instr, starts, 5, drop)
    assert out[0].tolist() == [ins.LEFT, ins.LEFT, ins.NONE, ins.NONE, ins.NONE, ins.NONE]
    assert out[1].tolist() == [ins.NONE] * 5 + [ins.LEFT]


def test_embeddings_match_the_phrases():
    table, meta = ins.load_embeddings()
    assert table.shape == (ins.N_INSTRUCTIONS, 1024)
    assert np.allclose(table[0], 0)
    assert np.allclose(np.linalg.norm(table[1:], axis=1), 1, atol=1e-2)
    assert meta["model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert len({tuple(np.round(r, 3)) for r in table[1:]}) == ins.N_INSTRUCTIONS - 1  # distinct


def test_instruction_from_targets_uses_slot_0_bearing():
    from mcgnn.targets.tracker import KIND_ENTITY, KIND_GUI, empty_targets

    obs = empty_targets(3)
    assert ins.instruction_from_targets(obs) == ins.NONE
    obs["kind"][0], obs["has_bearing"][0], obs["bearing"][0] = KIND_ENTITY, True, (0.0, -70.0)
    assert ins.instruction_from_targets(obs) == ins.LEFT  # dead-reckoned, off to the left
    obs["has_bearing"][0] = False
    assert ins.instruction_from_targets(obs) == ins.NONE
    obs["kind"][0] = KIND_GUI
    assert ins.instruction_from_targets(obs) == ins.NONE


def test_instruction_from_view():
    assert ins.instruction_from_view((320.0, 180.0), None) == ins.AHEAD
    assert ins.instruction_from_view((630.0, 180.0), "left") == ins.RIGHT  # seen wins
    assert ins.instruction_from_view(None, "left") == ins.LEFT
    assert ins.instruction_from_view(None, "down") == ins.DOWN
    assert ins.instruction_from_view(None, None) == ins.NONE
    assert ins.instruction_from_view(None, "behind") == ins.NONE  # not a known side


def test_button_masks_match_vpt_groups():
    attack, forward = ins.button_masks()
    assert attack.shape == forward.shape == (8641,)
    assert (int(attack.sum()), int(forward.sum())) == (4320, 2880)


def test_clip_action_instructions_known_answers():
    attack, forward = ins.button_masks()
    a_cls = int(np.flatnonzero(attack & ~forward)[0])
    f_cls = int(np.flatnonzero(forward & ~attack)[0])
    idle = int(np.flatnonzero(~attack & ~forward)[0])
    buttons = np.full((12, 4), idle)
    buttons[0:5, 0:2] = a_cls  # 10 of 20 ticks attack -> Attack.
    buttons[5:10, :3] = f_cls  # 15 of 20 ticks forward -> Walk forward.
    buttons[10:12, 0] = a_cls  # 2 of 8 ticks attack = 0.25 -> Attack.
    out = ins.clip_action_instructions(buttons, 5, attack, forward)
    assert out.tolist() == [ins.ATTACK] * 5 + [ins.FORWARD] * 5 + [ins.ATTACK] * 2


def test_action_instruction_close_or_far():
    assert ins.action_instruction(None, True) == ins.NONE
    assert ins.action_instruction((330.0, 190.0), True) == ins.ATTACK
    assert ins.action_instruction((330.0, 190.0), False) == ins.FORWARD  # centred but far
    assert ins.action_instruction((600.0, 190.0), True) == ins.FORWARD  # close but to the side


def test_close_enough_uses_the_calibrated_sizes():
    """A sheep at the hit is about 150 px tall (SAM, median); 2 s before, about 75 px."""
    assert ins.close_enough((300.0, 100.0, 380.0, 250.0), None)  # 150 px tall
    assert not ins.close_enough((300.0, 150.0, 340.0, 225.0), None)  # 75 px: walk on
    assert ins.close_enough((300.0, 150.0, 340.0, 225.0), 40) is False  # the box decides
    assert ins.close_enough(None, ins.CLOSE_PATCHES)
    assert not ins.close_enough(None, ins.CLOSE_PATCHES - 1)
    assert not ins.close_enough(None, None)


def test_dropped_handles_two_slots_independently():
    instr = np.stack([np.full((1, 5), ins.LEFT), np.full((1, 5), ins.ATTACK)], axis=-1)
    drop = np.zeros((1, 3, 2), bool)
    drop[0, 0, 1] = True  # tick 0, action slot only
    out = ins.dropped(instr, np.array([0]), 5, drop)
    assert out[0, :, 0].tolist() == [ins.LEFT] * 5
    assert out[0, :, 1].tolist() == [ins.NONE] * 5
