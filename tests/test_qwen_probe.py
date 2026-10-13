"""Known-answer checks for mcgnn.system2 and scripts/modal_qwen_probe.py (no model, no Volume)."""

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mcgnn import system2
from mcgnn.targets.geometry import FRAME_H, FRAME_W
from mcgnn.targets.tracker import KIND_ENTITY, KIND_GUI, _dilate

_SPEC = importlib.util.spec_from_file_location(
    "modal_qwen_probe", Path(__file__).parents[1] / "scripts" / "modal_qwen_probe.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
qp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qp)


def _rc(row: int, col: int) -> int:
    return row * 32 + col


def _centre(p: int) -> tuple[float, float]:
    r, c = divmod(p, 32)
    return (c + 0.5) * 20, (r + 0.5) * 20


# -- system2: prompts, parsing, coordinates -----------------------------------------------------
def test_relative_coordinates_map_to_frame_pixels():
    assert system2.to_frame_px((0, 0), FRAME_W, FRAME_H) == (0.0, 0.0)
    assert system2.to_frame_px((500, 500), FRAME_W, FRAME_H) == (320.0, 180.0)
    assert system2.to_frame_px((1000, 1000), FRAME_W, FRAME_H) == (640.0, 360.0)
    assert system2.to_frame_px((-20, 1200), FRAME_W, FRAME_H) == (0.0, 360.0)  # clamped


def test_parse_entity_answer():
    text = system2.ANSWER_PREFIX + ' {"label": "sheep", "point_2d": [250, 750]}, "clicks": []}'
    a = system2.parse_answer(text, FRAME_W, FRAME_H)
    assert a.valid
    assert a.entity == (160.0, 270.0)
    assert a.clicks == []
    assert a.entity_label == "sheep"


def test_parse_menu_answer_keeps_order_and_drops_extra_clicks():
    clicks = [{"label": str(i), "point_2d": [100 * i, 100]} for i in range(1, 6)]
    text = json.dumps({"entity": None, "clicks": clicks})
    a = system2.parse_answer(text, FRAME_W, FRAME_H)
    assert a.valid
    assert a.entity is None
    assert a.clicks == [(64.0, 36.0), (128.0, 36.0), (192.0, 36.0)]


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"entity": null, "clicks": [[500, 500]]}\n```',  # fenced, bare point
        '{"entity": {"point_2d": ["500", "500"]}, "clicks": []} extra words',  # numeric strings
        '{"entity": {"point": [500, 500]}, "clicks": []}',  # "point" instead of "point_2d"
    ],
)
def test_parse_accepts_harmless_variants(text):
    a = system2.parse_answer(text, FRAME_W, FRAME_H)
    assert a.valid
    assert (a.entity or a.clicks[0]) == (320.0, 180.0)


@pytest.mark.parametrize(
    "text",
    [
        '{"entity": {"label": "sheep", "point_2d": [250, 7',  # truncated
        '{"entity": null}',  # no clicks key
        '{"entity": {"label": "sheep"}, "clicks": []}',  # no point
        '{"entity": null, "clicks": [[1, 2, 3]]}',  # not a 2-D point
        '{"entity": null, "clicks": "none"}',
        '{"entity": {"point_2d": [true, 5]}, "clicks": []}',
        "I think the sheep is on the left.",
        "[]",
    ],
)
def test_parse_rejects_invalid_answers(text):
    a = system2.parse_answer(text, FRAME_W, FRAME_H)
    assert not a.valid
    assert a.entity is None
    assert a.clicks == []
    assert a.error


def test_out_of_range_coordinates_are_clamped_and_counted():
    a = system2.parse_answer('{"entity": {"point_2d": [1100, -5]}, "clicks": []}', FRAME_W, FRAME_H)
    assert a.valid
    assert a.entity == (640.0, 0.0)
    assert a.clamped == 2


def test_task_text():
    assert system2.task_text("kill_entity:sheep") == "kill a sheep"
    assert system2.task_text("craft_item:crafting_table") == "craft a crafting table"
    assert system2.task_text("mine_block:oak_log") == "mine oak log"
    with pytest.raises(ValueError, match="no task text"):
        system2.task_text("open_door")


def test_messages_hold_the_frame_then_the_task():
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    (msg,) = system2.build_messages(frame, "kill a sheep")
    image, text = msg["content"]
    assert image["type"] == "image"
    assert image["image"].size == (FRAME_W, FRAME_H)
    assert "Your task: kill a sheep." in text["text"]
    assert "0 (left edge) to 1000" in text["text"]


# -- the probe's frame sample -------------------------------------------------------------------
def _shard() -> tuple[dict, dict]:
    """Three clips of 12 steps: held-out sheep, training sheep, held-out crafting table."""
    labels = {
        "clip_ids": np.array(["a", "b", "c"]),
        "events": np.array([qp.SHEEP, qp.SHEEP, qp.CRAFT]),
        "is_val": np.array([True, False, True]),
        "starts": np.array([0, 12, 24]),
        "n_steps": np.array([12, 12, 12]),
    }
    n = 36
    kind = np.zeros((n, 3), dtype=np.int8)
    screen = np.zeros((n, 3, 2), dtype=np.float32)
    hind_visible = np.zeros(n, dtype=bool)
    hind_visible[[0, 5, 6, 12, 22]] = True  # clip a: ticks 0 and 5 (6 is not a tick)
    kind[24 + 5, :2] = KIND_GUI  # clip c: tick 5 has two clicks
    screen[24 + 5, 0] = (0.0, 0.0)  # frame centre
    screen[24 + 5, 1] = (-1.0, 1.0)  # bottom-left corner
    kind[24 + 3, 0] = KIND_GUI  # not a tick
    kind[24 + 10, 0] = KIND_ENTITY  # a tick, but not a menu
    masks = np.zeros((n, 576), dtype=bool)
    masks[0, [_rc(9, 16), _rc(9, 17)]] = True
    targets = {
        "kind": kind,
        "screen": screen,
        "hind_visible": hind_visible,
        "hind_mask": np.packbits(masks, axis=-1),
    }
    return labels, targets


def test_tick_candidates_keep_held_out_usable_ticks():
    labels, targets = _shard()
    cands = qp.tick_candidates(labels, targets, period=5)
    assert cands[qp.SHEEP] == [("a", 0, [0, 5])]
    assert cands[qp.CRAFT] == [("c", 24, [5])]


def test_frame_targets_recover_click_pixels_and_masks():
    _, targets = _shard()
    hind, clicks = qp.frame_targets(targets, 24 + 5, qp.CRAFT)
    assert not hind.any()
    assert clicks[0].tolist() == [320.0, 180.0]
    assert clicks[1].tolist() == [0.0, 360.0]
    assert np.isnan(clicks[2]).all()
    hind, clicks = qp.frame_targets(targets, 0, qp.SHEEP)
    assert set(np.flatnonzero(hind)) == {_rc(9, 16), _rc(9, 17)}
    assert np.isnan(clicks).all()


def test_spread_sample_covers_every_clip_before_repeating_one():
    cands = [(f"clip{i}", list(range(0, 50, 5))) for i in range(7)]
    picked = qp.spread_sample(cands, 10, np.random.default_rng(0))
    clips = [c for c, _ in picked]
    assert len(picked) == 10
    assert set(clips) == {f"clip{i}" for i in range(7)}
    assert max(clips.count(c) for c in set(clips)) == 2
    assert len(set(picked)) == 10  # no step twice
    again = qp.spread_sample(cands, 10, np.random.default_rng(0))
    assert again == picked  # seeded
    everything = qp.spread_sample(cands[:2], 1000, np.random.default_rng(0))
    assert len(everything) == 20  # takes all when short


def test_decode_frames_returns_the_requested_frames(tmp_path):
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = FRAME_W, FRAME_H, "yuv420p"
        for i in range(30):
            img = np.full((FRAME_H, FRAME_W, 3), i * 8, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    frames = qp.decode_frames(buf.getvalue(), [0, 12, 20])
    assert [f.shape for f in frames] == [(FRAME_H, FRAME_W, 3)] * 3
    assert [round(float(f.mean()) / 8) for f in frames] == [0, 12, 20]
    with pytest.raises(ValueError, match="ends before"):
        qp.decode_frames(buf.getvalue(), [40])


# -- metrics -----------------------------------------------------------------------------------
def test_dilation_matches_the_tracker():
    rng = np.random.default_rng(1)
    for _ in range(30):
        m = rng.random(576) < rng.uniform(0.005, 0.2)
        assert np.array_equal(qp.dilate_patches(m), _dilate(torch.from_numpy(m)).numpy())


def _sheep(point, valid=True):
    mask = np.zeros(576, dtype=bool)
    mask[[_rc(9, 16), _rc(9, 17)]] = True
    return {"task": qp.SHEEP, "valid": valid, "entity": point, "clicks": [], "hind_mask": mask}


def test_sheep_scores():
    inside = qp.score_frame(_sheep(_centre(_rc(9, 16))))
    assert inside["in_mask"]
    assert inside["in_mask_strict"]
    assert inside["dist_to_centroid_px"] == pytest.approx(10.0)
    near = qp.score_frame(_sheep(_centre(_rc(10, 18))))  # diagonal neighbour
    assert near["in_mask"]
    assert not near["in_mask_strict"]
    far = qp.score_frame(_sheep(_centre(_rc(11, 16))))  # two rows below
    assert not far["in_mask"]
    for missing in (_sheep(None), _sheep(_centre(_rc(9, 16)), valid=False)):
        s = qp.score_frame(missing)
        assert not s["in_mask"]
        assert s["dist_to_centroid_px"] is None


def _menu(clicks, valid=True):
    true = np.full((3, 2), np.nan, dtype=np.float32)
    true[0], true[1] = (300.0, 200.0), (100.0, 100.0)
    return {"task": qp.CRAFT, "valid": valid, "entity": None, "clicks": clicks, "true_clicks": true}


def test_menu_scores():
    hit = qp.score_frame(_menu([(312.0, 216.0)]))  # 20 px away
    assert hit["first_click_20px"]
    assert hit["first_click_one_patch"]
    assert hit["first_click_error_px"] == pytest.approx(20.0)
    near = qp.score_frame(_menu([(300.0, 221.0)]))  # 21 px, next patch row
    assert not near["first_click_20px"]
    assert near["first_click_one_patch"]
    swapped = qp.score_frame(_menu([(100.0, 100.0), (300.0, 200.0)]))
    assert not swapped["first_click_20px"]
    assert swapped["first_click_any_20px"]
    for missing in (_menu([]), _menu([(300.0, 200.0)], valid=False)):
        s = qp.score_frame(missing)
        assert not s["first_click_20px"]
        assert s["first_click_error_px"] is None


def _scored(rec, n_out=20):
    rec = {**rec, "n_output_tokens": n_out, "n_input_tokens": 460, "truncated": False}
    return {**rec, **qp.score_frame(rec)}


def test_summary_passes_exactly_at_the_thresholds():
    sheep = [_scored(_sheep(_centre(_rc(9, 16))))] * 7 + [_scored(_sheep(None))] * 3  # 0.70
    menu = [_scored(_menu([(300.0, 200.0)]))] * 6 + [_scored(_menu([]))] * 4  # 0.60
    s = qp.summarise(sheep + menu)
    assert s["observed"] == {"sheep_in_mask": 0.7, "menu_first_click_20px": 0.6, "json_valid": 1.0}
    assert s["pass"]["all"]
    s = qp.summarise([*sheep[1:], _scored(_sheep(None)), *menu])
    assert not s["pass"]["sheep_in_mask"]
    assert not s["pass"]["all"]
    invalid = [_scored(_sheep(_centre(_rc(9, 16)), valid=False))]
    s = qp.summarise(sheep * 2 + menu * 2 + invalid)  # 40 of 41 valid: below 0.98
    assert not s["pass"]["json_valid"]


def test_examples_mix_hits_and_misses_and_render():
    recs = [_scored(_sheep(_centre(_rc(9, 16))))] * 3 + [_scored(_sheep(None))] * 20
    recs += [_scored(_menu([(300.0, 200.0)]))] * 12
    recs = [{**r, "clip_id": "x", "step": 5, "text": "{}"} for r in recs]
    chosen = qp.choose_examples(recs, 10, seed=0)
    sheep = [i for i in chosen if recs[i]["task"] == qp.SHEEP]
    assert len(sheep) == 10
    assert sum(recs[i]["in_mask"] for i in sheep) == 3  # every hit, then misses
    assert len(chosen) == 20  # menus: no misses, so ten hits
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    for i in (sheep[0], chosen[-1]):
        png = qp.render_example(frame, recs[i], "qwen3.5-4b")
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
