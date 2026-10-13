"""Iterative Narrowing in the System 2 pointer (mcgnn.system2), without a model."""

import numpy as np
import pytest

from mcgnn import system2
from mcgnn.system2 import Answer, Generation, Pointer, crop_upscaled, narrow_window


def test_narrow_window_halves_centres_and_stays_inside():
    assert narrow_window((0, 0, 640, 360), (320, 180), 640, 360) == (160, 90, 480, 270)
    # Near the top-left corner the window is shifted inside, not cut.
    assert narrow_window((0, 0, 640, 360), (10, 5), 640, 360) == (0, 0, 320, 180)
    # A second round halves again, around the new point, within the frame.
    x1, y1, x2, y2 = narrow_window((0, 0, 320, 180), (630, 350), 640, 360)
    assert (x2 - x1, y2 - y1) == (160, 90)
    assert (x2, y2) == (640, 360)


def test_crop_upscaled_keeps_the_frame_size_and_pixels():
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[90:270, 160:480] = 255  # the window below is all white
    out = crop_upscaled(frame, (160, 90, 480, 270))
    assert out.shape == (360, 640, 3)
    assert out.min() == 255


class _FakePointer(Pointer):
    """A pointer whose model always answers the centre of the image it is shown."""

    def __init__(self):
        self.calls = 0

    def refine_text(self, query: str, prompt: str = system2.REFINE_PROMPT) -> str:
        return query

    def _complete(self, texts, frames):
        self.calls += 1
        return [("[500, 500]}", 0, 0, False) for _ in texts]


def test_refine_maps_window_coordinates_back_to_the_frame():
    frame = np.zeros((360, 640, 3), np.uint8)
    pointer = _FakePointer()
    # Start at (100, 60); round 1 window is (0, 0, 320, 180) → centre (160, 90);
    # round 2 window is centred there, (80, 45, 240, 135) → centre (160, 90).
    out = pointer.refine([frame], ["sheep"], [(100.0, 60.0)], rounds=2)
    assert out[0] == pytest.approx((160.0, 90.0))
    assert pointer.calls == 2


def test_narrow_refines_entity_and_first_click_only():
    frame = np.zeros((360, 640, 3), np.uint8)
    pointer = _FakePointer()
    gens = [
        Generation(
            text="",
            answer=Answer(
                valid=True,
                entity=(100.0, 60.0),
                clicks=[(600.0, 340.0), (10.0, 10.0)],
                entity_label="sheep",
                click_labels=["planks", "output"],
            ),
            n_input_tokens=0,
            n_output_tokens=0,
            truncated=False,
        )
    ]
    pointer.narrow([frame], ["kill_entity:sheep"], gens, rounds=1)
    a = gens[0].answer
    assert a.entity == pytest.approx((160.0, 90.0))  # window (0, 0, 320, 180) → its centre
    assert a.clicks[0] == pytest.approx((480.0, 270.0))  # window (320, 180, 640, 360)
    assert a.clicks[1] == (10.0, 10.0)  # later clicks are not refined
    assert system2.NARROW_ROUNDS == 2


class _ScriptedPointer(_FakePointer):
    """Answers the centre, except "?" queries, whose first answer is not JSON."""

    def _complete(self, texts, frames):
        self.calls += 1
        return [("oops" if t == "?" else "[500, 500]}", 0, 0, False) for t in texts]


def test_ground_returns_every_round_and_none_for_an_invalid_first_answer():
    frame = np.zeros((360, 640, 3), np.uint8)
    pointer = _ScriptedPointer()
    out = pointer.ground([frame, frame], ["a sheep", "?"], rounds=2)
    # Round 0 on the whole frame → its centre; narrowing keeps the centre.
    assert out[0] == [pytest.approx((320.0, 180.0))] * 3
    assert out[1] == [None, None, None]
    assert pointer.calls == 3  # one first call, two narrowing rounds (valid frame only)
    assert "zoomed-in" not in system2.GROUND_PROMPT
    assert system2.REFINE_PROMPT.split("\n", 1)[1] in system2.GROUND_PROMPT


class _RecordingPointer:
    """Stands in for a loaded Pointer: records calls, answers fixed points."""

    def __init__(self):
        self.calls = []

    def ground(self, frames, queries, rounds):
        self.calls.append(("ground", list(queries), rounds))
        return [[(1.0, 2.0)] + [(3.0, 4.0)] * rounds for _ in frames]

    def point(self, frames, event_keys):
        self.calls.append(("point", list(event_keys)))
        return [((5.0, 6.0), [(7.0, 8.0)]) for _ in frames]


def test_grounded_pointer_grounds_sheep_and_plans_the_rest_in_input_order():
    inner = _RecordingPointer()
    frame = np.zeros((360, 640, 3), np.uint8)
    keys = ["craft_item:crafting_table", "kill_entity:sheep", "kill_entity:sheep"]
    out = system2.GroundedPointer(inner, rounds=2).point([frame] * 3, keys)
    assert out[0] == ((5.0, 6.0), [(7.0, 8.0)])  # planned, unchanged
    assert out[1] == ((3.0, 4.0), [])  # the last narrowing round, no clicks
    assert out[2] == ((3.0, 4.0), [])
    assert inner.calls == [
        ("ground", ["a sheep", "a sheep"], 2),
        ("point", ["craft_item:crafting_table"]),
    ]


def test_grounded_pointer_without_narrowing_uses_the_first_point():
    out = system2.GroundedPointer(_RecordingPointer(), rounds=0).point(
        [np.zeros((360, 640, 3), np.uint8)], ["kill_entity:sheep"]
    )
    assert out == [((1.0, 2.0), [])]


def test_ground_prompt_allows_not_visible_and_null_gives_no_point():
    assert '{"point_2d": null}' in system2.GROUND_PROMPT.format(query="a sheep")
    assert "If there is no a sheep in the image" in system2.GROUND_PROMPT.format(query="a sheep")

    class _NullPointer(_FakePointer):
        def _complete(self, texts, frames):
            self.calls += 1
            return [(" null}", 0, 0, False) for _ in texts]

    pointer = _NullPointer()
    out = pointer.ground([np.zeros((360, 640, 3), np.uint8)], ["a sheep"], rounds=2)
    assert out == [[None, None, None]]
    assert pointer.calls == 1  # nothing to narrow


def test_a_null_answer_keeps_the_tracked_bearing():
    """refresh(entity=None) must not re-seed slot 0 (what the E3 bug did with a forced point)."""
    import torch

    from mcgnn.configs.targets import TrackerConfig
    from mcgnn.targets.tracker import KIND_ENTITY, TargetSet

    feats = torch.nn.functional.normalize(
        torch.randn(576, 8, generator=torch.Generator().manual_seed(0)), dim=1
    )
    targets = TargetSet(1, TrackerConfig())
    targets.seed_entity(feats, [5 * 32 + 3])
    before = (targets.slots[0].kind, targets.slots[0].mask.clone(), targets.slots[0].bearing)
    targets.refresh(feats, None, [])
    assert targets.slots[0].kind == before[0] == KIND_ENTITY
    assert torch.equal(targets.slots[0].mask, before[1])
    assert targets.slots[0].bearing == before[2]


def test_parse_watch_known_answers():
    ok = system2.parse_watch(
        '{"in_last_image": true, "point_2d": [500, 500], "left_view_toward": "left", '
        '"memory": "sheep ahead"}',
        640,
        360,
    )
    assert ok.point == (320.0, 180.0)
    assert ok.exit_side is None  # seen in the last image: no exit side
    assert ok.memory == "sheep ahead"
    gone = system2.parse_watch(
        '{"in_last_image": false, "point_2d": null, "left_view_toward": "right", "memory": ""}',
        640,
        360,
    )
    assert (gone.point, gone.exit_side, gone.memory) == (None, "right", system2.NO_MEMORY)
    odd = system2.parse_watch('{"in_last_image": false, "left_view_toward": "behind"}', 640, 360)
    assert odd.exit_side is None
    assert odd.valid
    bad = system2.parse_watch("no json", 640, 360)
    assert not bad.valid
    assert bad.point is None


def test_parse_watch_reads_a_box_as_its_centre_and_size():
    boxed = system2.parse_watch(
        '{"in_last_image": true, "bbox_2d": [500, 600, 400, 200], "left_view_toward": null, '
        '"memory": "sheep ahead"}',
        640,
        360,
    )
    assert boxed.box == (256.0, 72.0, 320.0, 216.0)  # corners put in order, in pixels
    assert boxed.point == (288.0, 144.0)
    broken = system2.parse_watch('{"in_last_image": true, "bbox_2d": [1, 2, 3]}', 640, 360)
    assert (broken.point, broken.box, broken.valid) == (None, None, True)
    unseen = system2.parse_watch(
        '{"in_last_image": false, "bbox_2d": [400, 400, 600, 600], "left_view_toward": "up"}',
        640,
        360,
    )
    assert (unseen.point, unseen.box, unseen.exit_side) == (None, None, "up")


def test_watcher_sends_every_frame_and_the_memory():
    class _Proc:
        def apply_chat_template(self, messages, **kwargs):
            content = messages[0]["content"]
            n_images = sum(c["type"] == "image" for c in content)
            return f"<{n_images} images>{content[-1]['text']}" + system2.THINK_OFF

    class _Inner:
        processor = _Proc()

        def __init__(self):
            self.seen = []

        def _complete(self, texts, frames):
            self.seen.append((texts, frames))
            return [
                (
                    ' false, "point_2d": null, "left_view_toward": "left", "memory": "went left"}',
                    0,
                    0,
                    False,
                )
            ] * len(texts)

    inner = _Inner()
    frame = np.zeros((360, 640, 3), np.uint8)
    out = system2.Watcher(inner).watch([[frame] * 3], ["kill_entity:sheep"], ["sheep ahead"])
    texts, frames = inner.seen[0]
    assert texts[0].startswith("<3 images>")
    assert 'previous look: "sheep ahead"' in texts[0]
    assert "a sheep" in texts[0]
    assert len(frames[0]) == 3
    assert (out[0].point, out[0].exit_side, out[0].memory) == (None, "left", "went left")


def test_watch_prompt_shows_one_valid_json_example_and_batches_are_bounded():
    import json

    start = system2.WATCH_PROMPT.index("for example:\n") + len("for example:\n")
    example = system2.WATCH_PROMPT[start:].split("\n\n")[0].replace("{{", "{").replace("}}", "}")
    obj = json.loads(example.replace("\\\n", ""))  # the example itself must parse
    assert set(obj) == {"in_last_image", "bbox_2d", "left_view_toward", "memory"}

    class _Proc:
        def apply_chat_template(self, messages, **kwargs):
            return "x" + system2.THINK_OFF

    class _Inner:
        processor = _Proc()

        def __init__(self):
            self.sizes: list[int] = []

        def _complete(self, texts, frames):
            self.sizes.append(len(texts))
            return [
                (
                    ' true, "point_2d": [500, 500], "left_view_toward": null, "memory": "m"}',
                    0,
                    0,
                    False,
                )
            ] * len(texts)

    inner = _Inner()
    frame = np.zeros((360, 640, 3), np.uint8)
    out = system2.Watcher(inner).watch([[frame] * 3] * 7, ["kill_entity:sheep"] * 7, ["n"] * 7)
    assert inner.sizes == [3, 3, 1]
    assert len(out) == 7
