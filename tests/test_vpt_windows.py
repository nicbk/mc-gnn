"""Offline tests of mcgnn.data.vpt_windows: synthetic ticks and frames, no network.

The comparison against GameWAM's real clips is scripts/check_vpt_windows.py.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest

from mcgnn.actions import GAMEWAM_BINARY_KEYS
from mcgnn.data.vpt_windows import SourceClip, cut_window, prepared_row
from mcgnn.data.vpt_windows.clip_format import window_parquet, window_split
from mcgnn.data.vpt_windows.segments import segment_urls
from mcgnn.data.vpt_windows.ticks import MIN_EVENT_FRAME, TickConverter
from mcgnn.data.vpt_windows.video import cursor_sprite, cut_video, decode_rgb, draw_cursor
from mcgnn.data.vpt_windows.window import keep_mask, plan_window

KEY = {name: 2 + i for i, name in enumerate(GAMEWAM_BINARY_KEYS)}  # action vector index


def tick(keys=(), buttons=(), new_buttons=(), dx=0.0, dy=0.0, gui=False, hotbar=0, x=640.0,
         y=360.0, stats=None, pitch=1.5, yaw=-400.0) -> dict:  # fmt: skip
    """One raw VPT .jsonl record."""
    raw = {
        "mouse": {"x": x, "y": y, "dx": dx, "dy": dy, "buttons": list(buttons),
                  "newButtons": list(new_buttons)},
        "keyboard": {"keys": list(keys)},
        "isGuiOpen": gui,
        "hotbar": hotbar,
        "pitch": pitch,
        "yaw": yaw,
    }  # fmt: skip
    if stats is not None:
        raw["stats"] = stats
    return raw


def converter() -> TickConverter:
    return TickConverter(event_keys=frozenset({"craft_item:ladder", "custom:open_chest"}))


# --- segments ---------------------------------------------------------------


def test_segment_urls_invert_gamewams_file_names():
    urls = segment_urls("data_7.6_scaly-fuchsia-wasp-f153ac423f61-20220105-154159")
    stem = (
        "https://openaipublic.blob.core.windows.net/minecraft-rl/"
        "data/7.6/scaly-fuchsia-wasp-f153ac423f61-20220105-154159"
    )
    assert urls.video == stem + ".mp4"
    assert urls.actions == stem + ".jsonl"
    with pytest.raises(ValueError, match="unrecognised"):
        segment_urls("7.6/scaly-fuchsia-wasp")


# --- ticks ------------------------------------------------------------------


def test_camera_is_mouse_delta_times_360_over_2400_degrees_pitch_first():
    action = converter().step(tick(dx=10.0, dy=-4.0)).action
    assert action.dtype == np.float32
    assert action[0] == np.float32(-4.0 * 0.15)  # pitch from dy
    assert action[1] == np.float32(10.0 * 0.15)  # yaw from dx


def test_keys_buttons_and_null_flag():
    c = converter()
    moving = c.step(tick(keys=["key.keyboard.w", "key.keyboard.left.control", "key.keyboard.3"],
                         buttons=[1]))  # fmt: skip
    assert moving.action[[KEY["forward"], KEY["sprint"], KEY["hotbar.3"], KEY["use"]]].tolist() == [
        1,
        1,
        1,
        1,
    ]
    assert moving.action.sum() == 4
    assert not moving.is_null
    # Keys outside GameWAM's action space, and the middle button, leave a tick null.
    ignored = c.step(tick(keys=["key.keyboard.escape", "key.keyboard.f", "key.keyboard.z"],
                          buttons=[2]))  # fmt: skip
    assert ignored.is_null
    assert not ignored.action.any()
    # With a menu open, ESC closes it: GameWAM records it as "inventory".
    menu = c.step(tick(keys=["key.keyboard.escape"], gui=True))
    assert menu.action[KEY["inventory"]] == 1
    assert not menu.is_null


def test_stuck_attack_is_ignored_until_pressed_again():
    c = converter()
    first = c.step(tick(buttons=[0], new_buttons=[0]))  # recorder bug: stuck from the start
    held = c.step(tick(buttons=[0]))
    pressed = c.step(tick(buttons=[0], new_buttons=[0]))
    after = c.step(tick(buttons=[0]))
    assert [t.action[KEY["attack"]] for t in (first, held, pressed, after)] == [0, 0, 1, 1]
    assert first.is_null
    assert held.is_null


def test_state_is_before_the_action_with_menu_semantics():
    c = converter()
    t0 = c.step(tick(hotbar=3, pitch=12.5, yaw=-700.25))
    t1 = c.step(tick(hotbar=5, keys=["key.keyboard.6"]))
    t2 = c.step(tick(hotbar=5, gui=True, x=640.0, y=180.0))
    np.testing.assert_array_equal(t0.state, np.float32([12.5, -700.25, 0, 0, 0, 0]))
    assert t0.state_valid.tolist() == [True, True, False, False, False, True]  # hotbar unknown yet
    assert t1.state[4] == 3  # the slot held before this tick
    assert t1.state_valid[4]
    # Menu open: cursor in 640×360 pixels is valid; camera and hotbar are not.
    np.testing.assert_array_equal(t2.state[2:6], np.float32([320.0, 90.0, 5, 1]))
    assert t2.state_valid.tolist() == [False, False, True, True, False, True]
    assert t2.cursor_px == (320, 90)
    assert t0.cursor_px is None


def test_hotbar_key_carries_when_recording_has_no_slot():
    c = converter()
    raw = tick(keys=["key.keyboard.7"])
    del raw["hotbar"]
    c.step(raw)
    assert c.step(tick()).state[4] == 6


def test_cursor_outside_recorder_window_is_invalid_not_clamped():
    t = converter().step(tick(gui=True, x=1300.0, y=10.0))
    assert t.cursor_px is None
    assert not t.state_valid[[2, 3]].any()
    assert not t.state[[2, 3]].any()


def test_events_are_counter_increases_of_known_meaningful_keys_late_enough():
    c = converter()
    base = {"minecraft.craft_item:minecraft.ladder": 1, "minecraft.custom:minecraft.jump": 4}
    ticks = [c.step(tick(stats=dict(base))) for _ in range(MIN_EVENT_FRAME + 1)]
    assert all(not t.events for t in ticks)  # first tick counts from 0, but is too early
    more = {
        **base,
        "minecraft.craft_item:minecraft.ladder": 3,
        "minecraft.custom:minecraft.jump": 5,  # counted, but not a meaningful event
        "minecraft.custom:minecraft.open_chest": 1,
        "minecraft.mine_block:minecraft.dirt": 1,  # not a known key here
    }
    assert c.step(tick(stats=more)).events == ("craft_item:ladder", "custom:open_chest")
    assert c.step(tick()).events == ()  # no stats: previous counters kept
    assert c.step(tick(stats=dict(more))).events == ()


# --- window -----------------------------------------------------------------


def test_keep_mask_keeps_two_frames_after_activity_and_forced_frames():
    is_null = np.array([1, 0, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    forced = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    assert keep_mask(is_null, forced).astype(int).tolist() == [0, 1, 1, 1, 0, 1, 0, 1, 1]


def _keep_with_gaps(n: int) -> np.ndarray:
    keep = np.ones(n, dtype=bool)
    keep[::7] = False  # every 7th raw frame dropped as null
    return keep


def test_window_ends_on_the_clip_end_and_holds_the_gamewam_clip():
    keep = _keep_with_gaps(1500)
    anchor = 1200
    plan = plan_window(keep, anchor, 600, step_frames=4)
    kept = np.flatnonzero(keep)
    rank = int(np.searchsorted(kept, anchor))
    assert len(plan.frames) == 600
    np.testing.assert_array_equal(plan.clip_frames, kept[rank - 87 : rank + 9])
    assert plan.frames[plan.anchor] == anchor
    assert plan.anchor - plan.clip_start == 87
    assert plan.frames[-1] == kept[rank + 8]


def test_window_clamped_at_segment_start_keeps_step_alignment():
    keep = _keep_with_gaps(400)
    plan = plan_window(keep, 300, 600, step_frames=4)
    assert plan.clip_start % 4 == 0
    assert len(plan.clip_frames) == 96
    assert plan.frames[0] <= 4  # starts within the first kept frames


def test_window_clamped_at_segment_end_keeps_the_short_clip():
    keep = np.ones(1000, dtype=bool)
    plan = plan_window(keep, 995, 600, step_frames=4)
    assert len(plan.clip_frames) == 92  # the clip is clamped at the last frame: 908 … 999
    assert plan.clip_start == 508  # 600 - 92 frames before it, a multiple of 4
    assert plan.frames[-1] == 999


def test_window_rejects_null_or_early_events():
    keep = _keep_with_gaps(300)
    with pytest.raises(ValueError, match="not a kept frame"):
        plan_window(keep, 210, 600)  # 210 is a multiple of 7: dropped
    with pytest.raises(ValueError, match="too early"):
        plan_window(keep, 50, 600)


# --- video ------------------------------------------------------------------


def _raw_video(path: Path, n: int) -> None:
    """A raw-segment-like MP4: 640×360, 20 fps, keyframe every 30; frame i is gray (i*3)%200+20."""
    import av

    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
        s.options = {"g": "30", "bf": "0"}
        for i in range(n):
            frame = np.full((360, 640, 3), _gray(i), dtype=np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _gray(i: int) -> int:
    return (i * 3) % 200 + 20


def test_draw_cursor_blends_like_vpt_and_clips_at_edges():
    frame = np.full((36, 64, 3), 40, dtype=np.uint8)
    draw_cursor(frame, 10, 5)
    image, alpha = cursor_sprite()
    expected = (np.full((16, 16, 3), 40) * (1 - alpha) + image * alpha).astype(np.uint8)
    np.testing.assert_array_equal(frame[5:21, 10:26], expected)
    assert (frame[:5] == 40).all()
    draw_cursor(frame, 60, 30)  # mostly outside: only the visible part is drawn
    draw_cursor(frame, -20, -20)  # entirely outside: nothing


def test_cut_video_keeps_exactly_the_requested_frames(tmp_path: Path):
    raw = tmp_path / "raw.mp4"
    _raw_video(raw, 100)
    frames = np.array([33, 34, 36, 37, 61, 62, 90], dtype=np.int64)
    cursors = [None, None, (100, 100), None, None, None, None]
    with raw.open("rb") as f:
        video = cut_video(f, frames, cursors)
    decoded = decode_rgb(video)
    assert decoded.shape == (7, 360, 640, 3)
    background = decoded[:, 200:300, 300:400].mean(axis=(1, 2, 3))
    np.testing.assert_allclose(background, [_gray(int(i)) for i in frames], atol=2)
    assert decoded[2, 101:110, 101:103].mean() > 200  # the white cursor on frame 36 only
    assert decoded[3, 101:110, 101:103].mean() < 150


# --- format and end to end ----------------------------------------------------


def test_parquet_has_gamewams_schema():
    import pyarrow.parquet as pq

    n = 8
    rng = np.random.default_rng(0)
    data = window_parquet(rng.normal(size=(n, 22)).astype(np.float32),
                          rng.normal(size=(n, 6)).astype(np.float32),
                          rng.random((n, 6)) > 0.5, episode_index=42, task_index=7)  # fmt: skip
    table = pq.read_table(io.BytesIO(data))
    assert table.column_names == [
        "observation.state", "observation.state_field_valid", "observation.state_dim_is_pad",
        "action", "timestamp", "frame_index", "episode_index", "index", "coarse_task_index",
        "task_index",
    ]  # fmt: skip
    assert str(table.schema.field("action").type) == "fixed_size_list<element: float>[22]"
    assert str(table.schema.field("observation.state_field_valid").type) == (
        "fixed_size_list<element: bool>[6]"
    )
    assert str(table.schema.field("timestamp").type) == "float"
    np.testing.assert_array_equal(
        table.column("timestamp").to_numpy(), (np.arange(n) / 20).astype(np.float32)
    )
    assert set(table.column("episode_index").to_pylist()) == {42}
    meta = json.loads(table.schema.metadata[b"huggingface"])
    assert meta["info"]["features"]["action"]["length"] == 22


def test_window_split_names_seconds():
    assert window_split("7xx", 600) == "7xx-w30"
    with pytest.raises(ValueError, match="whole seconds"):
        window_split("7xx", 610)


def _segment(tmp_path: Path, n: int, anchor: int) -> tuple[Path, Path]:
    """A synthetic raw segment: active play with null stretches, one ladder craft at ``anchor``."""
    rng = np.random.default_rng(1)
    lines = []
    for i in range(n):
        idle = (i // 25) % 3 == 2 and i % 25 > 5  # stretches of null ticks
        stats = {"minecraft.craft_item:minecraft.ladder": int(i >= anchor)}
        if idle:
            raw = tick(stats=stats, gui=i % 50 > 40)
        else:
            raw = tick(keys=["key.keyboard.w"] if i % 2 else [], dx=float(rng.integers(-3, 4)),
                       dy=1.0, gui=i % 50 > 40, stats=stats)  # fmt: skip
        lines.append(json.dumps(raw) + ("," if i % 9 == 0 else ""))  # trailing commas occur
    actions = tmp_path / "segment.jsonl"
    actions.write_text("\n".join(lines) + "\n\n")
    video = tmp_path / "segment.mp4"
    _raw_video(video, n + 1)  # raw videos hold one frame more than the JSONL
    return video, actions


def test_cut_window_end_to_end(tmp_path: Path):
    import pandas as pd

    video, actions = _segment(tmp_path, 260, anchor=200)
    source = SourceClip("7xx", 1234, "data_7.7_tiny-test-player-f153ac423f61-20220101-000000",
                        "craft_item:ladder", event_anchor_time=200, length=96)  # fmt: skip
    window = cut_window(source, 120, video=str(video), actions=str(actions))
    # Ids and files: a split of its own, beside GameWAM's layout.
    assert window.clip.clip_id == "7xx-w6-001234"
    assert window.clip.parquet_path == "vpt_event/7xx-w6/data/chunk-001/episode_001234.parquet"
    assert window.clip.length == len(window.plan.frames) == 120
    assert window.record["source_clip_id"] == "7xx-001234"
    assert window.record["event_anchor_frame_idx_in_clip"] == window.plan.clip_start + 87
    # The window's frames are its raw frames, null stretches skipped.
    table = pd.read_parquet(io.BytesIO(window.parquet))
    actions_out = np.stack(list(table["action"]))
    assert actions_out.shape == (120, 22)
    assert window.plan.frames[window.plan.anchor] == 200
    assert window.record["raw_frames_skipped"] > 0
    decoded = decode_rgb(window.video)
    assert len(decoded) == 120
    gray = decoded[:, 300:340, 500:560].mean(axis=(1, 2, 3))  # away from any cursor
    np.testing.assert_allclose(gray, [_gray(int(f)) for f in window.plan.frames], atol=2)
    # Same row shape as the prepare stage writes for a GameWAM clip.
    row = prepared_row(window.clip, val_fraction=0.1)
    assert set(row) == {"split", "episode_index", "event_key", "raw_file_name", "length",
                        "clip_id", "parquet", "video", "player", "is_validation"}  # fmt: skip
    assert row["player"] == "tiny-test-player"


def test_cut_window_refuses_a_clip_the_segment_does_not_reproduce(tmp_path: Path):
    video, actions = _segment(tmp_path, 260, anchor=200)
    wrong = SourceClip("7xx", 1, "data_7.7_tiny-test-player-f153ac423f61-20220101-000000",
                       "craft_item:ladder", event_anchor_time=200, length=90)  # fmt: skip
    with pytest.raises(ValueError, match="GameWAM has 90 frames"):
        cut_window(wrong, 120, video=str(video), actions=str(actions))
