"""The window stage (mcgnn.stages.windows, window_select): selection, split, filling, storage.

No network: GameWAM's index is synthetic, and segment reads are either a
fake cutter or ``cut_window`` on a synthetic local segment (as in
test_vpt_windows.py).
"""

import dataclasses
import json
import urllib.error
from pathlib import Path

import pytest

from mcgnn.configs.prepare import PrepareConfig
from mcgnn.configs.windows import WindowConfig, WindowGroup
from mcgnn.data import gamewam
from mcgnn.data.vpt_windows import SourceClip, VptWindow, cut_window, prepared_row
from mcgnn.data.vpt_windows.clip_format import window_clip
from mcgnn.data.vpt_windows.window import WindowPlan
from mcgnn.stages import window_select, windows
from mcgnn.stages.window_select import CUT, MISMATCH, MISSING, Outcome

EVENTS = ("kill_entity:sheep", "craft_item:crafting_table", "mine_block:obsidian")


def _source(split: str, episode: int, event: str, player: str, segment: int = 0,
            anchor: int = 2000) -> SourceClip:  # fmt: skip
    raw = f"data_7.6_{player}-f153ac423f61-20220101-{segment:06d}"
    return SourceClip(split, episode, raw, event, event_anchor_time=anchor, length=96)


def _index(n_players: int = 60, clips_per_player: int = 6) -> list[SourceClip]:
    """Synthetic GameWAM index: every player has clips of every event, in two segments."""
    sources = []
    episode = 0
    for p in range(n_players):
        for c in range(clips_per_player):
            split = gamewam.SPLITS[p % len(gamewam.SPLITS)]
            event = EVENTS[c % len(EVENTS)]
            sources.append(_source(split, episode, event, f"player-{p}", segment=c % 2))
            episode += 1
    return sources


def _cfg(**kwargs) -> WindowConfig:
    groups = (
        WindowGroup("sheep", ("kill_entity:sheep",), 20),
        WindowGroup("table and obsidian", ("craft_item:crafting_table", "mine_block:obsidian"), 30),
    )
    return WindowConfig(base=PrepareConfig(val_fraction=0.3), groups=groups, **kwargs)


# --- split and ids ------------------------------------------------------------


def test_a_window_is_on_its_source_players_side():
    for p in range(500):
        source = _source("7xx", p, "kill_entity:sheep", f"some-player-{p}")
        for val_fraction in (0.1, 0.5):
            row = prepared_row(window_clip(source, 600), val_fraction)
            expected = gamewam.is_validation(source.as_clip(), val_fraction)
            assert row["is_validation"] == expected
            assert row["player"] == f"some-player-{p}"


def test_window_ids_and_files_never_collide_with_gamewams():
    sources = [_source(split, e, "kill_entity:sheep", "p") for split in gamewam.SPLITS
               for e in (0, 1, 999, 1000, 123456)]  # fmt: skip
    clips = [s.as_clip() for s in sources]
    wins = [window_clip(s, 600) for s in sources]
    gamewam_names = (
        {c.clip_id for c in clips} | {c.parquet_path for c in clips} | {c.video_path for c in clips}
    )
    for w in wins:
        assert w.split not in gamewam.SPLITS
        assert not {w.clip_id, w.parquet_path, w.video_path} & gamewam_names
    assert len({w.clip_id for w in wins}) == len(wins)  # one id per source clip


# --- selection ----------------------------------------------------------------


def test_strata_split_by_player_in_proportion_and_seeded():
    sources = _index()
    cfg = _cfg()
    plan = window_select.strata(sources, cfg)
    assert [(s.group, s.validation) for s in plan] == [
        ("sheep", False), ("sheep", True),
        ("table and obsidian", False), ("table and obsidian", True),
    ]  # fmt: skip
    for stratum in plan:
        assert all(
            gamewam.is_validation(c.as_clip(), 0.3) == stratum.validation
            for c in stratum.candidates
        )
    for group, (train, val) in zip(cfg.groups, (plan[0:2], plan[2:4]), strict=True):
        assert train.quota + val.quota == group.count
        share = len(val.candidates) / (len(val.candidates) + len(train.candidates))
        assert val.quota == round(group.count * share) > 0
    # Same config, same order; another seed, another order.
    assert window_select.strata(sources, cfg) == plan
    assert window_select.strata(sources, _cfg(seed=1))[0].candidates != plan[0].candidates
    # A group's order does not depend on the groups before it.
    alone = dataclasses.replace(cfg, groups=cfg.groups[1:])
    assert window_select.strata(sources, alone)[0] == plan[2]


def test_strata_leave_out_events_too_early_for_a_full_window():
    early = _source("7xx", 1, "kill_entity:sheep", "a", anchor=590)
    late = _source("7xx", 2, "kill_entity:sheep", "a", anchor=591)
    assert window_select.min_anchor_frame(600) == 591
    plan = window_select.strata([early, late], _cfg())
    assert [c for s in plan for c in s.candidates] == [late]


def _fake_wave(missing: set[str], mismatch: set[str], calls: list[list[str]]):
    def run_wave(wave):
        calls.append([s.clip_id for s in wave])
        outcomes = []
        for s in wave:
            if s.raw_file_name in missing:
                outcomes.append(Outcome(MISSING, {}))
            elif s.clip_id in mismatch:
                outcomes.append(Outcome(MISMATCH, {}))
            else:
                outcomes.append(Outcome(CUT, {}))
        return outcomes

    return run_wave


def test_fill_takes_the_first_successes_in_rank_order_one_per_segment():
    plan = window_select.strata(_index(), _cfg())
    all_segments = sorted({c.raw_file_name for s in plan for c in s.candidates})
    missing = set(all_segments[::5])
    first = plan[0].candidates
    mismatch = {first[1].clip_id}
    calls: list[list[str]] = []
    attempts = window_select.fill(plan, _fake_wave(missing, mismatch, calls))
    cut = [a for a in attempts if a.outcome.status == CUT]
    # Every stratum reaches its quota; no clip is tried twice; one window per segment.
    for stratum in plan:
        assert sum(1 for a in cut if a.stratum is stratum) == stratum.quota
    tried = [a.source.clip_id for a in attempts]
    assert len(tried) == len(set(tried))
    assert len({a.source.raw_file_name for a in cut}) == len(cut)
    assert not {a.source.raw_file_name for a in cut} & missing
    # A wave never asks for more than the strata still need.
    assert len(calls[0]) == sum(s.quota for s in plan)
    assert len(calls) > 1  # failures were replaced in later waves
    # Alone, a stratum's windows are its first successes in rank order.
    calls.clear()
    alone = window_select.fill(plan[:1], _fake_wave(missing, mismatch, calls))
    used: set[str] = set()
    expected = []
    for c in first:
        if c.raw_file_name in missing or c.clip_id in mismatch or c.raw_file_name in used:
            continue
        used.add(c.raw_file_name)
        expected.append(c.clip_id)
    assert [a.source.clip_id for a in alone if a.outcome.status == CUT] == expected[: plan[0].quota]


# --- the stage, end to end ------------------------------------------------------


def _fake_cutter(missing: set[str], mismatch: set[str], called: list[str]):
    def cut(source: SourceClip, n_frames: int) -> VptWindow:
        called.append(source.clip_id)
        if source.raw_file_name in missing:
            raise urllib.error.HTTPError(source.raw_file_name, 404, "Not Found", None, None)
        if source.clip_id in mismatch:
            raise ValueError("segment gives a 90-frame clip")
        clip = dataclasses.replace(window_clip(source, n_frames), length=n_frames)
        return VptWindow(clip=clip, parquet=b"parquet:" + clip.clip_id.encode(),
                         video=b"video", record={"clip_id": clip.clip_id},
                         plan=WindowPlan(frames=None, clip_start=0, anchor=0), cursors=(),
                         bytes_downloaded={"video": 10, "actions": 5})  # fmt: skip

    return cut


def test_run_writes_leak_free_rows_and_resumes(tmp_path: Path):
    sources = _index()
    cfg = _cfg()
    segments = sorted({s.raw_file_name for s in sources})
    missing = set(segments[:3])
    mismatch = {sources[7].clip_id}
    called: list[str] = []
    out = tmp_path / "results" / "w"
    out.mkdir(parents=True)
    commits: list[int] = []
    summary = windows.run(cfg, tmp_path, out, commit=lambda: commits.append(1),
                          cut=_fake_cutter(missing, mismatch, called), sources=sources)  # fmt: skip
    rows = json.loads((out / "clips.json").read_text())
    assert summary["n_windows"] == len(rows) == 50
    by_id = {s.clip_id: s for s in sources}
    for row in rows:
        source = by_id[row["clip_id"].replace("-w30-", "-")]
        # No window of a validation player is labelled training, and vice versa.
        assert row["is_validation"] == gamewam.is_validation(source.as_clip(), 0.3)
        assert row["player"] == gamewam.player_of(source.as_clip())
        assert row["split"] not in gamewam.SPLITS
        assert (
            (tmp_path / "gamewam" / row["parquet"]).read_bytes().endswith(row["clip_id"].encode())
        )
    assert summary["n_validation"] == sum(r["is_validation"] for r in rows) > 0
    assert len({r["raw_file_name"] for r in rows}) == len(rows)
    assert summary["n_missing"] > 0
    assert summary["n_mismatch"] == (1 if mismatch & set(called) else 0)
    assert commits
    assert windows.gate(summary, cfg) == []
    # A rerun reuses every stored outcome: nothing is cut again, same rows.
    again: list[str] = []
    windows.run(cfg, tmp_path, out, cut=_fake_cutter(missing, mismatch, again), sources=sources)
    assert again == []
    assert json.loads((out / "clips.json").read_text()) == rows


def test_run_refuses_a_row_on_the_wrong_side(tmp_path: Path, monkeypatch):
    real_row = windows.prepared_row

    def flipped(clip, val_fraction):
        row = real_row(clip, val_fraction)
        return {**row, "is_validation": not row["is_validation"]}

    monkeypatch.setattr(windows, "prepared_row", flipped)
    with pytest.raises(ValueError, match="split differs"):
        windows.run(_cfg(), tmp_path, tmp_path, cut=_fake_cutter(set(), set(), []),
                    sources=_index())  # fmt: skip
    assert not (tmp_path / "clips.json").exists()


def test_other_http_errors_stop_the_stage(tmp_path: Path):
    def cut(source, n_frames):
        raise urllib.error.HTTPError(source.raw_file_name, 403, "Forbidden", None, None)

    with pytest.raises(urllib.error.HTTPError):
        windows.run(_cfg(), tmp_path, tmp_path, cut=cut, sources=_index())


def test_gate_fails_short_or_mismatched_results():
    cfg = _cfg()
    good = {"n_windows": 50, "n_asked": 50, "n_validation": 5, "n_mismatch": 0,
            "n_attempts": 60, "median_length": 600}  # fmt: skip
    assert windows.gate(good, cfg) == []
    assert len(windows.gate({**good, "n_windows": 40}, cfg)) == 1
    assert len(windows.gate({**good, "n_validation": 0}, cfg)) == 1
    assert len(windows.gate({**good, "n_mismatch": 2}, cfg)) == 1
    assert len(windows.gate({**good, "median_length": 500}, cfg)) == 1


def test_run_with_the_real_cutter_on_a_local_segment(tmp_path: Path):
    """Real ``cut_window`` (parquet, MP4) through the stage, on a synthetic segment."""
    import pandas as pd
    from test_vpt_windows import _segment

    video, actions = _segment(tmp_path, 260, anchor=200)
    source = SourceClip("7xx", 1234, "data_7.7_tiny-test-player-f153ac423f61-20220101-000000",
                        "craft_item:ladder", event_anchor_time=200, length=96)  # fmt: skip
    cfg = WindowConfig(groups=(WindowGroup("ladder", ("craft_item:ladder",), 1),),
                       window_frames=120)  # fmt: skip

    def cut(s: SourceClip, n_frames: int) -> VptWindow:
        return cut_window(s, n_frames, video=str(video), actions=str(actions))

    out = tmp_path / "result"
    out.mkdir()
    summary = windows.run(cfg, tmp_path, out, cut=cut, sources=[source])
    (row,) = json.loads((out / "clips.json").read_text())
    assert row["clip_id"] == "7xx-w6-001234"
    table = pd.read_parquet(tmp_path / "gamewam" / row["parquet"])
    assert len(table) == row["length"] == 120
    assert (tmp_path / "gamewam" / row["video"]).stat().st_size > 0
    (record,) = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    assert record["source_clip_id"] == "7xx-001234"
    assert summary["decision_steps"] == 30
    assert summary["n_validation"] == int(row["is_validation"])
