"""E5's comparison tools: the exact McNemar test, pairing by world, behaviour measures, captions.

Each case has a known answer worked out by hand, so a defect in pairing or
counting fails here instead of moving a reported number.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

from mcgnn.evaluation import compare
from mcgnn.evaluation.stats import mcnemar_exact

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    """Import a script as a module (scripts/ is not a package; e5_videos imports e5_compare)."""
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def test_mcnemar_matches_hand_computed_binomial_tails():
    # A against B on sheep (recorded 2026-10-15): only A 4, only B 9 -> 2 * P(X <= 4 | 13, 1/2).
    expected = 2 * sum(math.comb(13, i) for i in range(5)) / 2**13
    assert mcnemar_exact(4, 9) == pytest.approx(expected)
    assert mcnemar_exact(4, 9) == pytest.approx(0.267, abs=1e-3)
    assert mcnemar_exact(9, 4) == mcnemar_exact(4, 9)  # two-sided: order does not matter


def test_mcnemar_edge_cases():
    assert mcnemar_exact(0, 0) == 1.0  # no discordant trial carries no evidence
    assert mcnemar_exact(5, 5) == 1.0  # capped at 1
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    with pytest.raises(ValueError, match="non-negative"):
        mcnemar_exact(-1, 3)


# ---------------------------------------------------------------------------------------------
# Pairing by world
# ---------------------------------------------------------------------------------------------
def _write_results(path: Path, rows: list[tuple[str, int, bool, int]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    with (path / "results.jsonl").open("w") as f:
        for task, index, success, steps in rows:
            f.write(json.dumps({"event_key": f"kill_entity:{task}", "index": index,
                                "success": success, "steps": steps}) + "\n")  # fmt: skip
    return path


def test_pairing_counts_worlds_by_task_and_index(tmp_path):
    x_rows = [("sheep", 0, True, 80), ("sheep", 1, True, 450), ("sheep", 2, False, 600)]
    y_rows = [("sheep", 0, False, 600), ("sheep", 1, True, 90), ("sheep", 2, False, 600)]
    x = compare.load_trials(_write_results(tmp_path / "x", [*x_rows, ("zombie", 0, True, 100)]))
    y = compare.load_trials(_write_results(tmp_path / "y", [*y_rows, ("sheep", 3, True, 50)]))
    p = compare.paired(x, y, ("sheep",))
    # sheep 3 is only in y, so it is left out; zombie is not asked for.
    assert (p.n, p.both, p.only_x, p.only_y, p.neither) == (3, 1, 1, 0, 1)
    # Within the published 300-tick cap, x's 450-tick kill no longer counts.
    capped = compare.paired(x, y, ("sheep",), cap=300)
    assert (capped.both, capped.only_x, capped.only_y) == (0, 1, 1)
    assert compare.discordant(x, y, "sheep") == [0]
    assert compare.discordant(y, x, "sheep", cap=300) == [1]
    assert str(compare.rate(x, ("sheep", "zombie"))).startswith("3/4 (")


def test_a_resumed_trial_keeps_its_last_result(tmp_path):
    d = _write_results(tmp_path / "r", [("sheep", 0, False, 600), ("sheep", 0, True, 120)])
    assert compare.load_trials(d)[("sheep", 0)].success


# ---------------------------------------------------------------------------------------------
# Behaviour measures
# ---------------------------------------------------------------------------------------------
def _step(step, tick, attack, inventory=0.0):
    return {
        "step": step,
        "qwen": {"tick": tick},
        "action": {"attack": attack, "inventory": inventory},
    }


def _tick(step, phrases, sees_target=True, valid=True):
    edges = [{"from": "vision", "to": "n1", "type": "shows"}] if sees_target else []
    nodes = [{"id": "n1", "type": "object", "text": "sheep"}]
    belief = {"nodes": nodes, "edges": edges}
    return {"step": step, "written_phrases": phrases, "belief_valid": valid, "belief": belief}


def test_attack_is_split_by_the_command_each_step_read():
    ticks = [_tick(0, ["walk forward"]), _tick(5, ["attack"])]
    steps = [
        _step(s, 0 if s < 5 else 5, a)
        for s, a in zip(range(8), (0, 0, 0, 0.25, 0, 1, 1, 0.5), strict=True)
    ]
    told, otherwise = compare.attack_split(steps, ticks)
    assert told == [1, 1, 0.5]
    assert otherwise == [0, 0, 0, 0.25, 0]


def test_one_tick_of_inventory_counts_as_a_press():
    assert compare.pressed_inventory([_step(0, 0, 0), _step(1, 0, 0, inventory=0.25)])
    assert not compare.pressed_inventory([_step(0, 0, 0)])


def test_on_screen_share_separates_failed_trials_and_skips_invalid_graphs():
    trials = {
        ("sheep", 0): compare.Trial("sheep", 0, True, 40),
        ("sheep", 1): compare.Trial("sheep", 1, False, 600),
    }
    steps = {k: [_step(0, 0, 0)] for k in trials}
    ticks = {
        ("sheep", 0): [_tick(0, [], True), _tick(5, [], True)],
        ("sheep", 1): [_tick(0, [], True), _tick(5, [], False), _tick(10, [], True, valid=False)],
    }
    b = compare.behaviour(trials, steps, ticks, ("sheep",))
    assert b.on_screen["sheep"] == pytest.approx((1.0 + 0.5) / 2)
    assert b.on_screen_failed["sheep"] == pytest.approx(0.5)  # the invalid graph is not counted
    assert b.inventory_trials == 0


# ---------------------------------------------------------------------------------------------
# Captions and the inventory
# ---------------------------------------------------------------------------------------------
def test_captions_show_what_each_arm_reads():
    videos = _script("e5_videos")
    tick = {
        "step": 0, "belief_valid": True, "written_phrases": ["attack"],
        "belief": {"nodes": [{"id": "n2", "type": "subgoal", "text": "attack {sheep}"},
                             {"id": "n3", "type": "object", "text": "sheep"}],
                   "edges": [{"from": "n2", "to": "n3", "type": "targets"},
                             {"from": "vision", "to": "n3", "type": "shows"}]},
    }  # fmt: skip
    graph = videos.caption(tick, {"fusion": "qwen_transformer", "view": "full"})
    plain = videos.caption(tick, {"fusion": "qwen_dense", "view": "full"})
    reduced = videos.caption(tick, {"fusion": "qwen_transformer", "view": "commands"})
    assert "Edges: screen->1 nodes; attack (sheep) -targets-> sheep" in graph
    assert "Edges" not in plain
    assert "Nodes (no edges)" in plain
    assert reduced.startswith("Reads commands: attack")
    assert "not read" in reduced
    assert "{sheep}" not in graph  # Qwen's braces would open an ASS override tag


def test_caption_times_follow_the_step_length():
    videos = _script("e5_videos")
    reads = {"fusion": "qwen_dense", "view": "full", "ticks_per_step": 4}
    ticks = [{"step": 0, "belief_valid": False}, {"step": 5, "belief_valid": False}]
    ass = videos.captions(ticks, reads, "header", end_s=3.0)
    # Step 5 at 4 frames a step and 20 frames a second starts at 1 s.
    assert "Dialogue: 0,0:00:00.00,0:00:01.00,Cap" in ass
    assert "Dialogue: 0,0:00:01.00,0:00:03.00,Cap" in ass


def test_inventory_reads_e5_records_without_the_standard_fields():
    inventory = _script("run_inventory")
    e5 = {
        "stage": "e5_graphs",
        "sample": None,
        "written_at": "2026-10-15T23:34:35+0000",
        "config": {"annotations": ["a1", "a2"]},
        "summary": {"cost_usd_est": 0.01, "seconds": 40, "nodes": 7},
    }
    row = inventory.row("e5/graphs/fb5c795a928f7381", e5)
    assert (row["status"], row["key"], row["upstream"]) == ("complete", "fb5c795a928f7381", "a1,a2")
    assert (row["cost_usd_est"], row["seconds"]) == (0.01, 40)
    assert inventory.row("results/abc", None)["status"] == "incomplete"


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("fc-match"), reason="needs ffmpeg"
)
def test_a_tile_past_a_short_clips_end_takes_its_last_frame(tmp_path):
    """A won trial's clip ends at the kill; ffmpeg asked for a later frame writes nothing.

    Found 2026-11-02: the overview of two winning arms failed on a missing tile
    while ffmpeg exited 0. The tile must use the last frame instead.
    """
    videos = _script("e5_videos")
    clip = tmp_path / "short.mp4"
    videos.ffmpeg("-f", "lavfi", "-i", "testsrc=duration=1:size=320x180:rate=20", str(clip))
    out = tmp_path / "tile.png"
    videos.tile(clip, 13.0, "test 2 tick 260", out)
    assert out.exists()


def test_a_copied_record_is_listed_once_more_and_not_counted_again(tmp_path):
    inventory = _script("run_inventory")
    record = {"stage": "train", "key": "k", "written_at": "2026-11-03T00:00:00+0000",
              "cost_usd_est": 3.2, "summary": {}}  # fmt: skip
    rows = inventory.mark_copies([
        inventory.row("results/k", record, "nicbk"),
        inventory.row("results/k", record, "koa-lanakila-chang"),
        inventory.row("results/other", None, "koa-lanakila-chang"),
    ])  # fmt: skip
    assert [r["status"] for r in rows] == ["complete", "copy", "incomplete"]
    inventory.write_outputs(rows, tmp_path)
    text = (tmp_path / "runs.md").read_text()
    assert "1 complete runs, 1 incomplete directories, 1 copies" in text
    assert "estimated cost of the complete runs $3.20" in text
