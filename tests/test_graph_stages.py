"""E5 stages 1-2 end to end on a tiny synthetic extraction, with a fake System 2.

The sample stage reads the stored formats (extract shard labels, camera
degrees, packs with real encoded video) and the annotation stage drives the
same code the GPU runs, with a fake engine in place of vLLM. This is the free
shake-out before any paid run (AGENTS.md, "Spending money is a decision").
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mcgnn.graphs import prompts

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("minestudio", exc_type=ImportError)

TICKS = 4
N_FRAMES = 48  # 12 decision steps


def _clip_bytes(seed: int, gui_from_step: int) -> tuple[bytes, bytes]:
    """A clip's parquet (GameWAM layout) and an H.264 video of ``N_FRAMES`` frames."""
    import av
    import pandas as pd

    rng = np.random.default_rng(seed)
    actions = np.zeros((N_FRAMES, 22), dtype=np.float32)
    actions[:, 1] = -4.0  # turning left 4 degrees per tick: "turn camera left fast"
    actions[:, 2] = (rng.random(N_FRAMES) < 0.9).astype(np.float32)  # forward
    state = np.zeros((N_FRAMES, 6), dtype=np.float32)
    state[gui_from_step * TICKS :, 5] = 1.0  # a menu open from that step
    table = pd.DataFrame({"action": list(actions), "observation.state": list(state)})
    parquet = io.BytesIO()
    table.to_parquet(parquet)
    video = io.BytesIO()
    with av.open(video, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 36, "yuv420p"
        for i in range(N_FRAMES):
            frame = np.full((36, 64, 3), (i * 5) % 255, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return parquet.getvalue(), video.getvalue()


def _fake_extraction(root: Path) -> tuple[Path, Path, Path]:
    """One extract shard of 3 training clips (plus 1 validation), its labels and its pack."""
    from mcgnn.stages.extract import _decode_clip, _init_decoder

    _init_decoder()
    extract, labels, packs = root / "extract", root / "labels", root / "pack"
    for d in (extract / "shards", labels / "shards", packs / "packs"):
        d.mkdir(parents=True)
    clips = [
        ("c-sheep", "kill_entity:sheep", False, 99),
        ("c-iron", "mine_block:iron_ore", False, 99),
        ("c-table", "craft_item:crafting_table", False, 6),
        ("c-val", "kill_entity:sheep", True, 99),
    ]
    blob, entries, offset = io.BytesIO(), [], 0
    buttons, camera, gui, degrees, starts, n_steps = [], [], [], [], [], []
    for i, (cid, _event, _val, gui_from) in enumerate(clips):
        parquet, video = _clip_bytes(i, gui_from)
        blob.write(parquet + video)
        entries.append({
            "row": {"clip_id": cid}, "parquet": [offset, len(parquet)],
            "video": [offset + len(parquet), len(video)],
        })  # fmt: skip
        offset += len(parquet) + len(video)
        decoded = _decode_clip(parquet, video, TICKS)
        starts.append(sum(n_steps))
        n_steps.append(len(decoded["frames"]))
        buttons.append(decoded["buttons"])
        camera.append(decoded["camera"])
        gui.append(decoded["gui_open"])
        deg = np.zeros((n_steps[-1], TICKS, 2), dtype=np.float32)
        deg[..., 1] = -4.0
        degrees.append(deg)
    (packs / "packs" / "pack-000.bin").write_bytes(blob.getvalue())
    (packs / "packs" / "pack-000.index.json").write_text(json.dumps(entries))
    np.savez(
        extract / "shards" / "shard-000.labels.npz",
        buttons=np.concatenate(buttons), camera=np.concatenate(camera),
        gui_open=np.concatenate(gui), clip_ids=np.array([c[0] for c in clips]),
        events=np.array([c[1] for c in clips]), is_val=np.array([c[2] for c in clips]),
        starts=np.array(starts), n_steps=np.array(n_steps),
    )  # fmt: skip
    np.save(labels / "shards" / "shard-000.camera_deg.npy", np.concatenate(degrees))
    return extract, labels, packs


# Qwen's commands in the fake: turning left fast and walking forward, linked to the sheep.
COMMAND_ANSWER = json.dumps({
    "nodes": [{"id": "c1", "type": "command", "text": "turn camera"},
              {"id": "c2", "type": "direction", "text": "left"},
              {"id": "c3", "type": "manner", "text": "fast"},
              {"id": "c4", "type": "command", "text": "walk"},
              {"id": "c5", "type": "direction", "text": "forward"}],
    "edges": [{"from": "c2", "to": "c1", "type": "direction_of"},
              {"from": "c3", "to": "c1", "type": "manner_of"},
              {"from": "c5", "to": "c4", "type": "direction_of"},
              {"from": "n2", "to": "c1", "type": "guides"}],
})  # fmt: skip


class _Engine:
    """Answers every call with a fixed valid graph; keeps ``stats`` like ``VllmEngine``."""

    def __init__(self):
        from mcgnn.graphs.vllm_engine import CallStats

        self.stats: dict[str, CallStats] = {}
        self._stats = CallStats

    def _count(self, kind: str, n: int) -> None:
        s = self.stats.setdefault(kind, self._stats())
        s.calls += n
        s.seconds += 0.1 * n

    def beliefs(self, images, tasks, memories):
        self._count("belief", len(images))
        text = json.dumps({
            "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                      {"id": "n2", "type": "object", "text": "sheep", "bbox_2d": [0, 0, 500, 500]}],
            "edges": [{"from": "n1", "to": "n2", "type": "targets"}], "memory": "seen",
        })  # fmt: skip
        return [prompts.parse_belief(text, 64, 36) for _ in images]

    def commands(self, tasks, beliefs, images, mode, kind=None, records=None, histories=None):
        assert (records is not None) == (mode == "footage")  # only footage gets the record
        assert mode == "footage"  # the evaluation-time choice is not run (user, 2026-10-13)
        most = 3 if kind == "footage_3" else 6  # frames only, no close-up
        assert all(1 <= len(frames) <= most for frames in images)
        self._count(kind or mode, len(beliefs))
        return [prompts.parse_command(COMMAND_ANSWER, b) for b in beliefs]

    def stats_dict(self):
        return {k: v.as_dict() for k, v in self.stats.items()}


def test_simulator_clips_take_the_frame_starting_each_step_and_carry_no_labels(tmp_path: Path):
    from mcgnn.stages import graph_annotate, graph_sample

    extract, labels, packs = _fake_extraction(tmp_path)
    video = tmp_path / "vol" / "results" / "k" / "videos" / "kill_entity-sheep-00.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(_clip_bytes(0, N_FRAMES)[1])  # 48 frames: brightness (5 i) % 255 at frame i
    sim = graph_sample.SimVideo("results/k/videos/kill_entity-sheep-00.mp4", "kill_entity:sheep")
    cfg = graph_sample.GraphSampleConfig(groups=(), sim_videos=(sim,))
    out = tmp_path / "sample"
    summary = graph_sample.run(
        cfg, [extract], [labels], [packs], [1], [1], TICKS, out, volume_root=tmp_path / "vol"
    )
    assert summary["n_clips"] == 0
    assert summary["n_sim_clips"] == 1
    assert summary["n_frames"] == 12  # a 48-frame video has 12 four-tick steps (fewer than 24)
    with np.load(out / "clips" / "sim-0-kill_entity-sheep.npz") as z:  # one file per clip
        brightness = z["frames"][:, 18, 32, 0].astype(int)
        assert z["gui_open"].sum() == 0  # no slots on plain frames: no menu
    assert np.abs(brightness - np.arange(12) * TICKS * 5).max() <= 3  # frame 4 s starts step s
    meta = json.loads((out / "sample.json").read_text())["clips"]
    assert meta[0]["source"] == "simulator"
    assert meta[0]["hindsight"] is None
    clips = graph_annotate.load_clips(out)
    assert clips[0].labels is None
    assert clips[0].source == "simulator"


def test_sample_then_annotate_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from mcgnn.stages import graph_annotate, graph_sample

    extract, labels, packs = _fake_extraction(tmp_path)
    cfg = graph_sample.GraphSampleConfig(
        groups=(
            graph_sample.Group("sheep", "kill_entity:sheep", 2),  # only 1 training sheep clip
            graph_sample.Group("mining", "mine_block:", 1),
            graph_sample.Group("crafting", "craft_item:", 1),
        )
    )
    out = tmp_path / "sample"
    summary = graph_sample.run(cfg, [extract], [labels], [packs], [1], [1], TICKS, out)
    assert summary["n_clips"] == 3  # the validation clip is never drawn
    assert summary["n_frames"] == 36
    assert summary["menu_frames"] == 6  # the crafting clip's menu from step 6
    meta = json.loads((out / "sample.json").read_text())["clips"]
    assert {m["clip_id"] for m in meta} == {"c-sheep", "c-iron", "c-table"}
    sheep = next(m for m in meta if m["clip_id"] == "c-sheep")
    assert sheep["task"] == "Kill a sheep."
    assert sheep["tick_steps"] == [0, 5, 10]
    assert sheep["hindsight"][0][0] == ["turn camera", ["left"], "fast"]
    assert ["walk", ["forward"], None] in sheep["hindsight"][0]

    monkeypatch.setattr(graph_annotate, "BULK", 7)
    result = graph_annotate.run(out, tmp_path / "annotation", _Engine(), 5, compare_frames=(3,))
    lines = (tmp_path / "annotation" / "records.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in lines]
    assert len(rows) == 9  # 3 clips × 3 ticks
    quality = result["quality"]
    assert quality["belief_valid"] == quality["written_valid"] == 1.0
    assert quality["ticks_with_written_commands_linked"] == "9/9"
    assert result["calls"]["belief"]["calls"] == 9
    assert result["calls"]["footage"]["calls"] == 9
    assert "choose" not in result["calls"]
    assert result["calls"]["footage_3"]["calls"] == 9  # the 3-frame comparison, kept apart
    assert set(quality["tracking"]) == {"written", "written_3"}
    # Re-reading the stored raw answers with the same parser gives the same rows.
    from mcgnn.graphs.reparse import reparse_row

    assert [reparse_row(r, width=64, height=36) for r in rows] == rows
    assert "chosen" not in rows[0]
    assert rows[0]["written_3_phrases"] == rows[0]["written_phrases"]
    assert rows[0]["commands"]["written_3"] == rows[0]["commands"]["written"]
    assert result["bulk"]["belief_bulk"]["calls"] == result["bulk"]["footage_bulk"]["calls"] == 7
    table_rows = [r for r in rows if r["clip_id"] == "c-table"]
    assert table_rows[2]["label_phrases"][0].startswith("move cursor")  # menu open at step 10
    # The fake always turns left: it agrees with the player's left turns, so the camera
    # channel scores its recall of "left" (1) and of the other labels the player showed (0).
    camera = quality["tracking"]["written"]["channels"]["camera_x"]
    assert camera["recall"].get("left") == 1.0
    assert all(r == 0.0 for label, r in camera["recall"].items() if label != "left")
    assert quality["by_source"] == {}  # no simulator clips here: nothing to compare
    assert rows[0]["task"] == "Kill a sheep." or rows[0]["task"].startswith(("Mine", "Make"))


def test_choose_is_seeded_and_disjoint():
    from mcgnn.stages.graph_sample import ClipRef, Group, choose

    refs = [ClipRef(f"c{i}", "kill_entity:sheep" if i < 5 else "kill_entity:cow", 0, 0, i, 24)
            for i in range(10)]  # fmt: skip
    groups = (Group("sheep", "kill_entity:sheep", 3), Group("kills", "kill_entity:", 4))
    a, b = choose(refs, groups, 0), choose(refs, groups, 0)
    assert a == b
    assert len({r.clip_id for r in a}) == 7
    assert sum(r.event == "kill_entity:sheep" for r in a[:3]) == 3


def test_sample_refuses_extractions_with_no_clips(tmp_path: Path):
    # Extract keys from different code point at empty directories: fail by name,
    # not with a bare numpy error after the loop.
    from mcgnn.stages import graph_sample

    with pytest.raises(FileNotFoundError, match="no training clips"):
        graph_sample.run(
            graph_sample.GraphSampleConfig(), [tmp_path / "missing"], [tmp_path], [tmp_path],
            [1], [1], TICKS, tmp_path / "out",
        )  # fmt: skip


def test_stage_2_leaves_out_stage_1_clips():
    from mcgnn.stages.graph_sample import STAGE1_GROUPS, ClipRef, Group, choose

    refs = [ClipRef(f"c{i}", "kill_entity:sheep", 0, 0, i, 24) for i in range(30)]
    stage1 = {c.clip_id for c in choose(refs, STAGE1_GROUPS, 0)}
    rest = [c for c in refs if c.clip_id not in stage1]
    stage2 = choose(rest, (Group("sheep", "kill_entity:sheep", 100),), 0)
    assert len(stage1) == 4
    assert len(stage2) == 26  # every other clip, none of stage 1's
    assert not stage1 & {c.clip_id for c in stage2}


def test_the_gate_passes_a_good_summary_and_names_what_fails():
    from mcgnn.stages import graph_gate

    quality = {
        "belief_valid": 0.97, "written_valid": 1.0,
        "tracking": {"written": {"balanced_accuracy": dict.fromkeys(graph_gate.CHANNELS, 0.9)}},
        "format": {"directions_lost": 5, "directions_recorded": 100, "edges_lost": 6,
                   "belief_edges": 1000, "footage_links_lost": 20, "footage_links": 300},
        "routing": {"ticks_with_vision": 0.95},
    }  # fmt: skip
    assert graph_gate.check(quality)["passed"]
    quality["format"]["directions_lost"] = 17  # 17%: the regression stage 1 caught
    quality["tracking"]["written"]["balanced_accuracy"]["camera_x"] = 0.8
    result = graph_gate.check(quality)
    assert not result["passed"]
    failed = [name for name, v in result["levels"].items() if not v["passed"]]
    assert failed == ["footage follows camera_x", "recorded directions lost"]


def test_the_projection_plans_on_the_measured_rate_plus_model_loads():
    from mcgnn import costs, modal_e5

    annotated = {
        "bulk": {
            "belief_bulk": {"seconds_per_call": 0.1},
            "footage_bulk": {"seconds_per_call": 0.1},
        },
        "seconds_per_tick": 0.25,
        "load_seconds": 180.0,
    }
    out = modal_e5.projection({"full_ticks": 36_000}, annotated)
    res = modal_e5.ANNOTATE_RES
    rate = costs.estimate_cost(1.0, res.gpu, res.cpu, res.memory_mb / 1024)
    assert out["gpu_hours_at_measured_rate"] == 2.5  # 36,000 ticks × 0.25 s
    assert out["usd_at_measured_rate"] == round(9000 * rate, 2)
    assert out["usd_total"] == round((9000 + 180 * modal_e5.FULL_GPUS) * rate, 2)
    assert out["usd"] < out["usd_at_measured_rate"]  # the bulk rate leaves out preparation
    # Another GPU type and count, and a run without the bulk measurement.
    b200 = modal_e5.projection({"full_ticks": 36_000}, {**annotated, "bulk": {}}, "B200", 3)
    b200_rate = costs.estimate_cost(1.0, "B200", res.cpu, res.memory_mb / 1024)
    assert b200["usd"] is None
    assert b200["usd_total"] == round((9000 + 180 * 3) * b200_rate, 2)
    assert b200["wall_minutes"] == round((9000 + 540) / 3 / 60, 1)


def test_stage3_sample_takes_every_clip_once_and_resumes_without_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Stage 3 annotates every clip, validation included; a rerun reuses stored clips."""
    from mcgnn.stages import extract, graph_sample

    ext, labels, packs = _fake_extraction(tmp_path)
    out = tmp_path / "sample"
    args = ([ext], [labels], [packs], [1], [1], TICKS, 5, out)
    parts = [graph_sample.run_full_part(*args, part=k, n_parts=2) for k in range(2)]
    assert [p["packs"] for p in parts] == [1, 0]  # one pack, dealt to part 0
    summary = graph_sample.merge_parts(out, 2)
    assert summary["n_clips"] == 4
    assert summary["n_validation"] == 1  # the validation clip is annotated too
    meta = json.loads((out / "sample.json").read_text())["clips"]
    assert [m["clip_id"] for m in meta] == sorted(["c-sheep", "c-iron", "c-table", "c-val"])
    assert next(m for m in meta if m["clip_id"] == "c-val")["is_validation"] is True
    with np.load(out / "clips" / "c-table.npz") as z:
        assert z["frames"].shape == (12, 36, 64, 3)
        assert z["gui_open"][6:].all()  # its menu opens at step 6
    # A rerun (after a stop) describes stored clips from their labels and decodes none.
    monkeypatch.setattr(extract, "_decode_clip", lambda *a: pytest.fail("decoded again"))
    again = graph_sample.run_full_part(*args, part=0, n_parts=2)
    assert again["reused"] == 4
    assert len(json.loads((out / "parts" / "part-000.json").read_text())) == 4
    assert graph_sample.merge_parts(out, 2) == summary


def test_shards_put_the_windows_together_and_share_the_rest(tmp_path: Path):
    from mcgnn.stages import graph_annotate

    clips = [{"clip_id": f"c{i}", "n_steps": 24} for i in range(5)]
    clips += [{"clip_id": f"w{i}", "n_steps": 150} for i in range(2)]
    (tmp_path / "sample.json").write_text(json.dumps({"clips": clips}))
    assert graph_annotate.shard_ids(tmp_path, 0, 1) == [c["clip_id"] for c in clips]
    shards = [graph_annotate.shard_ids(tmp_path, k, 3) for k in range(3)]
    assert shards == [["c0", "c2", "c4"], ["c1", "c3"], ["w0", "w1"]]
    assert sorted(c for s in shards for c in s) == sorted(c["clip_id"] for c in clips)  # once


def test_an_annotation_run_resumes_from_its_finished_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mcgnn.stages import graph_annotate, graph_sample

    extract, labels, packs = _fake_extraction(tmp_path)
    cfg = graph_sample.GraphSampleConfig(groups=(graph_sample.Group("all", "", 3),), sim_videos=())
    out = tmp_path / "sample"
    graph_sample.run(cfg, [extract], [labels], [packs], [1], [1], TICKS, out)
    monkeypatch.setattr(graph_annotate, "BULK", 2)
    first = graph_annotate.run(out, tmp_path / "a", _Engine(), 5, max_frames=12)  # 3 chunks
    rows = (tmp_path / "a" / "records.jsonl").read_text()
    (tmp_path / "a" / "chunks" / "chunk-0002.jsonl").unlink()  # as if stopped in chunk 2
    again = graph_annotate.run(out, tmp_path / "a", _Engine(), 5, max_frames=12)
    assert again["chunks_resumed"] == 2
    assert again["calls"]["belief"]["calls"] == 3  # only chunk 2's clip (3 ticks) redone
    assert (tmp_path / "a" / "records.jsonl").read_text() == rows
    assert first["quality"] == again["quality"]
