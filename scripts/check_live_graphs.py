"""Known-answer check: evaluation's live System 2 path rebuilds the annotation's graphs exactly.

e5-evaluation.md, "Checks before any paid run", check 1. Stored annotation
answers (a stage-2 run) are replayed through ``graphs.live`` on the same
clips' frames and menu states, with the clips stepped together and ticked in
one batch, as the evaluation does. The replay engine answers each call with
the stored raw answer for that clip and tick (the footage answer standing in
for the choice), and checks what it was asked against what the annotation
asked: the task, the memory chained from the previous answers, the number of
images, and the command history.

Then, per tick, the live row must match the stored row (frame steps, slots,
menu, memory), and System 1's input must match training's: the graphs each
step of each clip reads, with every text index resolved to its string, built
from the live rows (``LiveEpisode.graph_ticks``, as at evaluation) and from
the stored rows re-read and packed as training packed them
(``reparse.reparse_row``, ``tensors.build``, ``tensors.step_ticks``).

    uv run python scripts/check_live_graphs.py <sample_dir> <records.jsonl>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.batch import collate
from mcgnn.graphs.live import CHOOSE, LiveEpisode, answer_tick, tick
from mcgnn.graphs.prompts import HISTORY_TICKS, parse_belief, parse_command
from mcgnn.graphs.reparse import reparse_row
from mcgnn.graphs.tensors import GraphTable, build, step_ticks

PERIOD = 5
WINDOW = 16


class ReplayEngine:
    """Answers with the stored raw answers; records every mismatch in what it was asked."""

    def __init__(self, rows: dict[tuple[str, int], dict[str, Any]]):
        """``rows``: stored rows by (clip, step)."""
        self.rows = rows
        self.order: list[tuple[str, int]] = []  # (clip, step) of each request, set per tick
        self.problems: list[str] = []
        self.chosen: dict[str, list[list[cmd.Command]]] = {}

    def beliefs(self, images, tasks, memories):
        """The stored belief answers, checking the memory, task and image count asked with."""
        out = []
        for (clip, step), frames, task, memory in zip(
            self.order, images, tasks, memories, strict=True
        ):
            row = self.rows[(clip, step)]
            if memory != row["memory_in"]:
                self.problems.append(f"{clip}@{step}: memory differs")
            if task != row["task"]:
                self.problems.append(f"{clip}@{step}: task differs")
            if len(frames) != len(row["frame_steps"]) + 1:  # the frames, then the close-up
                self.problems.append(f"{clip}@{step}: {len(frames)} images")
            h, w = frames[0].shape[:2]
            out.append(parse_belief(row["raw"]["belief"], w, h))
        return out

    def commands(self, tasks, beliefs, images, mode, kind=None, records=None, histories=None):
        """The stored footage answers as the choices, checking the mode and the history."""
        if mode != CHOOSE or records is not None or histories is None:
            self.problems.append(f"command call in mode {mode!r}, records {records is not None}")
        out = []
        for (clip, step), belief, history in zip(self.order, beliefs, histories or [], strict=True):
            earlier = self.chosen.setdefault(clip, [])
            if history != earlier[-HISTORY_TICKS:]:
                self.problems.append(f"{clip}@{step}: history differs")
            answer = parse_command(self.rows[(clip, step)]["raw"]["written"], belief)
            earlier.append(cmd.parse_command_graph(answer.graph)[0])
            out.append(answer)
        return out


def resolved(table: GraphTable, ticks: np.ndarray) -> dict[str, Any]:
    """The collated graphs of ``ticks`` with text indices replaced by their strings."""
    b = collate(table, ticks)
    texts = np.array(table.texts, dtype=object)
    return {
        "qwen_text": list(texts[b.qwen_text]),
        "qwen_type": list(texts[b.qwen_type]),
        "qwen_kind": b.qwen_kind.tolist(),
        "qwen_graph": b.qwen_graph.tolist(),
        "qq_index": b.qq_index.tolist(),
        "qq_type": list(texts[b.qq_type]),
        "vision_node": b.vision_node.tolist(),
        "vision_type": list(texts[b.vision_type]),
        "slot_index": b.slot_index.tolist(),
        "qa_index": b.qa_index.tolist(),
        "qa_type": list(texts[b.qa_type]),
        "has_graph": b.has_graph.tolist(),
    }


def main() -> int:
    """Replay, compare, print a summary; non-zero exit on any difference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    stored = [json.loads(line) for line in args.records.open()]
    have = {p.stem for p in (args.sample_dir / "clips").glob("*.npz")}
    stored = [r for r in stored if r["clip_id"] in have]
    by_tick = {(r["clip_id"], r["step"]): r for r in stored}
    clips = sorted({r["clip_id"] for r in stored})
    data = {c: np.load(args.sample_dir / "clips" / f"{c}.npz") for c in clips}
    task = {r["clip_id"]: r["task"] for r in stored}
    episodes = {c: LiveEpisode(c, task[c], PERIOD) for c in clips}
    engine = ReplayEngine(by_tick)
    problems: list[str] = []
    n_steps = {c: len(data[c]["frames"]) for c in clips}
    checked_windows = 0
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for step in range(max(n_steps.values())):
        active = [c for c in clips if step < n_steps[c]]
        for c in active:
            episodes[c].see(data[c]["frames"][step], bool(data[c]["gui_open"][step]))
        due = [c for c in active if episodes[c].due]
        if due:
            engine.order = [(c, step) for c in due]
            tick(lambda inputs: answer_tick(engine, inputs), [episodes[c] for c in due])
        for c in active:  # what System 1 reads at this step, exactly as the agent asks for it
            e = episodes[c]
            assert e.table is not None
            seen[(c, step)] = resolved(e.table, e.graph_ticks(WINDOW))
    # Rows: what the live path computed itself (images, slots, memory) against the stored.
    for c in clips:
        for row in episodes[c].rows:
            old = by_tick[(c, row["step"])]
            keys = ("frame_steps", "slots", "menu", "memory_in", "task")
            problems.extend(f"{c}@{row['step']}: {k} differs" for k in keys if row[k] != old[k])
    # System 1's input: every window the evaluation could form, against training's.
    trained = build([reparse_row(r) for r in stored])
    for c in clips:
        train_ticks = step_ticks(trained, c, n_steps[c], PERIOD)
        for step in range(n_steps[c]):  # the last <= WINDOW steps, as a training window
            start = max(0, step + 1 - WINDOW)
            if seen[(c, step)] != resolved(trained, train_ticks[start : step + 1]):
                problems.append(f"{c}: the window at step {step} differs")
            checked_windows += 1
    problems += engine.problems
    print(json.dumps({
        "clips": len(clips), "ticks": sum(len(e.rows) for e in episodes.values()),
        "windows_checked": checked_windows, "problems": len(problems),
        "first_problems": problems[:10],
    }, indent=1))  # fmt: skip
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
