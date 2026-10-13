"""E5 stages 1-2, GPU half: annotate a sample of clips with Qwen's graphs, and measure the cost.

features/system2-graph/e5-design.md ("Staged generation", "Speed"). Reads the
output of ``mcgnn.stages.graph_sample`` and runs every tick of every clip
through ``mcgnn.graphs.annotate.annotate_clips`` on ``VllmEngine``: the belief
call, Qwen's own choice of commands (for comparison only), and the linking of
the player's actual commands.

Then a **throughput check**: the same belief and link prompts, repeated to
``BULK`` requests in one batch, as a full annotation would batch them. The
seconds per call from it project the cost of annotating every training clip.

Writes ``records.jsonl`` (``TickRecord.to_json``, one row per tick) and returns
a summary: validity, problems, sizes, token counts, truncations and the
projection.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.annotate import ClipInput, annotate_clips, watch_frame_steps

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.graphs.vllm_engine import VllmEngine

BULK = 192  # requests per batch in the throughput check


def load_clips(sample_dir: Path) -> list[ClipInput]:
    """The sample's clips as ``ClipInput``s (frames held in memory)."""
    meta = json.loads((sample_dir / "sample.json").read_text())["clips"]
    with np.load(sample_dir / "sample.npz") as z:
        frames, clip_ids = z["frames"], [str(c) for c in z["clip_ids"]]
        steps, gui = z["steps"], z["gui_open"]
    where = {(c, int(s)): i for i, (c, s) in enumerate(zip(clip_ids, steps, strict=True))}
    clips = []
    for m in meta:
        cid = m["clip_id"]
        hindsight = cmd.ClipCommands(
            list(m["tick_steps"]),
            [
                [cmd.Command(h, tuple(d), manner) for h, d, manner in tick]
                for tick in m["hindsight"]
            ],
        )
        clips.append(
            ClipInput(
                cid,
                m["task"],
                int(m["n_steps"]),
                lambda s, cid=cid: frames[where[(cid, s)]],
                lambda s, cid=cid: bool(gui[where[(cid, s)]]),
                hindsight,
            )
        )
    return clips


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validity, problems and sizes over the stored rows."""
    n = max(len(rows), 1)
    problems: Counter[str] = Counter()
    for r in rows:
        for p in r["belief"]["problems"] + r["linked"]["problems"] + r["chosen"]["problems"]:
            problems[p.split(":")[-1].strip()[:60]] += 1
    nodes = [len(r["belief"]["nodes"]) for r in rows]
    links = [sum(e["type"] in ("serves", "acts_on") for e in r["linked"]["edges"]) for r in rows]
    with_commands = [r for r in rows if r["hindsight_phrases"]]
    linked_any = sum(
        any(e["type"] in ("serves", "acts_on") for e in r["linked"]["edges"]) for r in with_commands
    )
    same = sum(sorted(r["chosen_phrases"]) == sorted(r["hindsight_phrases"]) for r in rows)
    return {
        "ticks": len(rows),
        "belief_valid": round(sum(r["belief_valid"] for r in rows) / n, 3),
        "chosen_valid": round(sum(r["chosen_valid"] for r in rows) / n, 3),
        "linked_valid": round(sum(r["linked_valid"] for r in rows) / n, 3),
        "belief_nodes_median": float(np.median(nodes)) if nodes else 0.0,
        "belief_nodes_max": max(nodes, default=0),
        "links_per_tick_mean": round(float(np.mean(links)), 2) if links else 0.0,
        "ticks_with_commands_linked": f"{linked_any}/{len(with_commands)}",
        "menu_ticks_with_slots": sum(bool(r["slots"]) for r in rows),
        "chosen_equals_hindsight": f"{same}/{len(rows)}",
        "top_problems": problems.most_common(12),
    }


def throughput(engine: VllmEngine, clips: list[ClipInput], period: int) -> None:
    """Belief and link calls in batches of ``BULK``, as a full annotation would run them.

    Uses the second tick's real inputs (with an empty memory), repeated.
    Updates ``engine.stats`` under ``belief_bulk`` and ``link_bulk``.
    """
    from mcgnn.graphs import prompts
    from mcgnn.graphs.slots import menu_marks

    step = period
    usable = [c for c in clips if c.n_steps > step]
    images = [
        [menu_marks(c.frame_at(s), c.menu_open(s))[0] for s in watch_frame_steps(step, period)]
        for c in usable
    ]
    reps = -(-BULK // len(usable))
    imgs = (images * reps)[:BULK]
    tasks = ([c.task for c in usable] * reps)[:BULK]
    beliefs = engine.beliefs(imgs, tasks, [prompts.NO_MEMORY] * len(imgs))
    engine.stats["belief_bulk"] = engine.stats.pop("belief")
    given = ([c.hindsight.ticks[1] for c in usable] * reps)[:BULK]
    engine.commands(tasks, [b.graph for b in beliefs], list(given))
    engine.stats["link_bulk"] = engine.stats.pop("link")


def run(sample_dir: Path, out_dir: Path, engine: VllmEngine, period: int) -> dict[str, Any]:
    """Annotate the sample, then measure bulk throughput; return the summary."""
    started = time.time()
    clips = load_clips(sample_dir)
    records = annotate_clips(clips, engine, period)
    rows = [r.to_json() for r in records]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "records.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    annotated = engine.stats_dict()
    engine.stats.clear()
    throughput(engine, clips, period)
    return {
        "quality": summarise(rows),
        "calls": annotated,
        "bulk": engine.stats_dict(),
        "seconds": round(time.time() - started, 1),
    }
