"""E5 stages 1-2, GPU half: annotate a sample of clips with Qwen's graphs, and measure the cost.

features/system2-graph/e5-design.md ("Staged generation", "Speed"). Reads the
output of ``mcgnn.stages.graph_sample`` and runs every tick of every clip
through ``mcgnn.graphs.annotate.annotate_clips`` on ``VllmEngine``: the belief
call and the commands Qwen writes from the next second's footage (the
training commands). The evaluation-time choice is not run here (user,
2026-10-13; ``mcgnn.graphs.annotate``).

The summary scores whether the training commands track what the player did
(``mcgnn.graphs.tracking``, against the labels), per action channel.

Then a **throughput check**: the belief and footage prompts, repeated to
``BULK`` requests in one batch, as a full annotation would batch them. The
seconds per call from it project the cost of annotating every training clip.

Writes ``records.jsonl`` (``TickRecord.to_json``, one row per tick) and returns
a summary: validity, problems, sizes, tracking, token counts and truncations.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.annotate import (
    ClipInput,
    annotate_clips,
    causal_images,
    future_frame_steps,
    watch_frame_steps,
)
from mcgnn.graphs.schema import BELIEF_EDGES
from mcgnn.graphs.tracking import channel_scores, continuity

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mcgnn.graphs.vllm_engine import VllmEngine

BULK = 192  # requests per batch in the throughput check
ARGUMENT_EDGES = ("direction_of", "manner_of")  # in a command subgraph; every other edge is a link


# Clips annotated together are one batch per call per tick, and their frames are held in
# memory: chunks are cut by frames, not clips. 12,000 frames (640×360×3 bytes each) are
# about 8.3 GB of the annotation container's 32 GB, and about 500 recorded 4.8 s clips (or
# 80 windows of 30 s): batches large enough for vLLM's throughput (stage 2 at 100 clips:
# belief 0.17 s per call against 0.084 s in batches of 192).
CHUNK_FRAMES = 12_000


def clip_ids(sample_dir: Path) -> list[str]:
    """The sample's clip ids, in its order."""
    return [m["clip_id"] for m in json.loads((sample_dir / "sample.json").read_text())["clips"]]


# A clip longer than this many steps is a 30 s window (GameWAM's clips have 22-24 steps).
LONG_STEPS = 24


def shard_ids(sample_dir: Path, shard: int, n_shards: int) -> list[str]:
    """The clips shard ``shard`` of ``n_shards`` annotates, in the sample's order.

    One shard (``n_shards`` 1) takes every clip. With several, clips longer
    than ``LONG_STEPS`` (the 30 s windows) all go to the last shard and the
    rest are dealt round the others: a chunk advances in lockstep, so a
    window among 4.8 s clips would run its last 25 ticks in a nearly empty
    batch, while windows together keep full batches for all 30 ticks.
    """
    meta = json.loads((sample_dir / "sample.json").read_text())["clips"]
    if n_shards == 1:
        return [m["clip_id"] for m in meta]
    long = [m["clip_id"] for m in meta if int(m["n_steps"]) > LONG_STEPS]
    short = [m["clip_id"] for m in meta if int(m["n_steps"]) <= LONG_STEPS]
    if not long:
        return short[shard::n_shards]
    if shard == n_shards - 1:
        return long
    return short[shard :: n_shards - 1]


def chunks(sample_dir: Path, ids: list[str], max_frames: int = CHUNK_FRAMES) -> list[list[str]]:
    """``ids`` cut, in order, into chunks of at most ``max_frames`` frames (one clip at least)."""
    steps = {
        m["clip_id"]: int(m["n_steps"])
        for m in json.loads((sample_dir / "sample.json").read_text())["clips"]
    }
    out: list[list[str]] = []
    frames = 0
    for cid in ids:
        if not out or frames + steps[cid] > max_frames:
            out.append([])
            frames = 0
        out[-1].append(cid)
        frames += steps[cid]
    return out


def load_clips(sample_dir: Path, only: list[str] | None = None) -> list[ClipInput]:
    """The sample's clips (or those in ``only``) as ``ClipInput``s.

    Each clip's frames are read from ``clips/<clip_id>.npz`` when first asked
    for and kept with the clip, so memory holds only the clips in use.
    """
    meta = json.loads((sample_dir / "sample.json").read_text())["clips"]
    wanted = set(only) if only is not None else None
    clips = []
    for m in meta:
        cid = m["clip_id"]
        if wanted is not None and cid not in wanted:
            continue
        labels = (  # stored under "hindsight" by the sample stage; None for simulator clips
            cmd.ClipCommands(
                list(m["tick_steps"]),
                [
                    [cmd.Command(h, tuple(d), manner) for h, d, manner in tick]
                    for tick in m["hindsight"]
                ],
            )
            if m["hindsight"] is not None
            else None
        )
        stored = _ClipFrames(sample_dir / "clips" / f"{cid}.npz")
        clips.append(
            ClipInput(
                cid,
                m["task"],
                int(m["n_steps"]),
                stored.frame,
                stored.menu_open,
                labels,
                m.get("source", "recorded"),
            )
        )
    return clips


class _ClipFrames:
    """One clip's stored frames ``(n_steps, H, W, 3)`` uint8 and menu flags, read on first use."""

    def __init__(self, path: Path):
        self.path = path
        self.frames: np.ndarray | None = None
        self.gui: np.ndarray | None = None

    def _load(self) -> None:
        if self.frames is None:
            with np.load(self.path) as z:
                self.frames, self.gui = z["frames"], z["gui_open"]

    def frame(self, step: int) -> np.ndarray:
        """The frame starting decision step ``step``."""
        self._load()
        assert self.frames is not None
        return self.frames[step]

    def menu_open(self, step: int) -> bool:
        """Whether a menu is open at ``step``."""
        self._load()
        assert self.gui is not None
        return bool(self.gui[step])


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validity, problems, sizes, and whether Qwen's commands track the player's."""
    n = max(len(rows), 1)
    problems: Counter[str] = Counter()
    for r in rows:
        for p in r["belief"]["problems"] + r["written"]["problems"]:
            problems[p.split(":")[-1].strip()[:60]] += 1
    nodes = [len(r["belief"]["nodes"]) for r in rows]
    links = [sum(e["type"] not in ARGUMENT_EDGES for e in r["written"]["edges"]) for r in rows]
    with_commands = [r for r in rows if r["written_phrases"]]
    linked_any = sum(
        any(e["type"] not in ARGUMENT_EDGES for e in r["written"]["edges"]) for r in with_commands
    )
    return {
        "ticks": len(rows),
        "belief_valid": round(sum(r["belief_valid"] for r in rows) / n, 3),
        "written_valid": round(sum(r["written_valid"] for r in rows) / n, 3),
        "belief_nodes_median": float(np.median(nodes)) if nodes else 0.0,
        "belief_nodes_max": max(nodes, default=0),
        "links_per_tick_mean": round(float(np.mean(links)), 2) if links else 0.0,
        "ticks_with_written_commands_linked": f"{linked_any}/{len(with_commands)}",
        "menu_ticks": sum(bool(r.get("menu")) for r in rows),
        # Slots Qwen named, in a menu or on the hotbar, and those dropped as not shown.
        "slots_named": slots_named(rows),
        "edge_direction": edge_direction(rows),
        "tracking": {kind: tracking(rows, kind) for kind in _command_kinds(rows)},
        "continuity": command_continuity(rows),
        "routing": routing(rows),
        "format": format_checks(rows),
        "by_source": by_source(rows),
        "top_problems": problems.most_common(12),
    }


def slots_named(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Belief nodes on a lettered slot, in menus and outside, and slots dropped as not shown."""
    named = {"menu": 0, "hotbar": 0, "not_shown": 0}
    for r in rows:
        for node in r["belief"]["nodes"]:
            if node.get("slot") is not None:
                named["menu" if r.get("menu") else "hotbar"] += 1
        named["not_shown"] += sum("not shown" in p for p in r["belief"]["problems"])
    return named


def edge_direction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How often Qwen wrote edges against the flow, before the parser reversed them.

    The parser reverses a default-type edge that fits only the other way
    round and a link written from a command into a belief. Their share shows
    whether Qwen follows the direction rule itself (user, 2026-10-13); custom
    edges cannot be checked this way, so this share stands in for them.
    """
    beliefs = [r for r in rows if r["belief_valid"]]
    reversed_belief = sum("reversed" in p for r in beliefs for p in r["belief"]["problems"])
    default = sum(e["type"] in BELIEF_EDGES for r in beliefs for e in r["belief"]["edges"])
    written = [r for r in rows if r["written_valid"]]
    reversed_links = sum("link reversed" in p for r in written for p in r["written"]["problems"])
    links = sum(e["type"] not in ARGUMENT_EDGES for r in written for e in r["written"]["edges"])
    custom = sum(e["type"] not in BELIEF_EDGES for r in beliefs for e in r["belief"]["edges"])
    return {
        "belief_default_edges": default,
        "belief_reversed": reversed_belief,
        "belief_reversed_share": round(reversed_belief / max(default, 1), 3),
        "belief_custom_edges": custom,
        "footage_links": links,
        "footage_links_reversed": reversed_links,
    }


def _command_kinds(rows: list[dict[str, Any]]) -> list[str]:
    """The command sets on the rows: written, and any frame-count comparisons."""
    extra = sorted({k for r in rows for k in r["commands"] if k.startswith("written_")})
    return ["written", *extra]


def by_source(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recorded clips against simulator rollouts of the same task.

    Do training graphs look like evaluation's? The planned stage-1 check
    (e5-design.md, "How each concern is resolved"). Compared per task, only
    for tasks both sources have (sheep with sheep, crafting table with
    crafting table), so a difference is not just a different task mix. Per
    (task, source): ticks, belief validity, graph size, and the shares of
    node types, edge types and footage command heads.
    """
    out: dict[str, Any] = {}
    tasks = sorted({r["task"] for r in rows if r["source"] == "simulator"})
    for task in tasks:
        sources = {}
        for source in ("recorded", "simulator"):
            part = [r for r in rows if r["task"] == task and r["source"] == source]
            if part:
                sources[source] = _graph_profile(part)
        if len(sources) == 2:
            out[task] = sources
    return out


def _graph_profile(part: list[dict[str, Any]]) -> dict[str, Any]:
    """What one set of ticks' graphs look like (see ``by_source``)."""
    valid = [r for r in part if r["belief_valid"]]
    node_types = Counter(n["type"] for r in valid for n in r["belief"]["nodes"])
    edge_types = Counter(e["type"] for r in valid for e in r["belief"]["edges"])

    def shares(counts: Counter[str]) -> dict[str, float]:
        total = max(sum(counts.values()), 1)
        return {k: round(c / total, 3) for k, c in counts.most_common()}

    def heads(kind: str) -> dict[str, float]:
        return shares(Counter(c[0] for r in part for c in r["commands"][kind]))

    sizes = [len(r["belief"]["nodes"]) for r in valid]
    return {
        "ticks": len(part),
        "belief_valid": round(len(valid) / len(part), 3),
        "belief_nodes_median": float(np.median(sizes)) if sizes else 0.0,
        "node_type_share": shares(node_types),
        "edge_type_share": shares(edge_types),
        "written_head_share": heads("written"),
    }


def tracking(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Per-channel balanced accuracy of ``kind`` commands against the labels (valid answers).

    Each channel's ``balanced_accuracy`` against its ``chance``; the full
    table (counts, recall per label) is in ``channels``.
    """

    def commands(r: dict[str, Any], key: str) -> list[cmd.Command]:
        return [cmd.Command.from_json(c) for c in r["commands"][key]]

    pairs = [
        (commands(r, kind), commands(r, "labels"))
        for r in rows
        if r[f"{kind}_valid"] and r["labelled"]
    ]
    scores = channel_scores(pairs)
    return {
        "ticks": len(pairs),
        "balanced_accuracy": {c: s["balanced_accuracy"] for c, s in scores.items()},
        "chance": {c: s["chance"] for c, s in scores.items()},
        "channels": scores,
    }


# Phrases of the belief prompt that a memory about the game would not contain.
PROMPT_PHRASES = ("close-up", "lettered", "screenshots", "I know nothing of what happened")


def format_checks(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Answer-format slips seen in stage 1 (2026-10-13), counted over all belief answers.

    ``slot_nodes``: nodes of Qwen's own type "slot" (a slot written as a node,
    not as an object's ``slot``); ``memory_quotes_prompt``: memories holding
    a phrase of the prompt (``PROMPT_PHRASES``); ``controller_declared``:
    "vision" or "action" listed as Qwen's own nodes (read as the
    controller's); ``edges_lost`` and ``footage_links_lost``: belief edges
    and footage-call edges dropped for an unknown end; ``directions_lost``
    (``directions_lost``).
    """
    beliefs = [r["belief"] for r in rows]
    return {
        "slot_nodes": sum(n["type"] == "slot" for b in beliefs for n in b["nodes"]),
        "memory_quotes_prompt": sum(
            any(p in (r["memory_out"] or "") for p in PROMPT_PHRASES) for r in rows
        ),
        "controller_declared": sum(
            "taken as the controller" in p for b in beliefs for p in b["problems"]
        ),
        "edges_lost": sum("unknown node" in p for b in beliefs for p in b["problems"]),
        "footage_links_lost": sum(
            "unknown node" in p for r in rows for p in r["written"]["problems"]
        ),
        "directions_lost": directions_lost(rows),
        "directions_recorded": sum(bool(c[1]) for r in rows for c in r["commands"]["labels"]),
        "belief_edges": sum(len(b["edges"]) for b in beliefs),
        "footage_links": sum(
            e["type"] not in ARGUMENT_EDGES for r in rows for e in r["written"]["edges"]
        ),
        "kill_targets_on_slots": kill_targets_on_slots(rows),
    }


def kill_targets_on_slots(rows: list[dict[str, Any]]) -> int:
    """Object nodes naming a kill task's target (a mob) and given a slot letter (tracked).

    Slots hold items in the hotbar or a menu; a mob on one gets that slot's
    patches in System 1. The mobs are the targets of the sample's own kill
    tasks ("Kill a sheep." → "sheep"), a measure only (user, 2026-10-13:
    track in stage 2).
    """
    targets = {
        r["task"].removesuffix(".").split()[-1].lower()
        for r in rows
        if r["task"].startswith("Kill")
    }
    return sum(
        n.get("slot") is not None and any(t in n["text"].lower() for t in targets)
        for r in rows
        for n in r["belief"]["nodes"]
    )


def directions_lost(rows: list[dict[str, Any]]) -> int:
    """Recorded commands with directions that the footage call wrote without any (stage 1).

    Per tick, each head the game's record gives with directions ("turn camera
    right") that appears in the footage commands only bare ("turn camera").
    """
    lost = 0
    for r in rows:
        written = r["commands"]["written"]
        for head, directions, _ in r["commands"]["labels"]:
            same = [c for c in written if c[0] == head]
            if directions and same and not any(c[1] for c in same):
                lost += 1
    return lost


def routing(rows: list[dict[str, Any]], width: int = 640, height: int = 360) -> dict[str, Any]:
    """How Qwen routes to the controller's nodes, on System 1's graphs (``assemble``).

    Per tick (valid belief answers, with the training commands): edges from
    ``vision``, Qwen's own edges into ``action``, nodes left to the
    ``readout`` fallback, and slot links; their means, and the share of
    ticks with at least one vision edge. Frames are ``width`` × ``height``.
    """
    from mcgnn.graphs.assemble import assemble
    from mcgnn.graphs.schema import Graph
    from mcgnn.graphs.slots import Slot

    counts: dict[str, list[int]] = {"vision": [], "informs": [], "readout": [], "slots": []}
    for r in rows:
        if not r["belief_valid"]:
            continue
        slots = [Slot(label, x, y, size) for label, x, y, size in r["slots"]]
        g = assemble(Graph.from_json(r["belief"]), Graph.from_json(r["written"]), slots,
                     width, height)  # fmt: skip
        qwen = [t for _, t in g.action if t not in ("controls", "readout")]
        counts["vision"].append(len(g.vision))
        counts["informs"].append(len(qwen))
        counts["readout"].append(sum(t == "readout" for _, t in g.action))
        counts["slots"].append(len(g.slots))
    n = len(counts["vision"])
    return {
        "ticks": n,
        **{f"{k}_mean": round(float(np.mean(v)), 2) if v else 0.0 for k, v in counts.items()},
        "ticks_with_vision": round(sum(v > 0 for v in counts["vision"]) / n, 3) if n else 0.0,
    }


def command_continuity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``tracking.continuity`` of the player's and the footage commands.

    On recorded clips only (the player's labels are the reference), each
    clip's ticks in order; an invalid answer counts as no command.
    """
    clips: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["labelled"]:
            clips.setdefault(r["clip_id"], []).append(r)
    ordered = [sorted(ticks, key=lambda r: r["step"]) for ticks in clips.values()]
    return {
        kind: continuity(
            [[[cmd.Command.from_json(c) for c in r["commands"][kind]] for r in t] for t in ordered]
        )
        for kind in ("labels", "written")
    }


def throughput(engine: VllmEngine, clips: list[ClipInput], period: int) -> None:
    """Belief and footage calls in batches of ``BULK``, as a full annotation would run them.

    Uses the second tick's real inputs (with an empty memory), repeated.
    Updates ``engine.stats`` under ``belief_bulk`` and ``footage_bulk``.
    """
    from mcgnn.graphs import prompts

    step = period
    usable = [c for c in clips if c.n_steps > step]

    reps = -(-BULK // len(usable))
    past = ([causal_images(c, watch_frame_steps(step, period))[0] for c in usable] * reps)[:BULK]
    future = (
        [[c.frame_at(s) for s in future_frame_steps(step, period, c.n_steps)] for c in usable]
        * reps
    )[:BULK]
    tasks = ([c.task for c in usable] * reps)[:BULK]
    beliefs = engine.beliefs(past, tasks, [prompts.first_memory(t) for t in tasks])
    engine.stats["belief_bulk"] = engine.stats.pop("belief")
    records = ([c.labels.ticks[1] if c.labels is not None else None for c in usable] * reps)[:BULK]
    engine.commands(tasks, [b.graph for b in beliefs], future, "footage", records=records)
    engine.stats["footage_bulk"] = engine.stats.pop("footage")


def run(
    sample_dir: Path,
    out_dir: Path,
    engine: VllmEngine,
    period: int,
    compare_frames: tuple[int, ...] = (),
    shard: int = 0,
    n_shards: int = 1,
    max_frames: int = CHUNK_FRAMES,
    paired: bool = False,
    measure_bulk: bool = True,
    commit: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Annotate the sample (or shard ``shard`` of ``n_shards``), then measure throughput.

    Resumable by chunk: each chunk's records are written to
    ``out_dir/chunks/chunk-<i>.jsonl`` and persisted (``commit``) as soon as it
    is done, and a rerun skips chunks already written. A chunk holds whole
    clips, so a clip's memory chain never spans a stop.

    ``paired``: batch each tick's footage calls with the next tick's belief
    calls (``annotate.annotate_clips``). ``measure_bulk``: run the bulk
    throughput measurement afterwards (``throughput``; its rate feeds only
    the cost projection, never the records). Both are opt-in changes under
    test (2026-10-14); the defaults are the run that passed stage 2.

    ``compare_frames``: footage calls with these other frame counts too, for
    comparison (``annotate_clips``). Shards: ``shard_ids``. Returns the summary, with
    the annotation's wall seconds per tick and the share of them the engine
    was generating (``gpu_busy``; the rest is preparation the GPU waited on).
    """
    started = time.time()
    ids = shard_ids(sample_dir, shard, n_shards)
    rows: list[dict[str, Any]] = []
    done, resumed = 0, 0
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    # A chunk's frames are freed before the next is loaded.
    for i, chunk in enumerate(chunks(sample_dir, ids, max_frames)):
        stored = out_dir / "chunks" / f"chunk-{i:04d}.jsonl"
        if stored.exists():  # written by an earlier attempt
            rows += [json.loads(line) for line in stored.read_text().splitlines()]
            resumed += 1
        else:
            clips = load_clips(sample_dir, chunk)
            records = [
                r.to_json() for r in annotate_clips(clips, engine, period, compare_frames, paired)
            ]
            partial = stored.with_suffix(".partial")
            partial.write_text("".join(json.dumps(r) + "\n" for r in records))
            partial.rename(stored)  # complete or absent, never half written
            commit()
            rows += records
        done += len(chunk)
        print("CHUNK", done, "of", len(ids), "clips", flush=True)
    annotate_seconds = time.time() - started
    with (out_dir / "records.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    annotated = engine.stats_dict()
    generating = sum(v["seconds"] for v in annotated.values())
    engine.stats.clear()
    if measure_bulk:
        throughput(engine, load_clips(sample_dir, ids[:BULK]), period)
    return {
        "quality": summarise(rows),
        "calls": annotated,
        "bulk": engine.stats_dict(),
        "annotate_seconds": round(annotate_seconds, 1),
        "chunks_resumed": resumed,
        "seconds_per_tick": round(annotate_seconds / max(len(rows), 1), 4),
        "gpu_busy": round(generating / max(annotate_seconds, 1e-9), 3),
        "seconds": round(time.time() - started, 1),
    }
