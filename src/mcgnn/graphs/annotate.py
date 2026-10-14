"""Annotating recorded clips with System 2 graphs (E5, stages 1-3).

For every System 2 tick of a clip (steps ``0, period, …``), in order:

1. the **belief call** sees exactly the frames the agent's System 2 would see
   at that step (``watch_frame_steps``: the last ``period`` steps' frames,
   evenly sampled, never a later one) and the memory Qwen wrote at the
   clip's previous tick (at the first tick, ``prompts.first_memory``: the
   task, and that the agent has just started). Causal.
2. the **command call from footage** (``footage``): the frames from now
   over the next second (``future_frame_steps``) and, where the clip has
   labels, the game's record of the keys and mouse used over it; Qwen writes
   what the player did, as commands linked into its beliefs. This is the
   training graph's command part (user, 2026-10-13: the facts come from the
   record, the wording and links from Qwen).

The evaluation-time command call (``choose``, with its command history) is
not run here (user, 2026-10-13): replayed on recorded footage it measures
agreement with that player, not the quality of Qwen's commands, and the
history it is shown would hold choices that never happened in the footage.
It is judged in closed-loop rollouts instead.

The player's commands from the labels (``mcgnn.graphs.commands.clip_commands``)
are given to the footage call as the game's record, and kept on each record
to measure whether Qwen's commands follow them (``mcgnn.graphs.tracking``).
Stage 1 (2026-10-13) showed Qwen cannot
read keys and mouse moves from frames alone, hence the record.

Causality is a property of the inputs (e4-design.md, "Causality and the
judge"): frames are requested through ``ClipInput.frame_at``, and the driver
refuses to give the belief call a frame after the tick's step.
Only the footage call looks ahead, and only up to the next second. A test
drives this with a recording frame source.

Clips are processed in lockstep: tick ``k`` of every clip is one batch per
call kind, so an engine can batch across clips while each clip's memory
chain stays in order.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.prompts import BeliefAnswer, CommandAnswer, first_memory
from mcgnn.graphs.schema import keep_shown_slots
from mcgnn.graphs.slots import Slot, hud_scale, slot_closeup

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy.typing as npt

    from mcgnn.graphs.schema import Graph

WATCH_FRAMES = 3  # images per belief call, as the E4 Watcher (mcgnn.system2.WATCH_FRAMES)
# Images per footage call: every stored frame of the next second (one per 0.2 s step, now
# included), so fast moves are less likely to fall between frames. Stage 1 also scores
# 3 frames on the same ticks (``compare_frames``) to show whether the extra frames help.
FOOTAGE_FRAMES = 6


def future_frame_steps(step: int, period: int, n_steps: int, n: int = FOOTAGE_FRAMES) -> list[int]:
    """The steps whose frames the footage call at ``step`` sees, oldest first.

    From now to the end of the next second (steps ``step … step + period``,
    the last being the frame after the period's last action), cut at the
    clip's last step; ``n`` of them evenly spaced, the first always now.
    With ``n = period + 1`` that is every step's frame. Near the clip's end,
    with fewer frames than ``n``, each is shown once (none repeated).
    """
    ahead = list(range(step, min(step + period, n_steps - 1) + 1))
    if len(ahead) <= n:
        return ahead
    idx = np.linspace(0, len(ahead) - 1, n).round().astype(int)
    return [ahead[i] for i in idx]


def causal_images(
    clip: ClipInput, steps: list[int], scale: float = 1.0
) -> tuple[list[npt.NDArray[np.uint8]], list[Slot], float]:
    """The images the belief call sees, the slots lettered for them, and the GUI scale.

    The game frames at ``steps``, unmarked, then a lettered close-up
    (``slots.slot_closeup``): of the menu when one is open at the last step,
    else of the hotbar. The slots are in the last frame's pixels. ``scale``
    is the hotbar's GUI scale measured so far in this clip; it is measured
    again on these frames (``slots.hud_scale``, kept if not found there) and
    returned for the next tick. Only frames at ``steps`` are looked at.
    """
    frames = [clip.frame_at(s) for s in steps]
    menu = clip.menu_open(steps[-1])
    hud = [f for f, s in zip(frames, steps, strict=True) if not clip.menu_open(s)]
    scale = hud_scale(hud, previous=scale)
    view, slots = slot_closeup(frames[-1], menu, scale)
    return [*frames, view], slots, scale


def watch_frame_steps(step: int, period: int, n: int = WATCH_FRAMES) -> list[int]:
    """The steps whose frames a System 2 call at ``step`` sees, oldest first.

    The frames since the previous call (steps ``step - period + 1 … step``,
    from step 0 at the start), ``n`` of them evenly spaced; at the start of
    an episode a frame repeats. The same rule as the agent's watch call
    (``mcgnn.evaluation.agent.Agent._watch``). Never later than ``step``.
    """
    recent = list(range(max(0, step - period + 1), step + 1))
    idx = np.linspace(0, len(recent) - 1, n).round().astype(int)
    return [recent[i] for i in idx]


@dataclass
class ClipInput:
    """One clip to annotate.

    ``frame_at(step)`` returns the ``(H, W, 3)`` uint8 frame at the start of
    decision step ``step``; ``menu_open(step)`` whether a menu is open then
    (the recordings' ``gui_open``). ``labels`` holds the player's commands at
    each tick (``clip_commands`` on the clip's labels): the footage call's
    game record, and the measure's reference; None for a simulator clip,
    which has no action labels. ``source``:
    "recorded" (a training clip) or "simulator" (an evaluation rollout).
    """

    clip_id: str
    task: str
    n_steps: int
    frame_at: Callable[[int], npt.NDArray[np.uint8]]
    menu_open: Callable[[int], bool]
    labels: cmd.ClipCommands | None
    source: str = "recorded"


class Engine(Protocol):
    """A loaded System 2 that answers batches of the two calls (Hugging Face or vLLM)."""

    def beliefs(
        self, images: list[list[npt.NDArray[np.uint8]]], tasks: list[str], memories: list[str]
    ) -> list[BeliefAnswer]:
        """Belief calls, one per clip, in input order."""
        ...

    def commands(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        mode: str,
        kind: str | None = None,
        records: list[list[cmd.Command] | None] | None = None,
    ) -> list[CommandAnswer]:
        """Command calls in ``mode`` (``prompts.COMMAND_MODES``), one per clip, in input order.

        ``kind`` names the calls in the engine's statistics (default: ``mode``);
        ``records``: per clip, the game's record for the footage call, or None.
        """
        ...

    def footage_and_beliefs(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        records: list[list[cmd.Command] | None],
        next_tasks: list[str],
        next_images: list[list[npt.NDArray[np.uint8]]],
        next_memories: list[str],
    ) -> tuple[list[CommandAnswer], list[BeliefAnswer]]:
        """This tick's footage calls and the next tick's belief calls in one batch.

        The same calls as ``commands(tasks, beliefs, images, "footage",
        records=records)`` and ``beliefs(next_images, next_tasks,
        next_memories)``; used only in paired mode.
        """
        ...


@dataclass
class TickRecord:
    """Everything one tick of one clip produced (JSON-ready through ``to_json``)."""

    clip_id: str
    source: str  # "recorded" or "simulator"
    task: str
    step: int
    frame_steps: list[int]  # the belief call's frames (≤ step)
    future_steps: list[int]  # the footage call's frames (step … step + period)
    memory_in: str
    belief: BeliefAnswer
    written: CommandAnswer  # from footage: the training commands
    labels: list[cmd.Command] | None  # what the player did, from the labels (measuring only)
    slots: list[Slot]  # lettered on the tick's own (last causal) frame: the hotbar's or a menu's
    menu: bool  # whether a menu was open at the tick (else the slots are the HUD hotbar's)
    # Footage calls with other frame counts, for comparison only: {frames: answer}.
    compared: dict[int, CommandAnswer] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """The stored row: graphs, memory, the command sets, validity and raw answers."""
        written, _ = cmd.parse_command_graph(self.written.graph)
        compared = {
            f"written_{n}": (answer, cmd.parse_command_graph(answer.graph)[0])
            for n, answer in self.compared.items()
        }
        row = {
            "clip_id": self.clip_id,
            "source": self.source,
            "task": self.task,
            "step": self.step,
            "frame_steps": self.frame_steps,
            "future_steps": self.future_steps,
            "memory_in": self.memory_in,
            "memory_out": self.belief.memory,
            "belief": self.belief.graph.to_json(),
            "belief_valid": self.belief.valid,
            "written": self.written.graph.to_json(),
            "written_valid": self.written.valid,
            "written_phrases": [c.phrase() for c in written],
            "labelled": self.labels is not None,
            "label_phrases": [c.phrase() for c in self.labels or []],
            # The same three command sets, structured, for measuring (``mcgnn.graphs.tracking``).
            "commands": {
                "written": [c.to_json() for c in written],
                "labels": [c.to_json() for c in self.labels or []],
            },
            "slots": [[s.label, s.x, s.y, s.size] for s in self.slots],
            "menu": self.menu,
            "raw": {
                "belief": self.belief.text,
                "written": self.written.text,
            },
        }
        # Each comparison under its own keys, in the same layout as "written".
        for kind, (answer, commands) in compared.items():
            row[kind] = answer.graph.to_json()
            row[f"{kind}_valid"] = answer.valid
            row[f"{kind}_phrases"] = [c.phrase() for c in commands]
            row["commands"][kind] = [c.to_json() for c in commands]
            row["raw"][kind] = answer.text
        return row


@dataclass
class _TickInputs:
    """Everything a tick's calls need that the model does not produce (prepared ahead)."""

    active: list[ClipInput]
    past_steps: list[list[int]]
    future_steps: list[list[int]]
    past: list[list[npt.NDArray[np.uint8]]]  # per clip: the belief call's frames, then close-up
    future: list[list[npt.NDArray[np.uint8]]]  # per clip: the footage call's frames
    slots: list[list[Slot]]
    menus: list[bool]


PREP_WORKERS = 4  # clips prepared in parallel (the annotation container's CPU cores)
PREFETCH_TICKS = 2  # ticks prepared ahead of the one the model is answering


def _prepare_tick(
    clips: list[ClipInput], step: int, period: int, scales: dict[str, float], pool: Any
) -> _TickInputs:
    """A tick's images for every clip still running at ``step``; updates ``scales``.

    Each clip's work (decoding its frames on first use, finding slots,
    drawing the close-up) runs on ``pool``; a clip's scale is only read and
    written by its own task, and ticks are prepared in order, so the
    per-clip chain of hotbar scales is the same as preparing serially.
    """
    active = [c for c in clips if step < c.n_steps]
    past_steps = [watch_frame_steps(step, period) for _ in active]
    future_steps = [future_frame_steps(step, period, c.n_steps) for c in active]

    def one(i: int) -> tuple[list[npt.NDArray[np.uint8]], list[Slot], float, bool, list]:
        clip, steps = active[i], past_steps[i]
        if max(steps) > step:  # the causal calls never see a frame after the tick
            raise AssertionError(f"{clip.clip_id}: frame after step {step} requested")
        # frames, then the lettered close-up (menu or hotbar)
        images, lettered, scale = causal_images(clip, steps, scales[clip.clip_id])
        future = [clip.frame_at(s) for s in future_steps[i]]  # footage: frames only
        return images, lettered, scale, clip.menu_open(steps[-1]), future

    results = list(pool.map(one, range(len(active))))  # in clip order
    for clip, (_, _, scale, _, _) in zip(active, results, strict=True):
        scales[clip.clip_id] = scale
    return _TickInputs(
        active,
        past_steps,
        future_steps,
        [r[0] for r in results],
        [r[4] for r in results],
        [r[1] for r in results],
        [r[3] for r in results],
    )


def _prefetched(
    clips: list[ClipInput], period: int, n_ticks: int
) -> Iterator[tuple[int, _TickInputs]]:
    """``(k, inputs)`` for ticks ``0 … n_ticks - 1``, prepared ``PREFETCH_TICKS`` ahead.

    A background thread prepares the next ticks while the caller has the
    model answer the current one (stage 2: the GPU waited on this CPU work
    about 28% of the time). Inputs depend only on frames, never on the
    model's answers, so preparing ahead changes nothing in them. An
    exception in the thread is raised here, at the tick it belongs to.
    """
    scales = {c.clip_id: 1.0 for c in clips}  # the hotbar's GUI scale, measured as frames come
    ready: queue.Queue[tuple[int, _TickInputs | BaseException]] = queue.Queue(PREFETCH_TICKS)
    stop = threading.Event()

    def produce() -> None:
        with ThreadPoolExecutor(PREP_WORKERS) as pool:
            for k in range(n_ticks):
                if stop.is_set():
                    return
                try:
                    item: _TickInputs | BaseException = _prepare_tick(
                        clips, k * period, period, scales, pool
                    )
                except BaseException as error:  # handed to the consumer, then stop
                    ready.put((k, error))
                    return
                ready.put((k, item))

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        for _ in range(n_ticks):
            k, item = ready.get()
            if isinstance(item, BaseException):
                raise item
            yield k, item
    finally:
        stop.set()
        while thread.is_alive():  # unblock a producer waiting on a full queue
            try:
                ready.get_nowait()
            except queue.Empty:
                thread.join(timeout=0.1)


def annotate_clips(
    clips: list[ClipInput],
    engine: Engine,
    period: int,
    compare_frames: tuple[int, ...] = (),
    paired: bool = False,
) -> list[TickRecord]:
    """Annotate every tick of every clip, in lockstep; records in tick order.

    The images of upcoming ticks are prepared in the background
    (``_prefetched``) while the engine answers the current tick.
    ``compare_frames``: extra footage calls with these frame counts, stored
    on each record for comparison only (never the training commands).

    ``paired`` (off by default; under test, 2026-10-14): each tick's footage
    calls go to the engine in one batch with the next tick's belief calls
    (``Engine.footage_and_beliefs``). The next belief call needs only this
    tick's memory, which the belief call has already given, so every call
    gets exactly the inputs it gets unpaired; only the batches differ.
    """
    if paired:
        if compare_frames:
            raise ValueError("paired calls do not run the comparison footage calls")
        return _annotate_paired(clips, engine, period)
    memories = {c.clip_id: first_memory(c.task) for c in clips}
    records: list[TickRecord] = []
    n_ticks = max((c.n_steps + period - 1) // period for c in clips) if clips else 0
    for k, tick in _prefetched(clips, period, n_ticks):
        step = k * period
        active = tick.active
        tasks = [c.task for c in active]
        memory_in = [memories[c.clip_id] for c in active]
        beliefs = engine.beliefs(tick.past, tasks, memory_in)
        _keep_shown_slots(beliefs, tick)
        graphs = [b.graph for b in beliefs]
        game_records = _game_records(active, k)
        written = engine.commands(tasks, graphs, tick.future, "footage", records=game_records)
        compared: dict[int, list[CommandAnswer]] = {}
        for n in compare_frames:
            fewer = [
                [c.frame_at(s) for s in future_frame_steps(step, period, c.n_steps, n)]
                for c in active
            ]
            compared[n] = engine.commands(
                tasks, graphs, fewer, "footage", f"footage_{n}", records=game_records
            )
        _update_memories(memories, active, beliefs)
        records += _tick_records(k, step, tick, memory_in, beliefs, written, compared)
    return records


def _annotate_paired(clips: list[ClipInput], engine: Engine, period: int) -> list[TickRecord]:
    """``annotate_clips`` with each tick's footage calls batched with the next tick's beliefs."""
    memories = {c.clip_id: first_memory(c.task) for c in clips}
    records: list[TickRecord] = []
    n_ticks = max((c.n_steps + period - 1) // period for c in clips) if clips else 0
    ticks = _prefetched(clips, period, n_ticks)
    current = next(ticks, None)
    if current is None:
        return records
    k, tick = current
    memory_in = [memories[c.clip_id] for c in tick.active]
    beliefs = engine.beliefs(tick.past, [c.task for c in tick.active], memory_in)
    _keep_shown_slots(beliefs, tick)
    while True:
        active = tick.active
        tasks = [c.task for c in active]
        graphs = [b.graph for b in beliefs]
        game_records = _game_records(active, k)
        _update_memories(memories, active, beliefs)  # the next tick's beliefs read them
        following = next(ticks, None)
        if following is None:
            written = engine.commands(tasks, graphs, tick.future, "footage", records=game_records)
        else:
            next_tick = following[1]
            next_memory_in = [memories[c.clip_id] for c in next_tick.active]
            written, next_beliefs = engine.footage_and_beliefs(
                tasks, graphs, tick.future, game_records,
                [c.task for c in next_tick.active], next_tick.past, next_memory_in,
            )  # fmt: skip
            _keep_shown_slots(next_beliefs, next_tick)
        records += _tick_records(k, k * period, tick, memory_in, beliefs, written, {})
        if following is None:
            return records
        k, tick = following
        memory_in, beliefs = next_memory_in, next_beliefs


def _keep_shown_slots(beliefs: list[BeliefAnswer], tick: _TickInputs) -> None:
    """Drop slots a belief names that were not lettered on its clip's close-up."""
    for belief, lettered in zip(beliefs, tick.slots, strict=True):
        keep_shown_slots(belief.graph, {s.label for s in lettered})


def _game_records(active: list[ClipInput], k: int) -> list[list[cmd.Command] | None]:
    """Per clip, the game's record at tick ``k`` for the footage call (None: no labels)."""
    return [c.labels.ticks[k] if c.labels is not None else None for c in active]


def _update_memories(
    memories: dict[str, str], active: list[ClipInput], beliefs: list[BeliefAnswer]
) -> None:
    """Each clip's memory becomes its new one; an invalid answer (no memory) keeps the old."""
    for clip, belief in zip(active, beliefs, strict=True):
        if belief.memory is not None:
            memories[clip.clip_id] = belief.memory


def _tick_records(
    k: int,
    step: int,
    tick: _TickInputs,
    memory_in: list[str],
    beliefs: list[BeliefAnswer],
    written: list[CommandAnswer],
    compared: dict[int, list[CommandAnswer]],
) -> list[TickRecord]:
    """The records of one tick, in clip order."""
    records = []
    for i, clip in enumerate(tick.active):
        if clip.labels is not None and clip.labels.steps[k] != step:
            raise AssertionError(f"{clip.clip_id}: label tick {k} is not step {step}")
        records.append(
            TickRecord(
                clip.clip_id,
                clip.source,
                clip.task,
                step,
                tick.past_steps[i],
                tick.future_steps[i],
                memory_in[i],
                beliefs[i],
                written[i],
                clip.labels.ticks[k] if clip.labels is not None else None,
                tick.slots[i],
                tick.menus[i],
                {n: answers[i] for n, answers in compared.items()},
            )
        )
    return records


def task_sentence(event_key: str) -> str:
    """The task as Qwen is told it, from a GameWAM event key (the benchmark's task name).

    ``kill_entity:sheep`` → "Kill a sheep."; ``mine_block:iron_ore`` → "Mine
    iron ore."; ``craft_item:crafting_table`` → "Make a crafting table.".
    GameWAM records smelted results as ``craft_item`` too (cooked beef, iron
    ingot), so that family says "Make", not "Craft". The training data has only
    these three families (``mcgnn.data.gamewam.EVENT_FAMILIES``).
    """
    family, _, thing = event_key.partition(":")
    words = thing.replace("_", " ")
    article = "an" if words[:1] in tuple("aeiou") else "a"
    sentences = {
        "kill_entity": f"Kill {article} {words}.",
        "mine_block": f"Mine {words}.",
        "craft_item": f"Make {article} {words}.",
    }
    if family not in sentences:
        raise ValueError(f"no task sentence for the event family of {event_key!r}")
    return sentences[family]
