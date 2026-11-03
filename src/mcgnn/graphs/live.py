"""System 2 in a live episode: the annotation's tick, run as the episode happens (E5 evaluation).

e5-spec.md: one System 2 for annotation and evaluation (same model, prompts,
frame sampling, period, decoding). At evaluation every tick has two calls:

1. the **belief call**, exactly as in the annotation: the last second's
   frames (``annotate.watch_frame_steps``) and a lettered close-up
   (``annotate.causal_images``), with the memory chained over the episode
   (``prompts.first_memory`` at the first tick; an invalid answer keeps the
   previous memory);
2. the **choose call** (``prompts.COMMAND_MODES["choose"]``) on the same
   images, given the belief graph and the commands chosen at the episode's
   last ``prompts.HISTORY_TICKS`` ticks. Training never sees this call: its
   commands came from the footage call, which needs the future.

Each tick becomes a row in the annotation's own format (``TickRecord.to_json``,
the choice in place of the footage commands), and System 1's graphs are
packed from those rows by the training code (``tensors.build``,
``tensors.step_ticks``), so evaluation graphs are assembled, indexed and held
exactly as training graphs.

**Where it runs.** The episode state (frames, memory, history, rows) lives
in the evaluation coordinator; Qwen runs in its own container (vLLM's image
cannot share the simulator's). ``answer_tick`` is the part that runs beside
Qwen; ``encode_inputs`` / ``decode_inputs`` and ``encode_answers`` /
``decode_answers`` carry a tick across that boundary as plain data: frames as
PNG (lossless, so Qwen sees the same pixels), graphs as their stored JSON.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.annotate import ClipInput, TickRecord, causal_images, watch_frame_steps
from mcgnn.graphs.prompts import HISTORY_TICKS, BeliefAnswer, CommandAnswer, first_memory
from mcgnn.graphs.schema import Graph, keep_shown_slots
from mcgnn.graphs.tensors import GraphTable, build, step_ticks

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from mcgnn.graphs.slots import Slot

CHOOSE = "choose"


class Engine(Protocol):
    """The two calls a live tick needs (``graphs.vllm_engine.VllmEngine`` has both)."""

    def beliefs(
        self, images: list[list[npt.NDArray[np.uint8]]], tasks: list[str], memories: list[str]
    ) -> list[BeliefAnswer]:
        """Belief calls, in input order."""
        ...

    def commands(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        mode: str,
        kind: str | None = None,
        records: list[list[cmd.Command] | None] | None = None,
        histories: list[list[list[cmd.Command]]] | None = None,
    ) -> list[CommandAnswer]:
        """Command calls in ``mode``, in input order."""
        ...


@dataclass
class TickInput:
    """What one episode's tick sends to Qwen: nothing in it comes from the model's answer.

    ``images``: the belief call's frames, oldest first, then the lettered
    close-up, each ``(H, W, 3)`` uint8 RGB; ``lettered``: the close-up's slot
    labels; ``history``: per earlier tick (at most ``HISTORY_TICKS``, oldest
    first), the commands chosen then.
    """

    task: str
    memory: str
    images: list[npt.NDArray[np.uint8]]
    lettered: list[str]
    history: list[list[cmd.Command]]


def answer_tick(
    engine: Engine, inputs: list[TickInput]
) -> list[tuple[BeliefAnswer, CommandAnswer]]:
    """Belief, then choose, for every episode at this tick (one batch per call kind).

    Slots a belief names that were not lettered are dropped before the choose
    call sees the graph, as the annotation drops them before the footage call.
    """
    if not inputs:
        return []
    tasks = [i.task for i in inputs]
    images = [i.images for i in inputs]
    beliefs = engine.beliefs(images, tasks, [i.memory for i in inputs])
    for belief, item in zip(beliefs, inputs, strict=True):
        keep_shown_slots(belief.graph, set(item.lettered))
    chosen = engine.commands(
        tasks, [b.graph for b in beliefs], images, CHOOSE, histories=[i.history for i in inputs]
    )
    return list(zip(beliefs, chosen, strict=True))


@dataclass
class LiveEpisode:
    """One episode's System 2 state, fed one frame per decision step.

    ``see`` stores each step's frame and menu state (the simulator's
    ``isGuiOpen``); at steps ``0, period, …`` the caller runs a tick
    (``tick``) before acting. ``rows`` are the episode's ticks in the
    annotation's format; ``table`` packs them for System 1.
    """

    episode_id: str
    task: str  # the task sentence (``annotate.task_sentence``)
    period: int
    # Earlier ticks' choices the choose call is shown (``prompts.HISTORY_TICKS``); 0 shows
    # none, which also drops the history paragraph and its "carry a longer action through"
    # wording from the prompt (the ablation without command history, user, 2026-10-14).
    history_ticks: int = HISTORY_TICKS
    view: str = "full"  # the part of each graph System 1 reads (``graphs.views``), as trained
    structure: bool = False  # pack each tick's structural encodings too (experiment 5)
    memory: str = ""
    scale: float = 1.0  # the hotbar's GUI scale, measured as frames come (as in annotation)
    steps_seen: int = 0
    frames: dict[int, npt.NDArray[np.uint8]] = field(default_factory=dict)
    menus: dict[int, bool] = field(default_factory=dict)
    history: list[list[cmd.Command]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    table: GraphTable | None = None
    errors: int = 0  # ticks kept as invalid after a defect (``record``)

    def __post_init__(self) -> None:
        """Start from the annotation's first memory."""
        if not self.memory:
            self.memory = first_memory(self.task)

    def see(self, frame: npt.NDArray[np.uint8], menu: bool) -> int:
        """Store the frame at the start of the next step; returns that step's index."""
        step = self.steps_seen
        self.frames[step], self.menus[step] = frame, bool(menu)
        for old in [s for s in self.frames if s <= step - self.period]:  # only the last second
            del self.frames[old], self.menus[old]
        self.steps_seen += 1
        return step

    @property
    def due(self) -> bool:
        """Whether the newest step is a System 2 tick (steps ``0, period, …``)."""
        return self.steps_seen > 0 and (self.steps_seen - 1) % self.period == 0

    def _clip(self) -> ClipInput:
        """The episode so far as the annotation's clip input (only the last second's frames)."""
        return ClipInput(
            clip_id=self.episode_id,
            task=self.task,
            n_steps=self.steps_seen,
            frame_at=self.frames.__getitem__,
            menu_open=self.menus.__getitem__,
            labels=None,
            source="simulator",
        )

    def prepare(self) -> tuple[TickInput, list[int], list[Slot], bool, float]:
        """This tick's input, its frame steps, the lettered slots, the menu state, the scale."""
        step = self.steps_seen - 1
        steps = watch_frame_steps(step, self.period)
        images, slots, scale = causal_images(self._clip(), steps, self.scale)
        history = self.history[-self.history_ticks :] if self.history_ticks > 0 else []
        tick = TickInput(self.task, self.memory, images, [s.label for s in slots], history)
        return tick, steps, slots, self.menus[step], scale

    def record(
        self,
        prepared: tuple[TickInput, list[int], list[Slot], bool, float],
        belief: BeliefAnswer,
        chosen: CommandAnswer,
    ) -> dict[str, Any]:
        """Keep the tick's answers: memory, history, the row and the packed table.

        If the answers cannot be stored or assembled (a defect, not an answer
        Qwen got wrong: those are already parsed as invalid), the tick is kept
        as invalid answers, with the error in its row (``"error"``), instead of
        ending every simulator's episode: the evaluation's other slots share
        this process (the arm B evaluation crash, 2026-10-14). ``errors``
        counts them for the run's summary.
        """
        tick, steps, slots, menu, scale = prepared
        try:
            row, commands = self._stored(tick, steps, slots, menu, belief, chosen)
        except Exception as error:  # kept in the row and counted, not hidden
            self.rows = self.rows[: len(self.table.clip_ids) if self.table else 0]
            empty = Graph([], [], [])
            row, commands = self._stored(
                tick, steps, slots, menu,
                BeliefAnswer(empty, None, False, belief.text),
                CommandAnswer(empty, False, chosen.text),
            )  # fmt: skip
            row["error"] = repr(error)
            self.errors += 1
            print("TICK ERROR", self.episode_id, steps[-1], repr(error), flush=True)
            belief = BeliefAnswer(empty, None, False, belief.text)
        self.scale = scale
        if belief.memory is not None:  # an invalid answer keeps the previous memory
            self.memory = belief.memory
        self.history.append(commands)
        return row

    def _stored(
        self,
        tick: TickInput,
        steps: list[int],
        slots: list[Slot],
        menu: bool,
        belief: BeliefAnswer,
        chosen: CommandAnswer,
    ) -> tuple[dict[str, Any], list[cmd.Command]]:
        """Append the tick's row and repack the table; the row and the chosen commands."""
        record = TickRecord(
            self.episode_id, "simulator", self.task, steps[-1], steps, [], tick.memory,
            belief, chosen, None, slots, menu,
        )  # fmt: skip
        row = record.to_json()
        commands = cmd.parse_command_graph(chosen.graph)[0]
        self.rows.append(row)
        self.table = build(self.rows, self.view, self.structure)
        return row, commands

    def graph_ticks(self, window: int) -> npt.NDArray[np.int64]:
        """``(min(window, steps_seen),)`` int64: the table row each of the last steps reads.

        The training rule (``tensors.step_ticks``, invalid beliefs replaced by
        the latest valid one, -1 before any). Call after the step's tick.
        """
        if self.table is None:
            raise RuntimeError(f"{self.episode_id}: no tick yet")
        ticks = step_ticks(self.table, self.episode_id, self.steps_seen, self.period)
        return ticks[-window:]


def no_qwen(inputs: list[TickInput]) -> list[tuple[BeliefAnswer, CommandAnswer]]:
    """The answers of every tick for a policy that reads no Qwen node (experiment 1).

    The ``none`` view (``graphs.views``) packs every training tick with no
    node, so Qwen's answers would be thrown away: no call is made. Each tick
    gets an empty belief graph that keeps the memory, and no commands. The
    answers count as valid, so no tick is logged as a failed one.
    """
    empty = (BeliefAnswer(Graph(), None, True, ""), CommandAnswer(Graph(), True, ""))
    return [empty for _ in inputs]


def tick(
    answer: Callable[[list[TickInput]], list[tuple[BeliefAnswer, CommandAnswer]]],
    episodes: list[LiveEpisode],
) -> list[dict[str, Any]]:
    """Run one System 2 tick for ``episodes`` (all due), in one batch; their new rows."""
    prepared = [e.prepare() for e in episodes]
    answers = answer([p[0] for p in prepared])
    return [
        e.record(p, belief, chosen)
        for e, p, (belief, chosen) in zip(episodes, prepared, answers, strict=True)
    ]


# ---- across the process boundary (coordinator ↔ Qwen's container) -------------------------


def _png(image: npt.NDArray[np.uint8]) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(image).save(out, format="PNG", compress_level=1)
    return out.getvalue()


def _unpng(data: bytes) -> npt.NDArray[np.uint8]:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def encode_inputs(inputs: list[TickInput]) -> list[dict[str, Any]]:
    """Plain data for ``decode_inputs`` (frames as lossless PNG)."""
    return [
        {
            "task": i.task,
            "memory": i.memory,
            "images": [_png(im) for im in i.images],
            "lettered": i.lettered,
            "history": [[c.to_json() for c in chosen] for chosen in i.history],
        }
        for i in inputs
    ]


def decode_inputs(data: list[dict[str, Any]]) -> list[TickInput]:
    """The ``TickInput``s ``encode_inputs`` wrote."""
    return [
        TickInput(
            d["task"],
            d["memory"],
            [_unpng(b) for b in d["images"]],
            list(d["lettered"]),
            [[cmd.Command.from_json(c) for c in chosen] for chosen in d["history"]],
        )
        for d in data
    ]


def encode_answers(answers: list[tuple[BeliefAnswer, CommandAnswer]]) -> list[dict[str, Any]]:
    """Plain data for ``decode_answers``: graphs as stored (``Graph.to_json``)."""
    return [
        {
            "belief": {
                "graph": b.graph.to_json(),
                "memory": b.memory,
                "valid": b.valid,
                "text": b.text,
            },
            "chosen": {"graph": c.graph.to_json(), "valid": c.valid, "text": c.text},
        }
        for b, c in answers
    ]


def decode_answers(data: list[dict[str, Any]]) -> list[tuple[BeliefAnswer, CommandAnswer]]:
    """The answers ``encode_answers`` wrote."""
    return [
        (
            BeliefAnswer(
                Graph.from_json(d["belief"]["graph"]),
                d["belief"]["memory"],
                d["belief"]["valid"],
                d["belief"]["text"],
            ),
            CommandAnswer(
                Graph.from_json(d["chosen"]["graph"]), d["chosen"]["valid"], d["chosen"]["text"]
            ),
        )
        for d in data
    ]


def serve(engine: Engine, data: list[dict[str, Any]]) -> dict[str, Any]:
    """Qwen's side of a tick: decode, ``answer_tick``, encode; with this side's code fingerprint."""
    return {
        "answers": encode_answers(answer_tick(engine, decode_inputs(data))),
        "code": code_fingerprint(),
    }


def code_fingerprint() -> str:
    """A hash of the graph package's source: prompts, parser, schema, assembly, this module.

    Qwen's container and the evaluation coordinator run different images;
    both must hold the same graph code, or the prompts Qwen is given and the
    graphs System 1 reads could silently differ between them.
    """
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]
