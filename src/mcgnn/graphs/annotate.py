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
3. the **command call by choice** (``choose``): the belief call's frames,
   and what it chose at the clip's last ``prompts.HISTORY_TICKS`` ticks;
   Qwen chooses what to do over the next second, as it will at evaluation.
   Causal; kept to measure test-time commands, never trained on.

The player's commands from the labels (``mcgnn.graphs.commands.clip_commands``)
are given to the footage call as the game's record, and kept on each record
to measure whether Qwen's commands follow them (``mcgnn.graphs.tracking``).
The choose call never sees them. Stage 1 (2026-10-13) showed Qwen cannot
read keys and mouse moves from frames alone, hence the record.

Causality is a property of the inputs (e4-design.md, "Causality and the
judge"): frames are requested through ``ClipInput.frame_at``, and the driver
refuses to give the belief or choose call a frame after the tick's step.
Only the footage call looks ahead, and only up to the next second. A test
drives this with a recording frame source.

Clips are processed in lockstep: tick ``k`` of every clip is one batch per
call kind, so an engine can batch across clips while each clip's memory
chain stays in order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.prompts import HISTORY_TICKS, BeliefAnswer, CommandAnswer, first_memory
from mcgnn.graphs.schema import keep_shown_slots
from mcgnn.graphs.slots import Slot, hud_scale, slot_closeup

if TYPE_CHECKING:
    from collections.abc import Callable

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
    """The images the belief and choose calls see, the slots lettered for them, the GUI scale.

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
        histories: list[list[list[cmd.Command]]] | None = None,
    ) -> list[CommandAnswer]:
        """Command calls in ``mode`` (``prompts.COMMAND_MODES``), one per clip, in input order.

        ``kind`` names the calls in the engine's statistics (default: ``mode``);
        ``records``: per clip, the game's record for the footage call, or None;
        ``histories``: per clip, the commands chosen at its last ticks, oldest
        first, for the choose call (``prompts.history_text``).
        """
        ...


@dataclass
class TickRecord:
    """Everything one tick of one clip produced (JSON-ready through ``to_json``)."""

    clip_id: str
    source: str  # "recorded" or "simulator"
    task: str
    step: int
    frame_steps: list[int]  # the belief and choose calls' frames (≤ step)
    future_steps: list[int]  # the footage call's frames (step … step + period)
    memory_in: str
    history_in: list[list[cmd.Command]]  # the choose call's earlier commands, oldest first
    belief: BeliefAnswer
    written: CommandAnswer  # from footage: the training commands
    chosen: CommandAnswer  # by choice, causally: what evaluation would get
    labels: list[cmd.Command] | None  # what the player did, from the labels (measuring only)
    slots: list[Slot]  # lettered on the tick's own (last causal) frame: the hotbar's or a menu's
    menu: bool  # whether a menu was open at the tick (else the slots are the HUD hotbar's)
    # Footage calls with other frame counts, for comparison only: {frames: answer}.
    compared: dict[int, CommandAnswer] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """The stored row: graphs, memory, the command sets, validity and raw answers."""
        written, _ = cmd.parse_command_graph(self.written.graph)
        chosen, _ = cmd.parse_command_graph(self.chosen.graph)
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
            "history_in": [[c.phrase() for c in tick] for tick in self.history_in],
            "memory_out": self.belief.memory,
            "belief": self.belief.graph.to_json(),
            "belief_valid": self.belief.valid,
            "written": self.written.graph.to_json(),
            "written_valid": self.written.valid,
            "written_phrases": [c.phrase() for c in written],
            "chosen": self.chosen.graph.to_json(),
            "chosen_valid": self.chosen.valid,
            "chosen_phrases": [c.phrase() for c in chosen],
            "labelled": self.labels is not None,
            "label_phrases": [c.phrase() for c in self.labels or []],
            # The same three command sets, structured, for measuring (``mcgnn.graphs.tracking``).
            "commands": {
                "written": [c.to_json() for c in written],
                "chosen": [c.to_json() for c in chosen],
                "labels": [c.to_json() for c in self.labels or []],
            },
            "slots": [[s.label, s.x, s.y, s.size] for s in self.slots],
            "menu": self.menu,
            "raw": {
                "belief": self.belief.text,
                "written": self.written.text,
                "chosen": self.chosen.text,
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


def annotate_clips(
    clips: list[ClipInput],
    engine: Engine,
    period: int,
    compare_frames: tuple[int, ...] = (),
) -> list[TickRecord]:
    """Annotate every tick of every clip, in lockstep; records in tick order.

    ``compare_frames``: extra footage calls with these frame counts, stored
    on each record for comparison only (never the training commands).
    """
    memories = {c.clip_id: first_memory(c.task) for c in clips}
    scales = {c.clip_id: 1.0 for c in clips}  # the hotbar's GUI scale, measured as frames come
    # What the choose call chose at each clip's last ticks, oldest first: chained like memory.
    histories: dict[str, list[list[cmd.Command]]] = {c.clip_id: [] for c in clips}
    records: list[TickRecord] = []
    n_ticks = max((c.n_steps + period - 1) // period for c in clips) if clips else 0
    for k in range(n_ticks):
        step = k * period
        active = [c for c in clips if step < c.n_steps]
        past_steps = [watch_frame_steps(step, period) for _ in active]
        future_steps = [future_frame_steps(step, period, c.n_steps) for c in active]
        past, future, slots, menus = [], [], [], []
        for clip, steps, ahead in zip(active, past_steps, future_steps, strict=True):
            if max(steps) > step:  # the causal calls never see a frame after the tick
                raise AssertionError(f"{clip.clip_id}: frame after step {step} requested")
            # frames, then the lettered close-up (menu or hotbar)
            images, lettered, scales[clip.clip_id] = causal_images(
                clip, steps, scales[clip.clip_id]
            )
            past.append(images)
            slots.append(lettered)
            menus.append(clip.menu_open(steps[-1]))
            future.append([clip.frame_at(s) for s in ahead])  # footage: frames only
        tasks = [c.task for c in active]
        memory_in = [memories[c.clip_id] for c in active]
        beliefs = engine.beliefs(past, tasks, memory_in)
        for belief, lettered in zip(beliefs, slots, strict=True):
            keep_shown_slots(belief.graph, {s.label for s in lettered})
        graphs = [b.graph for b in beliefs]
        # The footage call gets the labels as the game's record (user, 2026-10-13).
        game_records = [c.labels.ticks[k] if c.labels is not None else None for c in active]
        written = engine.commands(tasks, graphs, future, "footage", records=game_records)
        history_in = [list(histories[c.clip_id]) for c in active]
        chosen = engine.commands(tasks, graphs, past, "choose", histories=history_in)
        compared: dict[int, list[CommandAnswer]] = {}
        for n in compare_frames:
            fewer = [
                [c.frame_at(s) for s in future_frame_steps(step, period, c.n_steps, n)]
                for c in active
            ]
            compared[n] = engine.commands(
                tasks, graphs, fewer, "footage", f"footage_{n}", records=game_records
            )
        for i, clip in enumerate(active):
            if clip.labels is not None and clip.labels.steps[k] != step:
                raise AssertionError(f"{clip.clip_id}: label tick {k} is not step {step}")
            # An invalid choice is recorded as nothing chosen: no command was given then.
            choice, _ = cmd.parse_command_graph(chosen[i].graph) if chosen[i].valid else ([], [])
            histories[clip.clip_id] = [*histories[clip.clip_id], choice][-HISTORY_TICKS:]
            new_memory = beliefs[i].memory
            if new_memory is not None:  # no new memory (invalid answer): keep the previous
                memories[clip.clip_id] = new_memory
            records.append(
                TickRecord(
                    clip.clip_id,
                    clip.source,
                    clip.task,
                    step,
                    past_steps[i],
                    future_steps[i],
                    memory_in[i],
                    history_in[i],
                    beliefs[i],
                    written[i],
                    chosen[i],
                    clip.labels.ticks[k] if clip.labels is not None else None,
                    slots[i],
                    menus[i],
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
