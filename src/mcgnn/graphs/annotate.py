"""Annotating recorded clips with System 2 graphs, causally (E5, stages 1-3).

For every System 2 tick of a clip (steps ``0, period, …``), in order:

1. the **belief call** sees exactly the frames the agent's System 2 would see
   at that step (``watch_frame_steps``: the last ``period`` steps' frames,
   evenly sampled, never a later one) and the memory Qwen wrote at the
   clip's previous tick;
2. the **command call in ``choose`` mode**: the commands Qwen would give
   (kept for comparison with what the player did, never trained on);
3. the **command call in ``link`` mode**: the player's actual commands over
   the next second (``mcgnn.graphs.commands.clip_commands``), which Qwen only
   links into its beliefs. This is the training graph's command part.

Causality is a property of the inputs (e4-design.md, "Causality and the
judge"): frames are requested through ``ClipInput.frame_at``, one step at a
time, and the driver refuses to request a frame after the tick's step. A
test drives this with a recording frame source.

Clips are processed in lockstep: tick ``k`` of every clip is one batch per
call kind, so an engine can batch across clips while each clip's memory
chain stays in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.prompts import NO_MEMORY, BeliefAnswer, CommandAnswer
from mcgnn.graphs.slots import Slot, menu_marks

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from mcgnn.graphs.schema import Graph

WATCH_FRAMES = 3  # images per belief call, as the E4 Watcher (mcgnn.system2.WATCH_FRAMES)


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
    (the recordings' ``gui_open``). ``hindsight`` holds the player's commands
    at each tick (``clip_commands`` on the clip's labels).
    """

    clip_id: str
    task: str
    n_steps: int
    frame_at: Callable[[int], npt.NDArray[np.uint8]]
    menu_open: Callable[[int], bool]
    hindsight: cmd.ClipCommands


class Engine(Protocol):
    """A loaded System 2 that answers batches of the two calls (Hugging Face or vLLM)."""

    def beliefs(
        self, images: list[list[npt.NDArray[np.uint8]]], tasks: list[str], memories: list[str]
    ) -> list[BeliefAnswer]:
        """Belief calls, one per clip, in input order."""
        ...

    def commands(
        self, tasks: list[str], beliefs: list[Graph], given: list[list[cmd.Command] | None]
    ) -> list[CommandAnswer]:
        """Command calls (``given`` None chooses, else links), in input order."""
        ...


@dataclass
class TickRecord:
    """Everything one tick of one clip produced (JSON-ready through ``to_json``)."""

    clip_id: str
    step: int
    frame_steps: list[int]
    memory_in: str
    belief: BeliefAnswer
    chosen: CommandAnswer
    hindsight: list[cmd.Command]
    linked: CommandAnswer
    slots: list[Slot]  # numbered on the tick's own (last) frame; empty outside menus

    def to_json(self) -> dict[str, Any]:
        """The stored row: graphs, memory, both command sets, validity and raw answers."""
        chosen, _ = cmd.parse_command_graph(self.chosen.graph)
        return {
            "clip_id": self.clip_id,
            "step": self.step,
            "frame_steps": self.frame_steps,
            "memory_in": self.memory_in,
            "memory_out": self.belief.memory,
            "belief": self.belief.graph.to_json(),
            "belief_valid": self.belief.valid,
            "chosen": self.chosen.graph.to_json(),
            "chosen_valid": self.chosen.valid,
            "chosen_phrases": [c.phrase() for c in chosen],
            "hindsight_phrases": [c.phrase() for c in self.hindsight],
            "linked": self.linked.graph.to_json(),
            "linked_valid": self.linked.valid,
            "slots": [[s.number, s.x, s.y, s.size] for s in self.slots],
            "raw": {
                "belief": self.belief.text,
                "chosen": self.chosen.text,
                "linked": self.linked.text,
            },
        }


def annotate_clips(clips: list[ClipInput], engine: Engine, period: int) -> list[TickRecord]:
    """Annotate every tick of every clip, causally and in lockstep; records in tick order."""
    memories = {c.clip_id: NO_MEMORY for c in clips}
    records: list[TickRecord] = []
    n_ticks = max((c.n_steps + period - 1) // period for c in clips) if clips else 0
    for k in range(n_ticks):
        step = k * period
        active = [c for c in clips if step < c.n_steps]
        frame_steps = [watch_frame_steps(step, period) for _ in active]
        images, slots = [], []
        for clip, steps in zip(active, frame_steps, strict=True):
            if max(steps) > step:  # never a frame after the tick (causality)
                raise AssertionError(f"{clip.clip_id}: frame after step {step} requested")
            # Menu slots numbered on every frame shown (Set-of-Mark, mcgnn.graphs.slots).
            marked = [menu_marks(clip.frame_at(s), clip.menu_open(s)) for s in steps]
            images.append([frame for frame, _ in marked])
            slots.append(marked[-1][1])
        tasks = [c.task for c in active]
        memory_in = [memories[c.clip_id] for c in active]
        beliefs = engine.beliefs(images, tasks, memory_in)
        graphs = [b.graph for b in beliefs]
        chosen = engine.commands(tasks, graphs, [None] * len(active))
        given = [c.hindsight.ticks[k] for c in active]
        linked = engine.commands(tasks, graphs, list(given))
        for i, clip in enumerate(active):
            if clip.hindsight.steps[k] != step:
                raise AssertionError(f"{clip.clip_id}: hindsight tick {k} is not step {step}")
            memories[clip.clip_id] = beliefs[i].memory
            records.append(
                TickRecord(
                    clip.clip_id,
                    step,
                    frame_steps[i],
                    memory_in[i],
                    beliefs[i],
                    chosen[i],
                    given[i],
                    linked[i],
                    slots[i],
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
