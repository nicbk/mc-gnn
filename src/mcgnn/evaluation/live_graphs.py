"""Qwen's graphs for every slot of an evaluation: System 2 live, System 1's graph input (E5).

The evaluation agent (``mcgnn.evaluation.agent.Agent``) serves several
simulators at once, each a *slot*. For an E5 checkpoint (``fusion`` in
``mcgnn.qwen_fusion.QWEN_ARMS``) each slot's episode is a
``graphs.live.LiveEpisode``. Every decision step the agent hands this class
the slots' frames and menu states (``observe``); the slots at a System 2 tick
(steps ``0, period, …``) are answered together, one batch per call kind, and
each slot's graph is then held until its next tick. ``graph`` gives the
policy the graphs of a slot's last steps in the training layout
(``graphs.batch.collate``, ``qwen_fusion.to_device``).

Time stops while Qwen answers: the simulators wait for their next action
(e5-evaluation.md, "Time stops while Qwen thinks"), as E4's watch call did.

``answer`` is Qwen: ``graphs.live.answer_tick`` bound to an engine, or a call
into Qwen's own container. Every tick's rows are kept per episode
(``rows``), in the annotation's format, for the run's ``graphs.jsonl``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import torch

from mcgnn.graphs.annotate import task_sentence
from mcgnn.graphs.batch import collate
from mcgnn.graphs.live import LiveEpisode, tick
from mcgnn.graphs.prompts import HISTORY_TICKS
from mcgnn.qwen_fusion import to_device

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import numpy.typing as npt

    from mcgnn.graphs.live import TickInput
    from mcgnn.graphs.prompts import BeliefAnswer, CommandAnswer
    from mcgnn.qwen_fusion import QwenGraph
    from mcgnn.text_embedding import TextVectors


class LiveGraphs:
    """Each slot's live System 2 and the graphs System 1 reads."""

    def __init__(
        self,
        answer: Callable[[list[TickInput]], list[tuple[BeliefAnswer, CommandAnswer]]],
        vectors: TextVectors,
        period: int,
        device: torch.device,
        history_ticks: int = HISTORY_TICKS,
        view: str = "full",
    ):
        """``answer``: Qwen's tick (module docstring); ``vectors``: the run's text vectors.

        ``view``: the part of each graph the policy reads (``graphs.views``), the
        one it was trained on (``PolicyConfig.graph_view``; the agent checks).
        """
        self.answer = answer
        self.vectors = vectors
        self.period = period
        self.history_ticks = history_ticks  # the choose call's history (``LiveEpisode``)
        self.view = view
        self.device = device
        self.episodes: dict[int, LiveEpisode] = {}
        self._texts: dict[int, torch.Tensor] = {}  # per slot: its table's text vectors
        self.calls = 0  # ticks answered (one per due slot)
        self.seconds = 0.0  # wall time inside ``answer``
        self.tick_errors = 0  # ticks kept as invalid after a defect (``LiveEpisode.record``)

    def start(self, slot: int, event_key: str, episode_id: str) -> None:
        """A new episode in ``slot``: Qwen starts from the first memory."""
        self.episodes[slot] = LiveEpisode(
            episode_id, task_sentence(event_key), self.period, self.history_ticks,
            view=self.view,
        )  # fmt: skip
        self._texts.pop(slot, None)

    def observe(
        self, frames: dict[int, npt.NDArray[np.uint8]], menus: dict[int, bool]
    ) -> list[int]:
        """Store each slot's newest frame; run the tick for the slots at one. Returns those."""
        due = []
        for slot in sorted(frames):
            episode = self.episodes[slot]
            episode.see(frames[slot], menus[slot])
            if episode.due:
                due.append(slot)
        if due:
            started = time.time()
            before = sum(self.episodes[s].errors for s in due)
            tick(self.answer, [self.episodes[s] for s in due])
            self.tick_errors += sum(self.episodes[s].errors for s in due) - before
            self.seconds += time.time() - started
            self.calls += len(due)
            for slot in due:
                table = self.episodes[slot].table
                assert table is not None
                self._texts[slot] = torch.from_numpy(self.vectors(table.texts)).to(self.device)
        return due

    def graph(self, slot: int, window: int) -> QwenGraph:
        """The graphs of the slot's last ``window`` steps, as a batch of one window."""
        episode = self.episodes[slot]
        ticks = episode.graph_ticks(window)  # (S,)
        assert episode.table is not None
        return to_device(collate(episode.table, ticks[None]), self._texts[slot])

    def log(self, slot: int) -> dict[str, Any]:
        """The slot's held tick (its row's step) and whether a graph is held, for the step log."""
        episode = self.episodes[slot]
        held = int(episode.graph_ticks(1)[0])
        return {"tick": int(episode.rows[held]["step"]) if held >= 0 else None}
