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

import numpy as np
import torch

from mcgnn.graphs import json_vectors
from mcgnn.graphs.annotate import task_sentence
from mcgnn.graphs.batch import collate
from mcgnn.graphs.live import LiveEpisode, tick
from mcgnn.graphs.prompts import HISTORY_TICKS
from mcgnn.graphs.views import is_json
from mcgnn.qwen_fusion import to_device
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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
        token_states: Callable[[Sequence[Sequence[str]]], list[npt.NDArray[np.float32]]]
        | None = None,
        structure: bool = False,
    ):
        """``answer``: Qwen's tick (module docstring); ``vectors``: the run's text vectors.

        ``view``: the part of each graph the policy reads (``graphs.views``), the
        one it was trained on (``PolicyConfig.graph_view``; the agent checks).

        ``token_states``: a JSON view only (``Embedder.token_states``): each new
        tick's document tokens get their vectors over the document as the tick
        lands, as training's were computed (``graphs.json_vectors``); kept per
        slot, one row per node of the slot's table.

        ``structure``: each tick's table also carries its structural encodings
        (experiment 5; ``graphs.structure``), as the training table did.
        """
        if is_json(view) != (token_states is not None):
            raise ValueError(f"the {view!r} view needs token_states exactly if it is a JSON view")
        self.answer = answer
        self.vectors = vectors
        self.token_states = token_states
        self.structure = structure
        self._node_vectors: dict[int, list[npt.NDArray[np.float16]]] = {}  # per slot, per tick
        self.period = period
        self.history_ticks = history_ticks  # the choose call's history (``LiveEpisode``)
        self.view = view
        self.device = device
        self.episodes: dict[int, LiveEpisode] = {}
        self._texts: dict[int, torch.Tensor] = {}  # per slot: its table's text vectors
        self.calls = 0  # ticks answered (one per due slot)
        self.seconds = 0.0  # wall time inside ``answer``
        self.tick_errors = 0  # ticks kept as invalid after a defect (``LiveEpisode.record``)
        # Experiment 6 (``qwen_fusion.TASK_TEXT_ARMS``): attach each step's task sentence vector
        # to the graphs (its backup task node). Set by the agent from the checkpoint's arm.
        self.task_text = False
        self._task: dict[int, str] = {}  # per slot: the task sentence Qwen is told

    def start(self, slot: int, event_key: str, episode_id: str) -> None:
        """A new episode in ``slot``: Qwen starts from the first memory."""
        self._task[slot] = task_sentence(event_key)
        self.episodes[slot] = LiveEpisode(
            episode_id, self._task[slot], self.period, self.history_ticks,
            view=self.view, structure=self.structure,
        )  # fmt: skip
        self._texts.pop(slot, None)
        self._node_vectors[slot] = []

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
            if self.token_states is not None:  # a JSON view: per-token vectors, no texts
                self._embed_new_ticks(due)
                for slot in due:
                    self._texts[slot] = torch.zeros((0, TEXT_DIM), device=self.device)
            else:
                for slot in due:
                    table = self.episodes[slot].table
                    assert table is not None
                    texts = self.vectors(table.texts)
                    self._texts[slot] = torch.from_numpy(texts).to(self.device)
        return due

    def _embed_new_ticks(self, slots: list[int]) -> None:
        """Each slot's ticks not yet embedded (the one that just landed), in one batch.

        A slot's table is rebuilt from all its rows at every tick, and earlier
        ticks pack the same way each time, so their vectors are kept and only
        the new tick's are computed. Rounded to float16, as training's stored
        vectors are.
        """
        wanted: list[tuple[int, int]] = []  # (slot, tick)
        for slot in slots:
            table = self.episodes[slot].table
            assert table is not None
            done = len(self._node_vectors[slot])
            wanted += [(slot, t) for t in range(done, len(table.steps))]
        docs = [json_vectors.documents(self.episodes[s].table, [t])[0] for s, t in wanted]
        assert self.token_states is not None
        for (slot, _), vectors in zip(wanted, self.token_states(docs), strict=True):
            self._node_vectors[slot].append(vectors.astype(np.float16))

    def graph(self, slot: int, window: int) -> QwenGraph:
        """The graphs of the slot's last ``window`` steps, as a batch of one window."""
        episode = self.episodes[slot]
        ticks = episode.graph_ticks(window)  # (S,)
        assert episode.table is not None
        node_vectors = None
        if self.token_states is not None:  # a JSON view: one row per node of the table
            parts = self._node_vectors[slot]
            rows = np.concatenate(parts) if parts else np.zeros((0, TEXT_DIM), np.float16)
            node_vectors = torch.from_numpy(rows)
        batch = collate(episode.table, ticks[None])
        if self.task_text:  # the same vector as training's (``stages.train.add_task_text``)
            batch.task_text = np.repeat(self.vectors([self._task[slot]]), len(ticks), axis=0)
        return to_device(batch, self._texts[slot], node_vectors)

    def log(self, slot: int) -> dict[str, Any]:
        """The slot's held tick (its row's step) and whether a graph is held, for the step log."""
        episode = self.episodes[slot]
        held = int(episode.graph_ticks(1)[0])
        return {"tick": int(episode.rows[held]["step"]) if held >= 0 else None}
