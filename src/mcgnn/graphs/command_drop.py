"""Experiment 6's command dropout: whole ticks' commands removed from training graphs.

Why (user, 2026-11-03): the commands in the training graphs are written from
the next second's footage (``graphs.annotate``, the footage call), so in
training they nearly give the answer, while at evaluation Qwen chooses them
without seeing ahead. Dropping them on half the ticks makes the policy learn to
act from Qwen's beliefs and vision as well (features/proposal-experiments/
index.md, "Experiment 6").

**The rule** (``drop_commands``), for every step whose tick is dropped:

- every command node (``node_kind`` "command": heads and their direction and
  manner arguments, all written by the command call) is removed, with every
  edge that touches it;
- an edge from a belief node into a removed command becomes an edge from that
  belief to the step's action, keeping its edge word (``calls_for``, ``guides``):
  a command's only destination is the action, so the belief keeps its path;
- Qwen's vision links and slot links to a removed node go with it.

Validation and evaluation drop nothing. The draws are made by the trainer, one
per window and tick, from their own generator (``stages.train``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from mcgnn.graphs.tensors import NODE_KINDS

if TYPE_CHECKING:
    from mcgnn.graphs.batch import GraphBatch

COMMAND = NODE_KINDS.index("command")


def drop_commands(batch: GraphBatch, dropped: npt.NDArray[np.bool_]) -> GraphBatch:
    """``batch`` with the command nodes of the graphs in ``dropped`` removed (module docstring).

    Args:
        batch: collated graphs (``graphs.batch.collate``), without structural
            encodings (experiment 5's would no longer fit the graph).
        dropped: ``(G,)`` bool, the steps whose tick's commands are dropped.
    """
    if batch.structure:
        raise ValueError("command dropout cannot keep experiment 5's structural encodings")
    if dropped.shape != (batch.n_graphs,):
        raise ValueError(f"dropped {dropped.shape} does not fit {batch.n_graphs} graphs")
    remove = (batch.qwen_kind == COMMAND) & dropped[batch.qwen_graph]  # (Q,)
    keep = ~remove
    new_id = np.cumsum(keep) - 1  # a kept node's new index

    source, target = batch.qq_index
    both = keep[source] & keep[target]
    to_removed = keep[source] & remove[target]  # belief → dropped command: → the action
    # Every such edge is redirected (user, 2026-11-03): (belief, its step's action, word).
    moved = np.stack(
        [
            new_id[source[to_removed]],
            batch.qwen_graph[source[to_removed]],
            batch.qq_type[to_removed],
        ]
    )
    from_kept = keep[batch.qa_index[0]]
    kept_qa = np.stack([new_id[batch.qa_index[0, from_kept]], batch.qa_index[1, from_kept]])
    vision = keep[batch.vision_node]
    slot = keep[batch.slot_index[1]]
    link_kept = keep[batch.slot_link]
    new_link = np.cumsum(link_kept) - 1

    def ints(values: npt.NDArray) -> npt.NDArray[np.int64]:
        return values.astype(np.int64)

    return replace(
        batch,
        qwen_text=batch.qwen_text[keep],
        qwen_type=batch.qwen_type[keep],
        qwen_kind=batch.qwen_kind[keep],
        qwen_graph=batch.qwen_graph[keep],
        qwen_row=batch.qwen_row[keep],
        qwen_is_task=None if batch.qwen_is_task is None else batch.qwen_is_task[keep],
        qq_index=ints(new_id[batch.qq_index[:, both]]),
        qq_type=batch.qq_type[both],
        qa_index=ints(np.concatenate([kept_qa, moved[:2]], axis=1)),
        qa_type=ints(np.concatenate([batch.qa_type[from_kept], moved[2]])),
        vision_node=ints(new_id[batch.vision_node[vision]]),
        vision_type=batch.vision_type[vision],
        slot_index=ints(np.stack([batch.slot_index[0, slot], new_id[batch.slot_index[1, slot]]])),
        slot_link=ints(new_id[batch.slot_link[link_kept]]),
        slot_patch_link=ints(new_link[batch.slot_patch_link[slot]]),
    )


def dropped_steps(
    starts: npt.NDArray[np.int64], width: int, period: int, drop: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """``(B * width,)`` each step's draw, in (window, step) order, from one draw per tick.

    ``starts``: ``(B,)`` each window's first step in its clip; a clip's ticks are its
    steps ``0, period, …``, so step ``s`` of window ``b`` belongs to tick
    ``(starts[b] + s) // period``. ``drop``: ``(B, n_ticks)`` bool.
    """
    ticks = (starts[:, None] + np.arange(width)[None]) // period  # (B, W)
    return np.take_along_axis(drop, ticks, axis=1).reshape(-1)
