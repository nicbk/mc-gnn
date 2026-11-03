"""The JSON arm's token vectors, one per node of a JSON view's table (experiment 4).

A JSON view packs each tick's document tokens as the tick's nodes, in order
(``graphs.json_document``, ``tensors.build``). A token's vector is its final
hidden state in Qwen3-Embedding over the whole document
(``text_embedding.Embedder.token_states``), so the same token string has a
different vector in every document: vectors are kept per node row of the
table, ``(N_nodes, DIM)``, in the table's own node order.

- Training: ``e5_graphs`` computes them for the whole table once and stores
  ``node_vectors.npy`` (float16) beside ``graphs.npz`` (``write``).
- Evaluation: each live tick's document is embedded as the tick lands
  (``evaluation.live_graphs``), with the same function and model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from mcgnn.graphs.tensors import GraphTable

TICKS_PER_CALL = 2048  # documents handed to the embedder at once when writing a table


def documents(table: GraphTable, ticks: Sequence[int]) -> list[list[str]]:
    """The token strings of each of ``ticks`` (its nodes' texts, in order; [] for none)."""
    return [[table.texts[i] for i in table.tick(t)["node_text"]] for t in ticks]


def write(
    table: GraphTable,
    token_states: Callable[[Sequence[Sequence[str]]], list[npt.NDArray[np.float32]]],
    out: npt.NDArray[np.float16],
) -> None:
    """Fill ``out`` ``(N_nodes, DIM)`` with every node's vector, ``TICKS_PER_CALL`` ticks at a time.

    ``out`` may be a memory map (``np.lib.format.open_memmap``): a full
    table's vectors (about 17M rows, 35 GB) need not fit in memory.
    """
    if out.shape[0] != len(table.node_text):
        raise ValueError(f"{out.shape[0]} rows for {len(table.node_text)} nodes")
    for first in range(0, len(table.steps), TICKS_PER_CALL):
        ticks = range(first, min(first + TICKS_PER_CALL, len(table.steps)))
        for t, vectors in zip(ticks, token_states(documents(table, ticks)), strict=True):
            start, stop = table.node_ptr[t], table.node_ptr[t + 1]
            if vectors.shape[0] != stop - start:
                raise ValueError(f"tick {t}: {vectors.shape[0]} vectors for {stop - start} nodes")
            out[start:stop] = vectors.astype(np.float16)
