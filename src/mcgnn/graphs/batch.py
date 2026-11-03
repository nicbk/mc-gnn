"""A batch of decision steps' System 1 graphs, as index tensors for message passing.

E5 (features/system2-graph/e5-spec.md, "System 1"). Each decision step of a
training window reads the graph its System 2 tick holds (``tensors.step_ticks``);
``collate`` turns ``G`` such steps into one disjoint union of graphs with
global indices, the layout PyTorch Geometric's convolutions take (and what
``mcgnn.fusion.GraphFusion._edges`` builds for E4's targets):

- **qwen** nodes: every node Qwen wrote, numbered across the batch;
- **patch** nodes: ``G × 576``, patch ``p`` of graph ``g`` is ``g * 576 + p``
  (the router's outputs at that step, supplied by the model);
- **action** nodes: one per graph, numbered ``g``.

A step with no graph (-1) contributes only its patches and action node. The
same tick read by several steps is repeated: steps differ in their patches
and must each have their own copy. Arrays are numpy int64; the trainer
moves them to the device. Text indices refer to ``GraphTable.texts``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from mcgnn.graphs.assemble import PATCHES

if TYPE_CHECKING:
    import torch

    from mcgnn.graphs.tensors import GraphTable

Int = npt.NDArray[np.int64]


@dataclass
class GraphBatch:
    """``G`` graphs (one per decision step). ``Q`` qwen nodes in all.

    - ``qwen_text``, ``qwen_type``, ``qwen_kind`` ``(Q,)``; ``qwen_graph``
      ``(Q,)``: the graph each node belongs to; ``qwen_row`` ``(Q,)``: each
      node's row in the table's node arrays (the JSON arm's vectors are
      stored per row, ``qwen_fusion.to_device``);
    - ``qq_index`` ``(2, E)`` qwen → qwen, ``qq_type`` ``(E,)``;
    - ``vision_node`` ``(V,)``: qwen nodes every patch of their graph feeds
      (``vision_type``); the model expands them to ``V × 576`` patch → qwen
      edges on the device (``vision_edges``), not here, where they would
      be millions of rows per batch;
    - ``slot_index`` ``(2, S)`` patch → qwen (a slot's patches);
    - ``qa_index`` ``(2, A)`` qwen → action, ``qa_type`` ``(A,)``;
    - ``has_graph`` ``(G,)`` bool: the step held a graph;
    - ``qwen_is_task`` ``(Q,)`` bool: the node's type word is "task" (experiment 6
      sends unrouted patches to the task node, ``fabrics.temporal``);
    - ``task_text`` ``(G, TEXT_DIM)`` float32 or None: the vector of each step's
      task sentence, as Qwen is told it (``graphs.annotate.task_sentence``). Set by
      the caller, not by ``collate``, which does not know the task; only
      experiment 6 reads it (its backup task node).

    For the proposal's fabrics (``mcgnn.fabrics``), which read every edge as a token:

    - ``slot_link`` ``(L,)``: the qwen node of each slot link, one per link,
      and ``slot_patch_link`` ``(S,)``: the link each ``slot_index`` column
      belongs to;
    - with a table built with ``structure=True`` (experiment 5), each graph's
      encodings (``graphs.structure``), graph by graph: ``tok_count`` ``(G,)``;
      ``enc_node`` ``(ΣT, ENCODING_DIM)`` and ``enc_graph`` ``(ΣT,)``; per token
      pair, row-major per graph, ``pair_graph``, ``pair_i``, ``pair_j`` (local
      tokens), ``enc_distance``, ``enc_direction`` ``(ΣT²,)`` and ``enc_path``
      ``(ΣT², PATH_EDGES)`` (local tokens, -1 none). A step without a graph
      has the two tokens (action, screen) and their encodings.
    """

    n_graphs: int
    qwen_text: Int
    qwen_type: Int
    qwen_kind: Int
    qwen_graph: Int
    qwen_row: Int
    qq_index: Int
    qq_type: Int
    vision_node: Int
    vision_type: Int
    slot_index: Int
    qa_index: Int
    qa_type: Int
    has_graph: npt.NDArray[np.bool_]
    slot_link: Int
    slot_patch_link: Int
    structure: bool = False
    tok_count: Int | None = None
    enc_node: npt.NDArray[np.float16] | None = None
    enc_graph: Int | None = None
    pair_graph: Int | None = None
    pair_i: Int | None = None
    pair_j: Int | None = None
    enc_distance: npt.NDArray[np.int8] | None = None
    enc_direction: npt.NDArray[np.int8] | None = None
    enc_path: npt.NDArray[np.int16] | None = None
    qwen_is_task: npt.NDArray[np.bool_] | None = None
    task_text: npt.NDArray[np.float32] | None = None


def collate(table: GraphTable, ticks: Int) -> GraphBatch:
    """The graphs of ``ticks`` (any shape, flattened in C order; -1 = no graph)."""
    flat = np.asarray(ticks, dtype=np.int64).reshape(-1)
    parts: dict[str, list[Int]] = {k: [] for k in GraphBatch.__dataclass_fields__}
    offset = 0  # qwen nodes so far
    links = 0  # slot links so far
    for g, t in enumerate(flat.tolist()):
        if table.structure:
            _add_encodings(parts, table, t, g)
        if t < 0:
            continue
        x = table.tick(t)
        n = len(x["node_text"])
        parts["qwen_text"].append(x["node_text"])
        parts["qwen_type"].append(x["node_type"])
        parts["qwen_kind"].append(x["node_kind"])
        parts["qwen_graph"].append(np.full(n, g, dtype=np.int64))
        parts["qwen_row"].append(np.arange(table.node_ptr[t], table.node_ptr[t + 1]))
        edges = x["edges"]
        parts["qq_index"].append(edges[:, :2].T + offset)
        parts["qq_type"].append(edges[:, 2])
        vision = x["vision"]
        parts["vision_node"].append(vision[:, 0] + offset)
        parts["vision_type"].append(vision[:, 1])
        for node, covered in zip(x["slot_node"].tolist(), x["slot_patches"], strict=True):
            parts["slot_index"].append(
                np.stack([covered + g * PATCHES, np.full(len(covered), node + offset)])
            )
            parts["slot_link"].append(np.array([node + offset]))
            parts["slot_patch_link"].append(np.full(len(covered), links))
            links += 1
        action = x["action"]
        parts["qa_index"].append(np.stack([action[:, 0] + offset, np.full(len(action), g)]))
        parts["qa_type"].append(action[:, 1])
        offset += n

    def cat(key: str, rows: int | None = None) -> Int:
        if parts[key]:
            return np.concatenate(parts[key], axis=-1).astype(np.int64)
        return np.zeros((rows, 0) if rows else (0,), dtype=np.int64)

    qwen_type = cat("qwen_type")
    task_word = table.texts.index("task") if "task" in table.texts else -1
    return GraphBatch(
        n_graphs=len(flat),
        qwen_text=cat("qwen_text"),
        qwen_type=qwen_type,
        qwen_kind=cat("qwen_kind"),
        qwen_graph=cat("qwen_graph"),
        qwen_row=cat("qwen_row"),
        qq_index=cat("qq_index", 2),
        qq_type=cat("qq_type"),
        vision_node=cat("vision_node"),
        vision_type=cat("vision_type"),
        slot_index=cat("slot_index", 2),
        qa_index=cat("qa_index", 2),
        qa_type=cat("qa_type"),
        has_graph=flat >= 0,
        slot_link=cat("slot_link"),
        slot_patch_link=cat("slot_patch_link"),
        **(_stacked_encodings(parts) if table.structure else {}),
        qwen_is_task=qwen_type == task_word,
    )


def _add_encodings(parts: dict[str, list[Any]], table: GraphTable, t: int, g: int) -> None:
    """Graph ``g``'s encodings (tick ``t``'s, or an empty step's for -1), appended to ``parts``."""
    if t >= 0:
        node = table.enc_node[table.tok_ptr[t] : table.tok_ptr[t + 1]]
        rows = slice(table.pair_ptr[t], table.pair_ptr[t + 1])
        distance, direction = table.enc_distance[rows], table.enc_direction[rows]
        path = table.enc_path[rows]
    else:
        node, distance, direction, path = _empty_step()
    n = len(node)
    parts["tok_count"].append(np.array([n]))
    parts["enc_node"].append(node)
    parts["enc_graph"].append(np.full(n, g))
    parts["pair_graph"].append(np.full(n * n, g))
    parts["pair_i"].append(np.repeat(np.arange(n), n))
    parts["pair_j"].append(np.tile(np.arange(n), n))
    parts["enc_distance"].append(distance)
    parts["enc_direction"].append(direction)
    parts["enc_path"].append(path)


@cache
def _empty_step() -> tuple[np.ndarray, ...]:
    """The encodings of a step with no graph: the action and the screen, unconnected."""
    from mcgnn.graphs.structure import PATH_EDGES, encode

    enc = encode(0, np.zeros((0, 2), dtype=np.int64))
    return (enc.node.astype(np.float16), enc.distance.reshape(-1), enc.direction.reshape(-1),
            enc.path.reshape(-1, PATH_EDGES))  # fmt: skip


def _stacked_encodings(parts: dict[str, list[Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"structure": True}
    for key in ("tok_count", "enc_graph", "pair_graph", "pair_i", "pair_j"):
        out[key] = np.concatenate(parts[key]).astype(np.int64)
    for key in ("enc_node", "enc_distance", "enc_direction", "enc_path"):
        out[key] = np.concatenate(parts[key])
    return out


def vision_edges(
    vision_node: torch.Tensor, qwen_graph: torch.Tensor, patches: int = PATCHES
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(2, V × patches)`` patch → qwen edges, and each edge's row in ``vision_node``.

    Built on ``vision_node``'s device (the trainer's GPU), so the millions of
    rows never cross from the CPU. Patch ``p`` of graph ``g`` is ``g * patches + p``.
    """
    import torch

    count = len(vision_node)
    p = torch.arange(patches, device=vision_node.device)
    source = (qwen_graph[vision_node][:, None] * patches + p).reshape(-1)  # (V × patches,)
    target = vision_node.repeat_interleave(patches)
    which = torch.arange(count, device=vision_node.device).repeat_interleave(patches)
    return torch.stack([source, target]), which
