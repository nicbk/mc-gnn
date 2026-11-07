"""Arm 5 (C8): the graph written as a JSON-like document, read by a sequence transformer.

The user (2026-11-06): "construct JSON format for the graph (similar to what
we had for the previous fourth experiment on visuomotor policy learning), and
then train a sequence transformer on this data to then output the next edge
(ordered pair of nodes)".

**The document** (agent's interpretation, awaiting review): experiment 4 wrote
``[source, edge, target]`` triples of named nodes (``graphs.json_document``).
Here a node's content is an image, not words, so the document is a sequence of
three kinds of token rather than text:

    {"nodes": [[NAME_0, ITEM_0], ..., [NAME_46, ITEM_46]],
     "edges": [[NAME_a, TYPE_t, NAME_b], ...]}

- ``NAME_i``: a learned embedding of the slot's name ("grid_0_1", "inv_5"), as
  a document names nodes; it tells slots apart, as names do;
- ``ITEM_i``: the slot's node token (``common.NodeInput``: its DINO vector,
  role and the goal);
- ``TYPE_t``: a learned embedding of the edge type, plus the goal;
- JSON punctuation is left out (it carries nothing a position does not);
- every token gets a learned embedding of its position in the document.

Edges are written in ``graph.batch_edges`` order. A standard transformer
encoder (PyTorch's, post-norm, as the GPS rounds) reads the document; a node's
state is the output at its ``ITEM`` token, and the shared head
(``common.MoveHead``) scores the next edge as an ordered pair of nodes.
"""

from __future__ import annotations

import torch
from torch import nn

from mcgnn.crafting.arms.common import NodeInput
from mcgnn.crafting.graph import N_EDGE_TYPES, Thresholds, batch_edges
from mcgnn.crafting.layout import N_NODES

MAX_TOKENS = 1024  # 94 node tokens + 3 per edge: 49 fixed edges and up to 261 equality edges


class JSONArm(nn.Module):
    """Arm 5: a sequence transformer over the graph written as a document (module docstring)."""

    def __init__(self, d: int, heads: int, layers: int, width: int, th: Thresholds):
        """``d``: token width.

        ``heads``, ``layers``, ``width``: attention heads, layers and MLP width; ``th``: graph
        thresholds.
        """
        super().__init__()
        self.th = th
        self.inp = NodeInput(d)
        self.name = nn.Embedding(N_NODES, d)
        self.edge_type = nn.Embedding(N_EDGE_TYPES, d)
        self.position = nn.Embedding(MAX_TOKENS, d)
        layer = nn.TransformerEncoderLayer(d, heads, width, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(
        self, vectors: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, N_NODES, d)`` states (the item tokens' outputs) and ``(B, d)`` the goal.

        ``vectors``: ``(B, N_NODES, D)``; ``goal``: ``(B, TEXT_DIM)``.
        """
        b, dev = len(vectors), vectors.device
        items, g = self.inp(vectors, goal)  # (B, N, d)
        names = self.name.weight[None].expand(b, -1, -1) + g[:, None]
        node_part = torch.stack([names, items], 2).reshape(b, 2 * N_NODES, -1)
        graph, ends, typ = batch_edges(vectors, self.th)
        counts = torch.bincount(graph, minlength=b)
        e_max = int(counts.max()) if len(graph) else 0
        rank = torch.arange(len(graph), device=dev) - (torch.cumsum(counts, 0) - counts)[graph]
        triples = torch.zeros(b, e_max, 3, items.shape[-1], device=dev)
        triples[graph, rank, 0] = self.name(ends[0]) + g[graph]
        triples[graph, rank, 1] = self.edge_type(typ) + g[graph]
        triples[graph, rank, 2] = self.name(ends[1]) + g[graph]
        doc = torch.cat([node_part, triples.reshape(b, 3 * e_max, -1)], 1)
        if doc.shape[1] > MAX_TOKENS:
            raise ValueError(f"document of {doc.shape[1]} tokens > {MAX_TOKENS}")
        pad = torch.ones(b, doc.shape[1], dtype=torch.bool, device=dev)
        pad[:, : 2 * N_NODES] = False
        pad[:, 2 * N_NODES :] = (
            torch.arange(e_max, device=dev)[None] >= counts[:, None]
        ).repeat_interleave(3, 1)
        doc = doc + self.position.weight[: doc.shape[1]][None]
        out = self.encoder(doc, src_key_padding_mask=pad)
        return out[:, 1 : 2 * N_NODES : 2], g
