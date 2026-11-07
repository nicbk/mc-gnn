"""Arm 4 (C8): TransformerConv, edges as attention biases.

"Where instead of edge nodes the edges are indeed just biasing attention given the edge type".

PyG's ``TransformerConv`` (Shi et al., IJCAI 2021): each node attends over its
graph neighbours only, and the edge type's learned vector enters the keys and
values (``edge_dim``). One round: ``x + TransformerConv(x)``, LayerNorm, then
``x + MLP(x)``, LayerNorm (the post-norm order of the GPS rounds).

**Candidate edges** (C12, from v6): every inventory, hotbar and held node is joined
to every grid cell, both ways (``graph.candidate_edges``). Without them (v5), 93% of
node pairs were in different components and a move's source and target were
disconnected in 51% of decisions, so only the move head compared them.
"""

from __future__ import annotations

import torch
from torch import nn

from mcgnn.crafting.arms.common import NodeInput
from mcgnn.crafting.graph import N_EDGE_TYPES, Thresholds, batch_edges
from mcgnn.crafting.layout import N_NODES


class TConvArm(nn.Module):
    """Arm 4: TransformerConv rounds with the edge type as edge attribute (module docstring)."""

    def __init__(
        self, d: int, heads: int, layers: int, width: int, th: Thresholds, candidates: bool = False
    ):
        """``d``: token width.

        ``heads``, ``layers``, ``width``: attention heads, rounds and MLP width; ``th``: graph
        thresholds.
        """
        super().__init__()
        from torch_geometric.nn import TransformerConv

        self.th, self.candidates = th, candidates
        self.inp = NodeInput(d)
        self.edge_type = nn.Embedding(N_EDGE_TYPES, d)
        self.convs = nn.ModuleList(
            TransformerConv(d, d // heads, heads=heads, edge_dim=d) for _ in range(layers)
        )
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, d))
            for _ in range(layers)
        )
        self.norm1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))

    def forward(
        self, vectors: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, N_NODES, d)`` final node states and ``(B, d)`` the goal.

        ``vectors``: ``(B, N_NODES, D)``; ``goal``: ``(B, TEXT_DIM)``.
        """
        b = len(vectors)
        x, g = self.inp(vectors, goal)
        x = x.reshape(b * N_NODES, -1)
        graph, ends, typ = batch_edges(vectors, self.th, candidates=self.candidates)
        index = ends + graph[None] * N_NODES
        attr = self.edge_type(typ)
        for conv, m, n1, n2 in zip(self.convs, self.mlps, self.norm1, self.norm2, strict=True):
            x = n1(x + conv(x, index, attr))
            x = n2(x + m(x))
        return x.reshape(b, N_NODES, -1), g
