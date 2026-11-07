"""Arms 1-3 (C8): GraphGPS over the slot nodes and one token per edge.

Built from the earlier experiments' ``fabrics.layer.BiasedGPSConv`` (PyG's
``GPSConv``, LayerNorm per token, no attention bias here) and their token
layout (``fabrics.tokens.place``): each graph's tokens are its ``N_NODES``
node tokens, then one token per edge (``graph.batch_edges``), whose vector is
a learned embedding of the edge's type plus the goal.

| arm | local conv | slot identifier |
|---|---|---|
| 1 ``gps_plain`` | none | no: "the no-position baseline" |
| 2 ``gps_slot_ids`` | none | yes (``common.NodeInput``) |
| 3 ``gps_gine`` | GINEConv (Hu et al., ICLR 2020) | no |

Without a local conv the edge tokens are in the attention's token set but
nothing joins an edge token to its two nodes, so arm 1 sees which edge types
exist, not who they join. Arm 3's GINEConv passes messages along each edge
token's real ends, as experiment 5's did (``fabrics.graph.GraphFabric._local_edges``):
node → edge token → node, both ways, each direction with a learned vector.
"""

from __future__ import annotations

import torch
from torch import nn

from mcgnn.crafting.arms.common import NodeInput, mlp
from mcgnn.crafting.graph import N_EDGE_TYPES, Thresholds, batch_edges
from mcgnn.crafting.layout import N_NODES
from mcgnn.fabrics.layer import BiasedGPSConv
from mcgnn.fabrics.tokens import place


class GPSArm(nn.Module):
    """Arms 1-3: GraphGPS rounds over node tokens and one token per edge (module docstring)."""

    def __init__(self, d: int, heads: int, layers: int, width: int, th: Thresholds,
                 conv: bool = False, slot_ids: bool = False, dropout: float = 0.0):  # fmt: skip
        """``d``: token width.

        ``heads``, ``layers``, ``width``: attention heads, rounds and MLP width; ``th``: graph
        thresholds; ``conv``: add the GINE local conv (arm 3); ``slot_ids``: arm 2.
        """
        super().__init__()
        self.th, self.conv = th, conv
        self.inp = NodeInput(d, slot_ids)
        self.edge_type = nn.Embedding(N_EDGE_TYPES, d)
        if conv:
            from torch_geometric.nn import GINEConv

            self.direction = nn.Embedding(4, d)
        self.rounds = nn.ModuleList(
            BiasedGPSConv(
                d, heads, width, dropout, GINEConv(mlp(d, d, d), edge_dim=d) if conv else None
            )
            for _ in range(layers)
        )

    def forward(
        self, vectors: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, N_NODES, d)`` final node states and ``(B, d)`` the goal."""
        b = len(vectors)
        nodes, g = self.inp(vectors, goal)
        graph, ends, typ = batch_edges(vectors, self.th)
        node_graph = torch.arange(b, device=vectors.device).repeat_interleave(N_NODES)
        edge_vec = self.edge_type(typ) + g[graph]
        p = place(
            [], nodes.reshape(b * N_NODES, -1), node_graph, [(edge_vec, graph, ends[0], ends[1])], b
        )
        x = p.x
        kwargs, local = {}, x.new_zeros(2, 0, dtype=torch.long)
        if self.conv:
            s, t = p.edge_ends
            e = p.edge_token
            local = torch.cat([torch.stack([s, e]), torch.stack([e, t]),
                               torch.stack([e, s]), torch.stack([t, e])], 1)  # fmt: skip
            kinds = torch.arange(4, device=x.device).repeat_interleave(len(e))
            kwargs = {"edge_attr": self.direction(kinds)}
        for gps in self.rounds:
            x = gps(x, local, p.batch, None, **kwargs)
        idx = p.first[:, None] + torch.arange(N_NODES, device=x.device)[None]
        return x[idx], g
