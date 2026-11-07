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
| 6 ``gps_gine_offset`` | GINEConv + a per-head attention bias per grid offset (C13) | no |
| 7 ``gps_gine_rwse`` | GINEConv + random-walk return probabilities (RWSE, C13) | no |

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
                 conv: bool = False, slot_ids: bool = False, dropout: float = 0.0,
                 offset_bias: bool = False, rwse: bool = False):  # fmt: skip
        """``d``: token width.

        ``heads``, ``layers``, ``width``: attention heads, rounds and MLP width; ``th``: graph
        thresholds; ``conv``: add the GINE local conv (arm 3); ``slot_ids``: arm 2;
        ``offset_bias``: arm 6; ``rwse``: arm 7.
        """
        super().__init__()
        self.th, self.conv, self.heads = th, conv, heads
        self.offset_bias = nn.Embedding(25, heads) if offset_bias else None
        self.rwse = (
            nn.Sequential(nn.Linear(RW_STEPS, d), nn.ReLU(), nn.Linear(d, d)) if rwse else None
        )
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
        if self.rwse is not None:
            x = x + self.rwse(random_walk_returns(p, b))
        bias = self._offset_bias(p, b) if self.offset_bias is not None else None
        for gps in self.rounds:
            x = gps(x, local, p.batch, bias, **kwargs)
        idx = p.first[:, None] + torch.arange(N_NODES, device=x.device)[None]
        return x[idx], g

    def _offset_bias(self, p, n_graphs: int) -> torch.Tensor:
        """``(G * heads, T_max, T_max)``: arm 6's attention bias between grid cells.

        A learned bias per head for each (row, column) offset between two grid cells (25
        offsets), the same in every round; 0 for every other pair of tokens. Grid cells are
        each graph's tokens 0-8 (``fabrics.tokens.place`` puts nodes first, in layout order).
        """
        t_max = int(p.count.max())
        dense = p.x.new_zeros(n_graphs, t_max, t_max, self.heads)
        dense[:, :9, :9] = self.offset_bias(GRID_OFFSETS.to(p.x.device))[None]
        return dense.permute(0, 3, 1, 2).reshape(n_graphs * self.heads, t_max, t_max)


RW_STEPS = 16


def _grid_offsets() -> torch.Tensor:
    """``(9, 9)`` int64: the index (0-24) of each grid cell pair's (row, column) offset."""
    r, c = torch.arange(9) // 3, torch.arange(9) % 3
    return (r[None] - r[:, None] + 2) * 5 + (c[None] - c[:, None] + 2)


GRID_OFFSETS = _grid_offsets()


def random_walk_returns(p, n_graphs: int) -> torch.Tensor:
    """``(N, RW_STEPS)``: each token's probability of being back after k = 1..RW_STEPS steps.

    Arm 7's RWSE (Dwivedi et al., ICLR 2022), on the token graph GINEConv passes messages on:
    every edge token joined to its two nodes, both ways. A random walk on it alternates nodes
    and edge tokens, so odd steps return with probability 0; the even steps carry the
    information. Computed per batch, densely per graph (a graph has up to ~150 tokens).
    """
    s, t = p.edge_ends
    e = p.edge_token
    first = p.first[p.batch]
    local = torch.arange(len(p.batch), device=p.x.device) - first  # each token's position
    t_max = int(p.count.max())
    adj = p.x.new_zeros(n_graphs, t_max, t_max)
    g = p.batch[e]
    for a, b in ((s, e), (e, t)):
        adj[g, local[a], local[b]] = 1.0
        adj[g, local[b], local[a]] = 1.0
    walk = adj / adj.sum(-1, keepdim=True).clamp(min=1.0)
    power, out = walk, []
    for _ in range(RW_STEPS):
        out.append(torch.diagonal(power, dim1=1, dim2=2))
        power = power @ walk
    returns = torch.stack(out, -1)  # (G, T, RW_STEPS)
    return returns[p.batch, local]
