"""A generic message-passing planner: one shared layer applied ``K`` times.

Each node starts from its perceived features. In every round a node takes,
over its candidate moves ``v → u``, the elementwise **minimum** of a message
computed from its own state, the neighbour's state and the move's perceived
height difference, and updates its state from that (a residual MLP with
LayerNorm). The same layer is reused every round, so the number of rounds can
grow with the map (``K = 2 W``: information travels one column per round).
Each move's value is read from its two ends' final states (``MoveReadout``).

Nothing in it is a shortest-path algorithm; only the minimum aggregation and the
shared, repeated layer lean that way (Veličković et al. 2020 found max-type
aggregation best for such tasks).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch_geometric.nn import MessagePassing

from mcgnn.route_probe.arms import MoveReadout, mlp
from mcgnn.route_probe.observe import NODE_FEATURES

if TYPE_CHECKING:
    from torch_geometric.data import Batch


class MinRound(MessagePassing):
    """One round: ``h_v ← LN(h_v + update([h_v, min_u message([h_v, h_u, e_vu])]))``."""

    def __init__(self, hidden: int):
        """``hidden``: the node state width."""
        super().__init__(aggr="min", flow="source_to_target")
        self.message_mlp = mlp([2 * hidden + 1, hidden, hidden])
        self.update_mlp = mlp([2 * hidden, hidden, hidden])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, moves: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        """``h``: ``(N, hidden)``; ``moves``: ``(2, P)`` ``v → u``; ``dy``: ``(P, 1)``."""
        reverse = moves.flip(0)  # messages flow from the move's end u back to its start v
        m = self.propagate(reverse, h=h, dy=dy)
        return self.norm(h + self.update_mlp(torch.cat([h, m], 1)))

    def message(self, h_i: torch.Tensor, h_j: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        """``h_i``: the receiving node (the move's start); ``h_j``: the move's end."""
        return self.message_mlp(torch.cat([h_i, h_j, dy], 1))


class IteratedGNN(nn.Module):
    """The ``gnn`` arm (module docstring)."""

    def __init__(self, hidden: int):
        """``hidden``: the node state width."""
        super().__init__()
        self.encode = mlp([NODE_FEATURES, hidden, hidden])
        self.round = MinRound(hidden)
        self.readout = MoveReadout(hidden)

    def forward(self, batch: Batch, iterations: int) -> torch.Tensor:
        """``(P,)`` predicted trip cost of every candidate move, after ``iterations`` rounds."""
        h = self.encode(batch.x)
        for _ in range(iterations):
            h = self.round(h, batch.edge_index, batch.edge_attr)
        return self.readout(h, batch.edge_index, batch.edge_attr)
