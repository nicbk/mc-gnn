"""Learned move costs, and the two planners built on them.

``MoveCosts`` predicts each candidate move's cost from what is perceived
around it: the two nodes' features, the perceived height difference, and each
node's neighbourhood (one round of mean aggregation, so a wall seen as a line
of tall blocks is evidence for each of its blocks). It outputs a cost for
moves it thinks possible and a probability that the move is possible.

- ``BellmanFord`` (the ``bellman`` arm) runs ``K`` rounds of Bellman-Ford
  through the predicted costs, ``d_v ← min(d_v, min_u c_vu + d_u)`` with the
  target fixed at 0, and is trained end to end on the true node costs: a
  graph network shaped exactly like the algorithm (algorithmic alignment, Xu
  et al. 2020).
- ``costs_dijkstra`` trains ``MoveCosts`` directly on the true move costs
  (labels the simulator gives), then runs an exact Dijkstra: the classical
  algorithm on perceived inputs (``dijkstra_costs``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SimpleConv

from mcgnn.route_probe.arms import mlp
from mcgnn.route_probe.observe import NODE_FEATURES
from mcgnn.route_probe.worlds import costs_to

if TYPE_CHECKING:
    from torch_geometric.data import Batch

FAR = 1000.0  # a node's starting cost before any route to the target is found


class MoveCosts(nn.Module):
    """Each candidate move's predicted cost and its probability of being possible."""

    def __init__(self, hidden: int):
        """``hidden``: the width of the move MLP."""
        super().__init__()
        self.around = SimpleConv(aggr="mean")
        self.move = mlp([4 * NODE_FEATURES + 1, hidden, hidden, 2])

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """``(P,)`` cost if possible (> 0, blocks) and ``(P,)`` logit of being possible."""
        x, moves = batch.x, batch.edge_index
        near = self.around(x, moves)  # each node's neighbourhood, mean of the features
        v, u = moves
        out = self.move(torch.cat([x[v], near[v], x[u], near[u], batch.edge_attr], 1))
        cost = 1.0 + nn.functional.softplus(out[:, 0])  # every move costs at least one step
        return cost, out[:, 1]

    def expected(self, batch: Batch) -> torch.Tensor:
        """``(P,)`` a differentiable move cost: the cost, plus a penalty when likely impossible."""
        cost, possible = self.forward(batch)
        return cost + 50.0 * torch.sigmoid(-possible)


class BellmanFord(nn.Module):
    """The ``bellman`` arm (module docstring)."""

    def __init__(self, hidden: int):
        """``hidden``: the width of the move-cost MLP."""
        super().__init__()
        self.costs = MoveCosts(hidden)

    def forward(self, batch: Batch, iterations: int) -> torch.Tensor:
        """``(P,)`` each move's cost plus its end's cost to go, after ``iterations`` rounds."""
        c = self.costs.expected(batch)
        v, u = batch.edge_index
        d = torch.full((batch.num_nodes,), FAR, device=c.device)
        d = d.index_fill(0, batch.target_index, 0.0)
        is_target = torch.zeros_like(d, dtype=torch.bool).index_fill(0, batch.target_index, True)
        for _ in range(iterations):
            via = torch.full_like(d, FAR).scatter_reduce(0, v, c + d[u], reduce="amin")
            d = torch.where(is_target, d, torch.minimum(d, via))
        return c + d[u]


def dijkstra_costs(model: MoveCosts, batch: Batch) -> torch.Tensor:
    """``(P,)`` each move's predicted cost plus the exact shortest cost from its end.

    The ``costs_dijkstra`` arm. A move predicted impossible (probability below
    one half) is left out of the search and valued ``FAR``.
    """
    with torch.no_grad():
        cost, possible = model(batch)
    keep = (possible > 0).numpy()
    moves = batch.edge_index.numpy()[:, keep]
    c = cost.numpy()[keep]
    out = np.full(batch.num_nodes, np.inf, dtype=np.float32)
    ptr = batch.ptr.numpy()
    for g, target in enumerate(batch.target_index.tolist()):
        lo, hi = int(ptr[g]), int(ptr[g + 1])
        inside = (moves[0] >= lo) & (moves[0] < hi)
        out[lo:hi] = costs_to(target - lo, hi - lo, moves[:, inside] - lo, c[inside])
    _, u = batch.edge_index.numpy()
    value = np.where(keep, cost.numpy() + np.minimum(out[u], FAR), FAR)
    return torch.from_numpy(value.astype(np.float32))
