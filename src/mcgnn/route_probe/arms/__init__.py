"""The planners compared by the route probe, behind one interface.

Every arm maps a batch of perceived graphs (``route_probe.observe``) to a
predicted **cost to the target for every candidate move**, ``(P,)`` float:
what the whole trip costs if the agent takes that move now (the move's cost
plus the cost to go from where it lands; an impossible move should come out
high). The rollout takes the cheapest move, the same way for every arm, so the
arms differ only in how they compute it. The node arms reason over nodes and
read a move's value from its two ends (``move_readout``):

- ``gnn``: a generic message-passing network, one shared layer applied ``K``
  times along the candidate moves, minimum aggregation (``arms.gnn``).
- ``bellman``: learned move costs, then ``K`` steps of Bellman-Ford through
  them, the whole trained end to end on the node costs (``arms.bellman``); the
  graph network most closely shaped like the algorithm.
- ``costs_dijkstra``: the same move-cost network trained on the true move
  costs (labels from the simulator), then an exact Dijkstra (``arms.bellman``).
- ``transformer``: a transformer over the same nodes with their positions,
  no edges (``arms.transformer``); ``transformer_loop``: one shared layer
  applied ``K`` times, as many rounds as the iterated graph arms.
- ``vin``: a value-iteration network on a top-down grid, one cell per column
  (``arms.vin``).
- ``oracle``: the true costs, a ceiling and a check of the rollout.
"""

from __future__ import annotations

import torch
from torch import nn

ARMS = ("gnn", "bellman", "costs_dijkstra", "transformer", "transformer_loop", "vin", "oracle")


def mlp(sizes: list[int]) -> nn.Sequential:
    """Linear layers of the given sizes with ReLU between them (none after the last)."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MoveReadout(nn.Module):
    """A move's value from its two ends' states and its perceived height difference."""

    def __init__(self, hidden: int):
        """``hidden``: the width of the node states."""
        super().__init__()
        self.net = mlp([2 * hidden + 1, hidden, 1])

    def forward(self, h: torch.Tensor, moves: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        """``(P,)`` predicted trip cost (blocks) for each move ``v → u``."""
        v, u = moves
        return nn.functional.softplus(self.net(torch.cat([h[v], h[u], dy], 1))).squeeze(1) * 10.0


def build(arm: str, hidden: int = 64) -> nn.Module:
    """A fresh model for ``arm`` (``oracle`` has none: see ``rollout``)."""
    from mcgnn.route_probe.arms.bellman import BellmanFord, MoveCosts
    from mcgnn.route_probe.arms.gnn import IteratedGNN
    from mcgnn.route_probe.arms.transformer import LoopedTransformer, NodeTransformer
    from mcgnn.route_probe.arms.vin import GridVIN

    if arm == "gnn":
        return IteratedGNN(hidden)
    if arm == "bellman":
        return BellmanFord(hidden)
    if arm == "costs_dijkstra":
        return MoveCosts(hidden)
    if arm == "transformer":
        return NodeTransformer(hidden)
    if arm == "transformer_loop":
        return LoopedTransformer(hidden)
    if arm == "vin":
        return GridVIN(hidden // 2)
    raise ValueError(f"no model for arm {arm!r}")
