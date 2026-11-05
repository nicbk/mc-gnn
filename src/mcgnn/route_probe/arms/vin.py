"""A value-iteration network on a top-down grid (Tamar et al. 2016), one cell per column.

The standard planner for grid maps. Each column becomes one cell, holding the
features of its **highest** node, so a bridge column shows its deck and hides
the water under it (the aliasing a top-down grid cannot avoid). A small conv
net turns the cells into ``TERRAIN`` channels of terrain features (Tamar's
reward map, widened: whether a move is possible here depends on the height
*difference* between two cells, which one cost per cell cannot express; the
first version had one channel and was replaced, 2026-11-05); then ``K`` rounds
of ``V ← min over actions of conv3×3([terrain, V])`` (8 action channels;
minimum because these are costs) spread the cost to go from the target, whose
cell is marked in the input. Each node reads its column's value (its state: the
value, the cost map's channels there, and its own features), and each move's
value is read from its two ends (``MoveReadout``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.route_probe.arms import MoveReadout, mlp
from mcgnn.route_probe.observe import N_TYPES, NODE_FEATURES

if TYPE_CHECKING:
    from torch_geometric.data import Batch

ACTIONS = 8
TERRAIN = 8  # terrain-feature channels the value iteration reads


def top_cells(batch: Batch) -> tuple[torch.Tensor, int]:
    """``(G, NODE_FEATURES, W, W)``: each column's highest perceived node, and ``W``.

    Every graph in the batch must have the same width.
    """
    widths = torch.as_tensor(batch.width).flatten().tolist()
    w = int(widths[0])
    if any(int(x) != w for x in widths):
        raise ValueError("a VIN batch needs one map width")
    g = int(batch.num_graphs)
    flat = batch.batch * w * w + batch.cell  # each node's cell, across the batch
    height = batch.x[:, N_TYPES]
    order = torch.argsort(height)  # write low to high: the highest node in a column wins
    grid = torch.zeros(g * w * w, NODE_FEATURES, dtype=batch.x.dtype)
    grid[flat[order]] = batch.x[order]
    return grid.view(g, w, w, NODE_FEATURES).permute(0, 3, 1, 2), w


class GridVIN(nn.Module):
    """The ``vin`` arm (module docstring)."""

    def __init__(self, hidden: int):
        """``hidden``: the conv channels of the cost-map net."""
        super().__init__()
        self.cost_map = nn.Sequential(
            nn.Conv2d(NODE_FEATURES, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, TERRAIN, 1),
        )
        self.q = nn.Conv2d(TERRAIN + 1, ACTIONS, 3, padding=1, bias=False)
        self.node = mlp([1 + NODE_FEATURES, 2 * hidden, 2 * hidden])
        self.readout = MoveReadout(2 * hidden)

    def forward(self, batch: Batch, iterations: int) -> torch.Tensor:
        """``(P,)`` predicted trip cost of every candidate move."""
        grid, w = top_cells(batch)
        terrain = self.cost_map(grid)  # (G, TERRAIN, W, W)
        value = torch.zeros_like(terrain[:, :1])
        for _ in range(iterations):
            value = self.q(torch.cat([terrain, value], 1)).amin(1, keepdim=True)
        per_node = value.flatten()[batch.batch * w * w + batch.cell]  # (N,) its column's value
        h = self.node(torch.cat([per_node[:, None], batch.x], 1))
        return self.readout(h, batch.edge_index, batch.edge_attr)
