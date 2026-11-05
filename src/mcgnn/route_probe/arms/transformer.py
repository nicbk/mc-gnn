"""A transformer over the same nodes, with positions and no edges.

Each node is a token: its perceived features plus Fourier features of its
position relative to the target (``(dx, dz, dy)`` in blocks). From positions
alone a transformer can work out which nodes are neighbours, so it has every
piece of information the graph arms have; what it lacks is the edges as
structure. Four layers of global attention (``NodeTransformer``), or one
shared layer applied ``2 W`` times like the iterated graph arms
(``LoopedTransformer``: the control that separates the edges from the number of
rounds); then each candidate move's value is read
from its two ends' tokens (``MoveReadout``): the moves are the decision to be
scored, so they are named there, but no attention follows them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch

from mcgnn.route_probe.arms import MoveReadout, mlp
from mcgnn.route_probe.observe import NODE_FEATURES

if TYPE_CHECKING:
    from torch_geometric.data import Batch

FREQUENCIES = 8  # per coordinate: periods from 2 to 256 blocks


def fourier(pos: torch.Tensor) -> torch.Tensor:
    """``(N, 3)`` blocks → ``(N, 3 * 2 * FREQUENCIES)`` sines and cosines."""
    scales = 2.0 ** torch.arange(1, FREQUENCIES + 1, dtype=pos.dtype, device=pos.device)
    angle = 2 * math.pi * pos[:, :, None] / scales  # (N, 3, F)
    return torch.cat([angle.sin(), angle.cos()], 2).flatten(1)


class NodeTransformer(nn.Module):
    """The ``transformer`` arm (module docstring)."""

    def __init__(self, hidden: int, layers: int = 4, heads: int = 4):
        """``hidden``: the token width."""
        super().__init__()
        self.encode = mlp([NODE_FEATURES + 6 * FREQUENCIES, hidden, hidden])
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=0.0, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, layers)
        self.readout = MoveReadout(hidden)

    def forward(self, batch: Batch, iterations: int = 0) -> torch.Tensor:
        """``(P,)`` predicted trip cost of every candidate move (``iterations`` is not used)."""
        tokens = self.encode(torch.cat([batch.x, fourier(batch.pos)], 1))
        dense, mask = to_dense_batch(tokens, batch.batch)  # (G, T, hidden), (G, T)
        out = self.layers(dense, src_key_padding_mask=~mask)
        return self.readout(out[mask], batch.edge_index, batch.edge_attr)


class LoopedTransformer(nn.Module):
    """The ``transformer_loop`` arm: one shared attention layer applied ``iterations`` times."""

    def __init__(self, hidden: int, heads: int = 4):
        """``hidden``: the token width."""
        super().__init__()
        self.encode = mlp([NODE_FEATURES + 6 * FREQUENCIES, hidden, hidden])
        # Pre-norm: the first version (post-norm, 2026-11-05) did not train at 24 rounds
        # (final loss 0.42, the untrained level); pre-norm is the usual fix for depth.
        self.layer = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout=0.0, batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.readout = MoveReadout(hidden)

    def forward(self, batch: Batch, iterations: int) -> torch.Tensor:
        """``(P,)`` predicted trip cost of every candidate move, after ``iterations`` rounds."""
        tokens = self.encode(torch.cat([batch.x, fourier(batch.pos)], 1))
        dense, mask = to_dense_batch(tokens, batch.batch)  # (G, T, hidden), (G, T)
        for _ in range(iterations):
            dense = self.layer(dense, src_key_padding_mask=~mask)
        return self.readout(self.norm(dense[mask]), batch.edge_index, batch.edge_attr)
