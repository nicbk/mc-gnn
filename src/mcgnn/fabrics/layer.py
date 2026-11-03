"""One round of every proposal fabric: PyTorch Geometric's GPSConv, then a read of the patches.

**``GPSConv``** (Rampášek et al., NeurIPS 2022; ``torch_geometric.nn.GPSConv``)
updates a graph's tokens in three parts:

1. a local message-passing conv along the graph's edges, with residual and
   norm, when the fabric has one (experiment 5's ``GINEConv``; none otherwise);
2. global multi-head attention over all of a graph's tokens, with residual
   and norm;
3. their sum, then an MLP with residual and norm.

``BiasedGPSConv`` is PyG 2.8.0's ``GPSConv.forward`` with one addition: a
per-head bias added to the attention scores before the softmax (Graphormer,
Ying et al., NeurIPS 2021), which GPSConv's attention does not accept.
Without a bias it computes what GPSConv computes. Three settings differ from
GPSConv's defaults, for every fabric alike:

- **LayerNorm per token** (PyG's ``LayerNorm`` in ``mode="node"``): GPSConv's
  default batch norm would mix the statistics of a batch's steps, and PyG's
  ``layer_norm`` default (``mode="graph"``) normalises over a whole graph;
- **the MLP's width** is set by ``fabrics.build_fabric`` so every fabric has the
  same parameter count (GPSConv fixes it at twice the width): the MLP is
  replaced by the same layers, ReLU and dropout, wider;
- **no local conv, no local norm**: GPSConv builds the local conv's norm even
  without a conv, a parameter nothing would use.

**``PatchReader``**: the graph tokens read the step's 576 patches by
cross-attention (pre-norm, residual), with an optional per-head bias. The
patches are memory: read, never updated. GPSConv has no cross-attention, so
this is PyTorch's own ``MultiheadAttention``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GPSConv
from torch_geometric.utils import to_dense_batch

if TYPE_CHECKING:
    from collections.abc import Callable


def _mlp(d: int, width: int, dropout: float) -> nn.Sequential:
    """GPSConv's MLP (Linear, ReLU, Dropout, Linear, Dropout) at ``width`` hidden units."""
    return nn.Sequential(
        nn.Linear(d, width),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(width, d),
        nn.Dropout(dropout),
    )


class BiasedGPSConv(GPSConv):
    """``GPSConv`` with an optional per-head attention bias (module docstring)."""

    def __init__(
        self, d: int, heads: int, width: int, dropout: float, conv: nn.Module | None = None
    ):
        """``width``: the MLP's hidden units; ``conv``: the local conv, if any."""
        super().__init__(
            d, conv, heads=heads, dropout=dropout, norm="layer_norm",
            norm_kwargs={"mode": "node"}, attn_kwargs={"dropout": dropout},
        )  # fmt: skip
        self.mlp = _mlp(d, width, dropout)
        if conv is None:
            self.norm1 = None  # the local conv's norm, which GPSConv builds even without one

    def forward(  # PyG 2.8.0's GPSConv.forward, with ``attn_bias`` (module docstring)
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """One round over flat tokens ``x`` ``(N, d)``, sorted by ``batch`` ``(N,)``.

        ``attn_bias`` ``(G * heads, T_max, T_max)`` is added to the attention
        scores (``T_max``: the largest graph); ``kwargs`` go to the local conv
        (``edge_attr``).
        """
        hs = []
        if self.conv is not None:  # local message passing
            h = self.conv(x, edge_index, **kwargs)
            h = F.dropout(h, p=self.dropout, training=self.training)
            hs.append(self._norm(self.norm1, h + x, batch))
        h, mask = to_dense_batch(x, batch)  # (G, T_max, d)
        padding: torch.Tensor = ~mask
        if attn_bias is not None:  # both masks additive floats, as the attention wants them
            padding = torch.zeros_like(mask, dtype=attn_bias.dtype).masked_fill(
                ~mask, float("-inf")
            )
        h, _ = self.attn(
            h, h, h, key_padding_mask=padding, attn_mask=attn_bias, need_weights=False
        )  # global attention over each graph's tokens
        h = F.dropout(h[mask], p=self.dropout, training=self.training)
        hs.append(self._norm(self.norm2, h + x, batch))
        out = sum(hs)
        return self._norm(self.norm3, out + self.mlp(out), batch)

    def _norm(self, norm: Callable[..., torch.Tensor] | None, h: torch.Tensor, batch: torch.Tensor):
        if norm is None:
            return h
        return norm(h, batch=batch) if self.norm_with_batch else norm(h)


class PatchReader(nn.Module):
    """The graph tokens read the step's patches: ``x + Dropout(Attention(LN(x), patches))``."""

    def __init__(self, d: int, heads: int, dropout: float):
        """Pre-norm cross-attention, PyTorch's ``MultiheadAttention``."""
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, batch: torch.Tensor, patches: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:  # fmt: skip
        """``(N, d)``: flat tokens ``x`` after reading ``patches`` ``(G, 576, d)``.

        ``bias``: ``(G * heads, T_max, 576)`` added to the attention scores.
        """
        h, mask = to_dense_batch(x, batch)  # (G, T_max, d)
        out, _ = self.attn(self.norm(h), patches, patches, attn_mask=bias, need_weights=False)
        return x + self.dropout(out[mask])
