"""Experiment 1's fabric: GPS rounds over the action token and the 576 patches, no graph.

The proposal's experiment 1 (user, 2026-11-03): another transformer over the
same patches the other fabrics read, with as many parameters, and the same
output, one vector per step, from the token at the CLS position.

- **Tokens:** the action, the base transformer's output at the CLS position
  plus a learned action vector; and the 576 patch outputs, each with its
  screen offset and a learned patch vector (as the other fabrics' patches).
- **Each round:** PyG's ``GPSConv`` with no local conv (``fabrics.layer``), so
  global attention over all 577 tokens and the MLP; every token is updated.
- **Output:** the action token's final state.

It reads no graph: its table is the ``none`` view's, and it is evaluated
without Qwen (``stages.evaluate.NO_QWEN``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.fabrics.layer import BiasedGPSConv
from mcgnn.targets.geometry import offset_features

if TYPE_CHECKING:
    from mcgnn.qwen_fusion import QwenGraph


class PatchFabric(nn.Module):
    """The GPS fabric of experiment 1 (module docstring)."""

    def __init__(self, d: int, heads: int, layers: int, width: int, dropout: float):
        """``width``: each round's MLP hidden units."""
        super().__init__()
        self.action_type = nn.Parameter(torch.zeros(d))
        self.patch_type = nn.Parameter(torch.zeros(d))
        self.offset_proj = nn.Linear(2, d)
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        self.rounds = nn.ModuleList(BiasedGPSConv(d, heads, width, dropout) for _ in range(layers))

    def forward(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph | None = None
    ) -> torch.Tensor:
        """``(G, d)`` the action tokens after the rounds; ``graph`` is not read.

        Args:
            patches: ``(G, 576, d)`` the base transformer's patch outputs.
            summary: ``(G, d)`` its output at the CLS position.
            graph: accepted so every fabric is called alike; the ``none`` view's is empty.
        """
        return self.tokens(patches, summary)[:, 0]

    def tokens(self, patches: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        """``(G, 1 + 576, d)`` every token after the rounds: the action, then the patches.

        Experiment 7's vision stack reads all of them (``fabrics.dual``); ``forward``
        keeps the action's.
        """
        g, n_patch, d = patches.shape
        action = (summary + self.action_type)[:, None]  # (G, 1, d)
        tokens = patches + self.offset_proj(self.offsets)[None] + self.patch_type
        x = torch.cat([action, tokens], 1).reshape(g * (1 + n_patch), d)  # flat, graph by graph
        batch = torch.arange(g, device=x.device).repeat_interleave(1 + n_patch)
        empty = batch.new_zeros(2, 0)
        for gps in self.rounds:
            x = gps(x, empty, batch)
        return x.view(g, 1 + n_patch, d)
