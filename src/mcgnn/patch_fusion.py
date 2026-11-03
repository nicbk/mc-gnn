"""Experiment 1's module: a transformer over the step's patches alone, with no graph.

The proposal's experiment 1 (features/proposal-experiments/index.md): a pure
System 1, "a fully-connected transformer from the DINOv3 patches directly to
the action head". In the policy (``mcgnn.policy``) this module sits where
every other experiment's graph module sits: after the shared 2-layer
transformer over [summary token, 576 patches] (the router), and before the
causal transformer over steps and the action heads. Its output, one vector
per step, takes the place of the graph module's action node.

Design (user, 2026-11-03): another transformer over the same patches, with
as many parameters as the other experiments' graph modules, so the
comparison is not between unequal capacities.

- **Tokens:** the action token, which starts from the router's summary (as
  every arm's action node does), and the router's 576 patch outputs. As in
  arm A (``qwen_fusion._dense``), each patch also gets its screen-offset
  feature and a learned patch-type vector, and the action token an
  action-type vector.
- **Each round, every token is updated:** full self-attention over all 577
  tokens, then the residual, LayerNorm and feed-forward. The patches are
  updated too, unlike in the graph arms, where they stay fixed sources:
  here they are the only tokens, so they carry the module's capacity.
- **Two token types, as in arm A:** the action token and the patches have
  their own LayerNorms and feed-forwards in each round.
- **The last round updates the action token alone** (it attends to every
  token; the patches are not updated). The action reads the patches only in
  the rounds before, so a last update of the patches would go unread: every
  parameter built is used, as in the proposal's other arms
  (``qwen_fusion.QwenGraphFusion``, ``used_only``).
- **Parameters:** the feed-forward width is set so the module has graph
  transformer B's parameter count (``qwen_fusion.matched_ffn_width``), as
  every matched arm's is.

It reads no graph: its graph table is the ``none`` view's (no Qwen node in
any tick), and it is evaluated without Qwen (``stages.evaluate.NO_QWEN``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.targets.geometry import offset_features

if TYPE_CHECKING:
    from mcgnn.qwen_fusion import QwenGraph

TYPES = ("action", "patch")  # each has its own LayerNorm and feed-forward per round


class PatchTransformer(nn.Module):
    """Rounds of full self-attention over [action token, 576 patches]; the action's output."""

    def __init__(self, d: int, heads: int, layers: int, ffn_width: int):
        """``ffn_width``: the feed-forward hidden width (``qwen_fusion.matched_ffn_width``)."""
        super().__init__()
        # The token types each round updates: the last updates the action alone (docstring).
        self.updated = [("action",) if i == layers - 1 else TYPES for i in range(layers)]
        self.offset_proj = nn.Linear(2, d)
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        self.patch_type = nn.Parameter(torch.zeros(d))
        self.action_type = nn.Parameter(torch.zeros(d))
        self.attns = nn.ModuleList(
            nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)
        )
        self.norms = nn.ModuleList(
            nn.ModuleDict({t: nn.LayerNorm(d) for t in types}) for types in self.updated
        )
        self.ffns = nn.ModuleList(
            nn.ModuleDict(
                {
                    t: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, ffn_width), nn.GELU(), nn.Linear(ffn_width, d)
                    )
                    for t in types
                }
            )
            for types in self.updated
        )

    def forward(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph | None = None
    ) -> torch.Tensor:
        """``(G, d)`` the action token's output, one per step.

        Args:
            patches: ``(G, 576, d)`` the router's patch outputs.
            summary: ``(G, d)`` the router's summary (the action token's start).
            graph: not read. It is accepted so the policy calls every arm the
                same way; the ``none`` view gives every step an empty graph.
        """
        x = {
            "action": (summary + self.action_type)[:, None],  # (G, 1, d)
            "patch": patches
            + self.offset_proj(self.offsets)[None]
            + self.patch_type,  # (G, 576, d)
        }
        for attn, norms, ffns, types in zip(
            self.attns, self.norms, self.ffns, self.updated, strict=True
        ):
            tokens = torch.cat([x["action"], x["patch"]], dim=1)  # (G, 577, d)
            queries = tokens if "patch" in types else x["action"]  # the last round: the action
            out, _ = attn(queries, tokens, tokens, need_weights=False)
            parts = {"action": out[:, :1], "patch": out[:, 1:]}
            for t in types:
                h = norms[t](x[t] + parts[t])
                x[t] = h + ffns[t](h)
        return x["action"][:, 0]
