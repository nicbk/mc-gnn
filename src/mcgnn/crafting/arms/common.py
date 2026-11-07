"""What every arm shares: the node inputs, the goal, and the move-edge head.

**Node input** (``NodeInput``): ``Linear(DINO vector) + role embedding + goal``,
``d`` wide. The goal is the task text's Qwen3-Embedding vector, projected and
added to every token (C7: one way, the goal reaches every node and nothing
reaches back). Arm 2 concatenates a one-hot slot identifier to the DINO
vector before the projection (C8: "concatenate a separate slot identifier to
each input feature").

**Head** (``MoveHead``), the same for every arm, from the encoder's final node
states ``h`` ``(B, N_NODES, d)``:

- a source score per node, plus a stop score from the mean node state, each
  with the goal: ``(B, N_NODES + 1)``, the last column stop;
- a target score per real slot given the source: ``(B, N_SLOTS)``, from
  ``[h_source, h_target, goal]``.

The loss (``MoveHead.loss``) is cross-entropy on the source (or stop), plus
cross-entropy on the target given the true source when it is not stop.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mcgnn.crafting.layout import N_NODES, N_SLOTS, ROLE_NAMES, ROLES
from mcgnn.text_embedding import DIM as TEXT_DIM

VISION_DIM = 1024
STOP_COLUMN = N_NODES  # the source logits' last column


def mlp(i: int, width: int, o: int) -> nn.Sequential:
    """Linear(``i`` to ``width``), ReLU, Linear(``width`` to ``o``)."""
    return nn.Sequential(nn.Linear(i, width), nn.ReLU(), nn.Linear(width, o))


class NodeInput(nn.Module):
    """``(B, N_NODES, VISION_DIM)`` vectors and ``(B, TEXT_DIM)`` goals → node tokens and goal."""

    def __init__(self, d: int, slot_ids: bool = False):
        """``d``: token width.

        ``slot_ids``: concatenate a one-hot slot identifier to each vector.
        """
        super().__init__()
        self.slot_ids = slot_ids
        self.vision = nn.Linear(VISION_DIM + (N_NODES if slot_ids else 0), d)
        self.role = nn.Embedding(len(ROLE_NAMES), d)
        self.goal = nn.Linear(TEXT_DIM, d)
        self.register_buffer("roles", torch.as_tensor(ROLES), persistent=False)

    def forward(
        self, vectors: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, N_NODES, d)`` node tokens (goal added) and ``(B, d)`` the projected goal."""
        if self.slot_ids:
            ids = torch.eye(N_NODES, device=vectors.device).expand(len(vectors), -1, -1)
            vectors = torch.cat([vectors, ids], -1)
        g = self.goal(goal)
        return self.vision(vectors) + self.role(self.roles)[None] + g[:, None], g


class MoveHead(nn.Module):
    """Source and target scores over the encoder's node states (module docstring)."""

    def __init__(self, d: int):
        """``d``: node-state width."""
        super().__init__()
        self.source = mlp(2 * d, d, 1)
        self.stop = mlp(2 * d, d, 1)
        self.target = mlp(3 * d, d, 1)

    def source_logits(self, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """``(B, N_NODES + 1)``: every node as the source, then stop."""
        gn = g[:, None].expand(-1, h.shape[1], -1)
        node = self.source(torch.cat([h, gn], -1)).squeeze(-1)
        stop = self.stop(torch.cat([h.mean(1), g], -1))
        return torch.cat([node, stop], 1)

    def target_logits(self, h: torch.Tensor, g: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """``(B, N_SLOTS)``: every real slot as the target of ``source`` ``(B,)`` (not stop)."""
        hs = h[torch.arange(len(h)), source][:, None].expand(-1, N_SLOTS, -1)
        gn = g[:, None].expand(-1, N_SLOTS, -1)
        return self.target(torch.cat([hs, h[:, :N_SLOTS], gn], -1)).squeeze(-1)

    def loss(self, h, g, source, target) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Mean loss over the batch; ``source``/``target`` ``(B,)`` with -1 for stop."""
        src = torch.where(source < 0, STOP_COLUMN, source)
        sl = self.source_logits(h, g)
        loss_s = F.cross_entropy(sl, src)
        move = source >= 0
        stats = {"source_acc": (sl.argmax(1) == src).float().mean()}
        if move.any():
            tl = self.target_logits(h[move], g[move], source[move])
            loss_t = F.cross_entropy(tl, target[move])
            stats["target_acc"] = (tl.argmax(1) == target[move]).float().mean()
        else:
            loss_t = sl.new_zeros(())
        return loss_s + loss_t, stats

    @torch.no_grad()
    def decide(self, h: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy ``(source, target)`` ``(B,)`` each, -1 for stop; target is never the source."""
        sl = self.source_logits(h, g)
        src = sl.argmax(1)
        stop = src == STOP_COLUMN
        safe = torch.where(stop, 0, src)
        tl = self.target_logits(h, g, safe)
        own = safe < N_SLOTS
        tl[own, safe[own]] = float("-inf")
        tgt = tl.argmax(1)
        return torch.where(stop, -1, src), torch.where(stop, -1, tgt)
