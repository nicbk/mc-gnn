"""The task-conditioned memory policy (U20, U21, U35, U38).

One transformer per 5 Hz step (U38: "a much simpler single transformer mapping
from vision inputs and memory embeddings to an output action classifier"),
over these tokens:

- ``[ACT]`` and ``[MEM]``: readout tokens;
- the task's text vector (U20);
- the policy's own **previous 25 memory embeddings** (0.2 s apart, the past
  5 s), each with its age; at 5 Hz the user's short-term memory ("the
  previous five ticks") is the newest 5 of these (U21, U35);
- the 145 vision tokens: DINOv3's CLS and the 9×16 pooled grid
  (``mcgnn.features.grid``), projected (``gct.dataset``), with learned row
  and column embeddings.

**Grid edges** (U38: "edge information between the patch inputs
(grid-style)"): between two grid tokens, attention gets a learned per-head
bias for their grid distance (Manhattan, 0-4 and "5 or more"), as a graph
transformer's spatial encoding over the grid graph; other pairs get none.

``[ACT]`` gives the step's 4 ticks of VPT actions (8,641 button and 121
camera classes per tick, as VPT and ``mcgnn.policy`` predict them); ``[MEM]``
gives the new memory embedding, fed back at the next step. Sizes are the
agent's choice (2026-11-05).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mcgnn.actions import N_BUTTON_CLASSES, N_CAMERA_CLASSES
from mcgnn.features.grid import GRID_COLS, GRID_ROWS, GRID_TOKENS

HISTORY = 25
TICKS = 4
DIST_BUCKETS = 6  # grid distance 0, 1, 2, 3, 4, 5+
N_READOUT = 3  # [ACT], [MEM], task


@dataclass(frozen=True)
class PolicyConfig:
    """Sizes of the memory policy."""

    token_dim: int = 256  # the projected vision tokens (gct.dataset.PCA_DIM)
    goal_dim: int = 1024
    width: int = 256
    layers: int = 4
    heads: int = 4
    memory_dim: int = 256


def grid_distance_buckets() -> torch.Tensor:
    """``(145, 145)`` int64: grid distance bucket between vision tokens; -1 for the CLS."""
    r = torch.arange(GRID_ROWS).repeat_interleave(GRID_COLS)
    c = torch.arange(GRID_COLS).repeat(GRID_ROWS)
    d = (r[:, None] - r[None]).abs() + (c[:, None] - c[None]).abs()
    out = torch.full((GRID_TOKENS, GRID_TOKENS), -1, dtype=torch.long)
    out[1:, 1:] = d.clamp(max=DIST_BUCKETS - 1)
    return out


class Block(nn.Module):
    """Pre-norm self-attention with an additive bias, then an MLP."""

    def __init__(self, width: int, heads: int):
        """``width`` channels split over ``heads`` heads."""
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, T, W)``; ``bias``: ``(B, H, T, T)`` added to the attention logits."""
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.norm2(x))


class MemoryPolicy(nn.Module):
    """One step: (vision, task, previous memories) → (action logits, new memory)."""

    def __init__(self, cfg: PolicyConfig):
        """Sizes from ``cfg``."""
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.vision_in = nn.Linear(cfg.token_dim, w)
        self.cls_pos = nn.Parameter(torch.zeros(w))
        self.row = nn.Parameter(torch.zeros(GRID_ROWS, w))
        self.col = nn.Parameter(torch.zeros(GRID_COLS, w))
        self.goal_in = nn.Linear(cfg.goal_dim, w)
        self.memory_in = nn.Linear(cfg.memory_dim, w)
        self.age = nn.Parameter(torch.zeros(HISTORY, w))
        self.readout = nn.Parameter(torch.zeros(2, w))  # [ACT], [MEM]
        nn.init.normal_(self.readout, std=0.02)
        self.grid_bias = nn.Parameter(torch.zeros(cfg.heads, DIST_BUCKETS))
        self.register_buffer("buckets", grid_distance_buckets(), persistent=False)
        self.blocks = nn.ModuleList(Block(w, cfg.heads) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(w)
        self.tick_queries = nn.Linear(w, TICKS * w)
        self.buttons = nn.Linear(w, N_BUTTON_CLASSES)
        self.camera = nn.Linear(w, N_CAMERA_CLASSES)
        self.to_memory = nn.Sequential(nn.Linear(w, cfg.memory_dim), nn.LayerNorm(cfg.memory_dim))

    def _bias(self, filled: torch.Tensor) -> torch.Tensor:
        """``(B, H, T, T)``: grid-distance bias among vision tokens; -inf for empty memory slots."""
        b, h = len(filled), self.cfg.heads
        t = N_READOUT + HISTORY + GRID_TOKENS
        bias = filled.new_zeros((b, h, t, t), dtype=torch.float32)
        grid = self.grid_bias[:, self.buckets.clamp(min=0)] * (self.buckets >= 0)  # (H, 145, 145)
        v0 = N_READOUT + HISTORY
        bias[:, :, v0:, v0:] = grid
        empty = torch.zeros(b, t, dtype=torch.bool, device=filled.device)
        empty[:, N_READOUT : N_READOUT + HISTORY] = ~filled
        return bias.masked_fill(empty[:, None, None, :], float("-inf"))

    def step(
        self, vision: torch.Tensor, goal: torch.Tensor, history: torch.Tensor, filled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One step.

        Args:
            vision: ``(B, 145, 256)`` float vision tokens (CLS first).
            goal: ``(B, 1024)`` task text vector.
            history: ``(B, 25, memory_dim)`` previous memories, newest first.
            filled: ``(B, 25)`` bool, False for slots with no memory yet.

        Returns:
            button logits ``(B, 4, 8641)``, camera logits ``(B, 4, 121)``,
            new memory ``(B, memory_dim)``.
        """
        b, w = len(vision), self.cfg.width
        pos = torch.cat([self.cls_pos[None], (self.row[:, None] + self.col[None]).reshape(-1, w)])
        tokens = torch.cat(
            [
                self.readout[None].expand(b, -1, -1),
                self.goal_in(goal)[:, None],
                self.memory_in(history) + self.age,
                self.vision_in(vision) + pos,
            ],
            1,
        )
        bias = self._bias(filled)
        for block in self.blocks:
            tokens = block(tokens, bias)
        tokens = self.norm(tokens)
        ticks = self.tick_queries(tokens[:, 0]).reshape(b, TICKS, w)
        return self.buttons(ticks), self.camera(ticks), self.to_memory(tokens[:, 1])
