"""VPT with a waypoint goal: STEVE-1's input position and LoRA on attention.

Features/vpt-graph-finetune/index.md has the design.

The decided design (decisions 2, 3, 20, 21 there), applied to a waypoint goal:

- **The goal** is where to go, relative to the player now: forward and right
  (blocks), height difference (blocks), distance, and the bearing's cosine and
  sine (``goal_features``), plus a flag that a goal is given; "no goal" is all
  zeros (goal dropout, and the unconditioned half of classifier-free guidance).
- **It enters** as a vector added to each frame's image features, after VPT's
  image encoder and before its transformer (STEVE-1's position): a small MLP
  whose last layer starts at zero, so training starts from VPT exactly
  (``GoalInjection``, a forward hook on ``net.img_process``).
- **LoRA** (rank ``rank``, B zero-initialised) on the query and value
  projections of every attention layer (``add_lora``); every VPT weight is
  frozen. Only the injection MLP and the LoRA matrices train.

Shapes: ``goal``: ``(B, T, GOAL_FEATURES)`` float32; VPT's image features
``(B, T, hidsize)`` (2,048 for the 2x model).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

GOAL_FEATURES = 7  # forward/10, right/10, dy/4, distance/10, cos, sin, has-goal
LORA_TARGETS = ("q_layer", "v_layer")


def goal_features(forward: np.ndarray, right: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """``(N, GOAL_FEATURES)`` float32 from the goal's offsets in the player's frame (blocks)."""
    dist = np.hypot(forward, right)
    bearing = np.arctan2(right, forward)
    out = np.stack(
        [forward / 10, right / 10, dy / 4, dist / 10, np.cos(bearing), np.sin(bearing)], 1
    )
    return np.concatenate([out, np.ones((len(out), 1))], 1).astype(np.float32)


def offsets(here: np.ndarray, there: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``there`` relative to ``here`` in the player's frame: forward, right, dy (blocks).

    ``here``, ``there``: ``(N, 5)`` ``x, y, z, yaw, pitch`` (``player_pos``; Minecraft's
    yaw: 0 faces +z, 90 faces -x; facing +z, the right hand points -x).
    """
    yaw = np.radians(here[:, 3])
    dx, dz = there[:, 0] - here[:, 0], there[:, 2] - here[:, 2]
    forward = -np.sin(yaw) * dx + np.cos(yaw) * dz
    right = -np.cos(yaw) * dx - np.sin(yaw) * dz
    return forward, right, there[:, 1] - here[:, 1]


class LoRALinear(nn.Module):
    """``base(x) + (alpha / rank) · B A x``, with ``base`` frozen and ``B`` starting at zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        """Wrap ``base``; ``rank``: the low rank; ``alpha``: the LoRA scale numerator."""
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}  # beside its base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, **like))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, **like))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The base output plus the low-rank update."""
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def add_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> list[str]:
    """Wrap every ``nn.Linear`` named in ``LORA_TARGETS`` inside ``model``; returns the paths."""
    replaced = []
    for path, module in list(model.named_modules()):
        for name in LORA_TARGETS:
            child = getattr(module, name, None)
            if isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha))
                replaced.append(f"{path}.{name}" if path else name)
    return replaced


class GoalInjection(nn.Module):
    """Adds ``mlp(goal)`` to the output of the module it is attached to (module docstring)."""

    def __init__(self, hidsize: int, width: int = 256):
        """``hidsize``: VPT's feature width (2,048 for 2x)."""
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(GOAL_FEATURES, width), nn.ReLU(), nn.Linear(width, hidsize)
        )
        nn.init.zeros_(self.mlp[-1].weight)  # starts at VPT exactly
        nn.init.zeros_(self.mlp[-1].bias)
        self.goal: torch.Tensor | None = None  # (B, T, GOAL_FEATURES), set before each forward

    def attach(self, module: nn.Module) -> None:
        """Register the hook on ``module`` (VPT's ``net.img_process``)."""
        module.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        if self.goal is None:
            return output
        return output + self.mlp(self.goal.to(output.dtype))


def make_follower(policy: nn.Module, rank: int = 8) -> tuple[GoalInjection, list[str]]:
    """Freeze ``policy`` (MineStudio's ``VPTPolicy``), add LoRA and the goal injection.

    Returns the injection (set ``.goal`` before each forward) and the LoRA'd layer
    paths. Afterwards only the LoRA matrices and the injection have
    ``requires_grad``.
    """
    for p in policy.parameters():
        p.requires_grad_(False)
    replaced = add_lora(policy.net.recurrent_layer, rank)
    hidsize = policy.net.lastlayer.layer.in_features
    injection = GoalInjection(hidsize)
    injection.attach(policy.net.img_process)
    return injection, replaced
