"""The graph node embedding (U13-U16, U34, U43): a learned query/key per instance.

**Encoder** (U13, U43 option (a)): an MLP of the instance's own inputs, shared
by every node: the centred DINOv3 CLS (look), the action embedding, the goal
text vector, and the frozen trajectory encoder's memory up to that instance
(U15). It outputs two L2-normalised vectors, a query ``q`` and a key ``k``
(U14, A9); a pair scores ``q_a · k_b`` (cosine, U16). The graph enters only
through which pairs are trained.

**Objective** (U16, U34). From each anchor ``a`` a walk (``gct.walks``) gives
the candidates: the instances it visits, minus the anchor's own moment
(the same episode within ``SAME_MOMENT`` steps, which is trivially the same
look and function: the agent's choice). Closeness on the walk is "same look";
"function" is the trajectory embedding's cosine. Then:

- **positive**: the candidate whose trajectory embedding is least similar to
  the anchor's (same look, different function), pulled together;
- **hard negative**: the candidate whose trajectory embedding is most similar
  (same look, same function), pushed apart;
- **random negatives** (U34, the agent's earlier fix): the other anchors'
  positives in the batch, nodes from outside this walk.

Loss: InfoNCE over [positive, hard negative, random negatives] at temperature
``TAU``. Sizes and steps are the agent's choice (2026-11-05).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from mcgnn.gct.walks import Walker  # noqa: TC001

DIM, HIDDEN, TAU = 128, 512, 0.1
WALK_LENGTH = 20
SAME_MOMENT = 10  # steps (2 s)


class NodeEncoder(nn.Module):
    """Instance inputs ``(B, F)`` → normalised ``q``, ``k`` ``(B, 128)`` each."""

    def __init__(self, in_dim: int):
        """``in_dim``: the instance input width (``NodeInputs.dim``)."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
        )
        self.q = nn.Linear(HIDDEN, DIM)
        self.k = nn.Linear(HIDDEN, DIM)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, F)`` inputs → unit ``q`` and ``k``, each ``(B, 128)``."""
        h = self.body(x)
        return nn.functional.normalize(self.q(h), dim=-1), nn.functional.normalize(
            self.k(h), dim=-1
        )


class NodeInputs:
    """Each training instance's input vector, built on demand: ``(B, 1024 + 88 + 1024 + 64)``."""

    def __init__(self, cls, action_emb, goal_vectors, goal, traj, rows, device):
        """Dataset arrays (``gct.dataset.Dataset``), ``traj`` ``(N, 64)``; ``rows``: instances."""
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        cls = t(cls[rows])
        self.cls = cls - cls.mean(0)
        self.action = t(action_emb[rows])
        self.goal_vectors, self.goal = t(goal_vectors), torch.as_tensor(goal[rows], device=device)
        traj = t(traj[rows])
        self.traj = traj
        self.traj_unit = nn.functional.normalize(traj, dim=-1)

    @property
    def dim(self) -> int:
        """The input width."""
        return (
            self.cls.shape[1]
            + self.action.shape[1]
            + self.goal_vectors.shape[1]
            + self.traj.shape[1]
        )

    def __call__(self, i: torch.Tensor) -> torch.Tensor:
        """``(B,)`` instance indices → ``(B, dim)`` inputs."""
        return torch.cat(
            [self.cls[i], self.action[i], self.goal_vectors[self.goal[i]], self.traj[i]], 1
        )


def mine(
    walker: Walker,
    inputs: NodeInputs,
    episode: torch.Tensor,
    pos: torch.Tensor,
    anchors: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positive and hard negative for each anchor; ``(B,)`` each and a ``(B,)`` validity mask."""
    path = walker.walk(anchors, WALK_LENGTH, seed)[:, 1:]  # (B, L)
    same_moment = (episode[path] == episode[anchors, None]) & (
        (pos[path] - pos[anchors, None]).abs() <= SAME_MOMENT
    )
    sim = (inputs.traj_unit[path] * inputs.traj_unit[anchors, None]).sum(-1)  # (B, L)
    ok = ~same_moment
    pos_idx = sim.masked_fill(~ok, float("inf")).argmin(1)
    neg_idx = sim.masked_fill(~ok, float("-inf")).argmax(1)
    valid = ok.sum(1) >= 2
    rows = torch.arange(len(anchors), device=anchors.device)
    return path[rows, pos_idx], path[rows, neg_idx], valid


def train(
    walker: Walker,
    inputs: NodeInputs,
    episode: np.ndarray,
    pos: np.ndarray,
    device: str,
    steps: int = 3000,
    batch: int = 512,
    seed: int = 0,
    log=print,
) -> tuple[NodeEncoder, dict]:
    """Fit the encoder (module docstring); returns it and the loss curve."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    m = len(inputs.goal)
    ep, ps = torch.as_tensor(episode, device=device), torch.as_tensor(pos, device=device)
    model = NodeEncoder(inputs.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    started, curve = time.time(), []
    for step in range(steps):
        anchors = torch.randint(0, m, (batch,), device=device, generator=gen)
        with torch.no_grad():
            positive, hard, valid = mine(walker, inputs, ep, ps, anchors, seed * 1_000_003 + step)
        anchors, positive, hard = anchors[valid], positive[valid], hard[valid]
        qa, _ = model(inputs(anchors))
        _, kp = model(inputs(positive))
        _, kh = model(inputs(hard))
        # Column 0: own positive; column 1: own hard negative; then the other anchors' positives.
        others = qa @ kp.T
        own = others.diagonal()
        eye = torch.eye(len(qa), dtype=torch.bool, device=device)
        logits = (
            torch.cat(
                [
                    own[:, None],
                    (qa * kh).sum(-1, keepdim=True),
                    others.masked_fill(eye, float("-inf")),
                ],
                1,
            )
            / TAU
        )
        loss = nn.functional.cross_entropy(
            logits, torch.zeros(len(qa), dtype=torch.long, device=device)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append(
                {
                    "step": step,
                    "loss": float(loss),
                    "valid_share": float(valid.float().mean()),
                    "pos_minus_hard": float((own - (qa * kh).sum(-1)).mean()),
                }
            )
            log(f"embedding {curve[-1]}")
    return model.eval(), {"curve": curve, "seconds": round(time.time() - started, 1)}


@torch.no_grad()
def embed_all(
    model: NodeEncoder, inputs: NodeInputs, batch: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """``q``, ``k`` ``(M, 128)`` for every training instance."""
    qs, ks = [], []
    for i in range(0, len(inputs.goal), batch):
        idx = torch.arange(i, min(i + batch, len(inputs.goal)), device=inputs.cls.device)
        q, k = model(inputs(idx))
        qs.append(q)
        ks.append(k)
    return torch.cat(qs), torch.cat(ks)


def summary_of(curve: list[dict[str, Any]]) -> dict[str, Any]:
    """The first and last rows of a loss curve."""
    return {"first": curve[0], "last": curve[-1]} if curve else {}
