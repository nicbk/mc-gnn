"""The learned arms of the transition test.

**Transition models** give ``p(j | i)``, the chance that situation ``i`` is
followed by ``j``, for every pair; planning then runs on them
(``situations.plan``). All share one readout: node vectors ``h`` (K, H), and
``logit[i, j] = (A h_i) · (B h_j) + b_j``, with ``j = i`` excluded (a run of
one situation is one step, so no transition stays). They differ only in where
``h`` comes from:

- ``mlp``: an MLP of the situation's own features (no graph);
- ``mf``: a free vector per situation (matrix factorisation; transductive);
- ``gnn``: the MLP's output passed through ``SAGE_LAYERS`` rounds of PyG
  ``SAGEConv`` along the observed transitions (both directions): what a
  situation's neighbours look like informs its own transitions.

**Next-hop predictors** score the next situation directly, given the current
one ``s`` and the goal ``g``, with no planner:

- ``flat``: an MLP of ``[features(s), features(g)]``, read out against every
  candidate's features (no graph);
- ``gnn_goal``: ``SAGE_LAYERS`` + 2 rounds of ``SAGEConv`` over the observed
  transitions, where every node also sees the goal's features and whether it is
  the goal; the next step is read from the states of ``s`` and each candidate.

Training: Adam; the transition models minimise the cross-entropy of the observed
transitions (weighted by count); the next-hop predictors that of the next step
taken in hindsight samples. Each keeps the parameters with the best validation
loss (checked every ``CHECK_EVERY`` steps).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

HIDDEN, SAGE_LAYERS, STEPS, CHECK_EVERY, LR = 128, 2, 1500, 50, 3e-3


def _mlp(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, o))


def graph_edges(counts: np.ndarray) -> torch.Tensor:
    """``(2, E)`` the observed transitions, in both directions."""
    i, j = np.nonzero(counts + counts.T)
    return torch.from_numpy(np.stack([i, j])).long()


class TransitionModel(nn.Module):
    """``p(j | i)`` for every pair (module docstring); ``kind``: ``mlp``, ``mf`` or ``gnn``."""

    def __init__(self, kind: str, features: np.ndarray, edges: torch.Tensor):
        """``features``: ``(K, F)``; ``edges``: ``(2, E)`` for the ``gnn`` kind."""
        super().__init__()
        self.kind = kind
        self.register_buffer("x", torch.from_numpy(features))
        self.register_buffer("edges", edges)
        k = len(features)
        if kind == "mf":
            self.free = nn.Embedding(k, HIDDEN)
        else:
            self.encode = _mlp(features.shape[1], HIDDEN)
        if kind == "gnn":
            self.convs = nn.ModuleList(SAGEConv(HIDDEN, HIDDEN) for _ in range(SAGE_LAYERS))
        self.a, self.b = (
            nn.Linear(HIDDEN, HIDDEN, bias=False),
            nn.Linear(HIDDEN, HIDDEN, bias=False),
        )
        self.bias = nn.Parameter(torch.zeros(k))

    def node_vectors(self) -> torch.Tensor:
        """``(K, HIDDEN)``."""
        if self.kind == "mf":
            return self.free.weight
        h = self.encode(self.x)
        if self.kind == "gnn":
            for conv in self.convs:
                h = h + torch.relu(conv(h, self.edges))
        return h

    def log_probs(self) -> torch.Tensor:
        """``(K, K)`` ``log p(j | i)``, with ``j = i`` excluded."""
        h = self.node_vectors()
        logits = self.a(h) @ self.b(h).T + self.bias
        logits = logits.masked_fill(torch.eye(len(h), dtype=torch.bool), float("-inf"))
        return torch.log_softmax(logits, 1)


def _counts_loss(log_p: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return -(counts * log_p.nan_to_num(neginf=0.0)).sum() / counts.sum().clamp(min=1)


def fit_transitions(
    kind: str, features: np.ndarray, train_counts: np.ndarray, val_counts: np.ndarray, seed: int
) -> TransitionModel:
    """Train a transition model on ``train_counts``, keeping the best on ``val_counts``."""
    torch.manual_seed(seed)
    model = TransitionModel(kind, features, graph_edges(train_counts))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    train, val = torch.from_numpy(train_counts).float(), torch.from_numpy(val_counts).float()
    best, best_loss = copy.deepcopy(model.state_dict()), np.inf
    for step in range(STEPS):
        loss = _counts_loss(model.log_probs(), train)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                v = float(_counts_loss(model.log_probs(), val))
            if v < best_loss:
                best, best_loss = copy.deepcopy(model.state_dict()), v
    model.load_state_dict(best)
    return model.eval()


class NextHop(nn.Module):
    """Scores every next situation for a ``(current, goal)`` pair (``flat`` or ``gnn_goal``)."""

    def __init__(self, kind: str, features: np.ndarray, edges: torch.Tensor):
        """``features``: ``(K, F)``; ``edges``: ``(2, E)`` for ``gnn_goal``."""
        super().__init__()
        self.kind = kind
        self.register_buffer("x", torch.from_numpy(features))
        self.register_buffer("edges", edges)
        f = features.shape[1]
        if kind == "flat":
            self.query = _mlp(2 * f, HIDDEN)
            self.key = _mlp(f, HIDDEN)
        else:
            self.encode = _mlp(2 * f + 1, HIDDEN)
            self.convs = nn.ModuleList(SAGEConv(HIDDEN, HIDDEN) for _ in range(SAGE_LAYERS + 2))
            self.a = nn.Linear(HIDDEN, HIDDEN, bias=False)
            self.b = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """``(N, K)`` scores of every candidate next situation, ``s`` itself excluded."""
        k = len(self.x)
        if self.kind == "flat":
            q = self.query(torch.cat([self.x[s], self.x[g]], 1))
            scores = q @ self.key(self.x).T
        else:
            goals, back = torch.unique(g, return_inverse=True)  # one graph pass per distinct goal
            n = len(goals)
            flag = (torch.arange(k)[None] == goals[:, None]).float()  # (n, K)
            x = torch.cat([self.x[None].expand(n, -1, -1), self.x[goals][:, None].expand(-1, k, -1),
                           flag[..., None]], 2).reshape(n * k, -1)  # fmt: skip
            offset = (torch.arange(n) * k).repeat_interleave(self.edges.shape[1])
            edges = self.edges.repeat(1, n) + offset
            h = self.encode(x)
            for conv in self.convs:
                h = h + torch.relu(conv(h, edges))
            h = h.reshape(n, k, -1)[back]  # (N, K, H): each sample's goal pass
            here = h[torch.arange(len(s)), s]  # (N, H)
            scores = torch.einsum("nh,nkh->nk", self.a(here), self.b(h))
        return scores.masked_fill(nn.functional.one_hot(s, k).bool(), float("-inf"))


def fit_next_hop(
    kind: str, features: np.ndarray, train_counts: np.ndarray, train, val, seed: int
) -> NextHop:
    """Train a next-hop predictor on hindsight samples ``train`` (``(s, g, next)`` arrays)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 5])
    model = NextHop(kind, features, graph_edges(train_counts))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    ts, tg, tn = (torch.from_numpy(a) for a in train)
    vs, vg, vn = (torch.from_numpy(a) for a in val)
    best, best_loss = copy.deepcopy(model.state_dict()), np.inf
    batch = 64 if kind == "gnn_goal" else 256
    for step in range(STEPS):
        idx = torch.from_numpy(rng.integers(0, len(ts), batch))
        loss = nn.functional.cross_entropy(model(ts[idx], tg[idx]), tn[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                v = np.mean([
                    float(nn.functional.cross_entropy(model(vs[i : i + 256], vg[i : i + 256]),
                                                      vn[i : i + 256]))
                    for i in range(0, len(vs), 256)
                ])  # fmt: skip
            if v < best_loss:
                best, best_loss = copy.deepcopy(model.state_dict()), v
    model.load_state_dict(best)
    return model.eval()
