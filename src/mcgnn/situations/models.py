"""The learned arms of the transition test, and their equal tuning.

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

**Training**: Adam for ``STEPS`` steps; the transition models minimise the
cross-entropy of the observed transitions (weighted by count), the next-hop
predictors that of the next step taken in hindsight samples. The validation
loss is checked every ``CHECK_EVERY`` steps (from step 0) and the best
parameters kept. **Tuning, equal for every learned arm**: every ``Config`` in
``GRID`` is trained and the one with the best validation loss is used
(2026-11-05: the first version, one fixed configuration checked every 50
steps, overfitted at once on about 1,200 transitions and kept the untrained
step-0 parameters).
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

SAGE_LAYERS, STEPS, CHECK_EVERY = 2, 1500, 5
VAL_SAMPLES = 1024  # next-hop validation: a fixed subsample, so checking stays cheap


@dataclass(frozen=True)
class Config:
    """One point of the tuning grid."""

    lr: float
    hidden: int
    weight_decay: float


GRID = tuple(
    Config(lr, hidden, wd)
    for lr, hidden, wd in itertools.product((1e-3, 3e-4), (32, 128), (1e-4, 1e-2))
)


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def graph_edges(counts: np.ndarray) -> torch.Tensor:
    """``(2, E)`` the observed transitions, in both directions."""
    i, j = np.nonzero(counts + counts.T)
    return torch.from_numpy(np.stack([i, j])).long()


class TransitionModel(nn.Module):
    """``p(j | i)`` for every pair (module docstring); ``kind``: ``mlp``, ``mf`` or ``gnn``."""

    def __init__(self, kind: str, features: np.ndarray, edges: torch.Tensor, hidden: int):
        """``features``: ``(K, F)``; ``edges``: ``(2, E)`` for the ``gnn`` kind."""
        super().__init__()
        self.kind = kind
        self.register_buffer("x", torch.from_numpy(features))
        self.register_buffer("edges", edges)
        k = len(features)
        if kind == "mf":
            self.free = nn.Embedding(k, hidden)
        else:
            self.encode = _mlp(features.shape[1], hidden, hidden)
        if kind == "gnn":
            self.convs = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(SAGE_LAYERS))
        self.a = nn.Linear(hidden, hidden, bias=False)
        self.b = nn.Linear(hidden, hidden, bias=False)
        self.bias = nn.Parameter(torch.zeros(k))

    def node_vectors(self) -> torch.Tensor:
        """``(K, hidden)``."""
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
        eye = torch.eye(len(h), dtype=torch.bool, device=h.device)
        return torch.log_softmax(logits.masked_fill(eye, float("-inf")), 1)


def _counts_loss(log_p: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return -(counts * log_p.nan_to_num(neginf=0.0)).sum() / counts.sum().clamp(min=1)


def _fit_transitions_once(kind, features, train_counts, val_counts, seed, cfg, device):
    torch.manual_seed(seed)
    model = TransitionModel(kind, features, graph_edges(train_counts), cfg.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train = torch.from_numpy(train_counts).float().to(device)
    val = torch.from_numpy(val_counts).float().to(device)
    best, best_loss = copy.deepcopy(model.state_dict()), np.inf
    for step in range(STEPS):
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                v = float(_counts_loss(model.log_probs(), val))
            if v < best_loss:
                best, best_loss = copy.deepcopy(model.state_dict()), v
        loss = _counts_loss(model.log_probs(), train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.load_state_dict(best)
    return model.eval(), best_loss


def fit_transitions(
    kind: str,
    features: np.ndarray,
    train_counts: np.ndarray,
    val_counts: np.ndarray,
    seed: int,
    device: str = "cpu",
) -> tuple[TransitionModel, dict]:
    """The best of ``GRID`` by validation loss, and a record of the tuning."""
    tried = [
        (*_fit_transitions_once(kind, features, train_counts, val_counts, seed, cfg, device), cfg)
        for cfg in GRID
    ]
    model, loss, cfg = min(tried, key=lambda t: t[1])
    return model, {"config": cfg.__dict__, "val_loss": loss, "grid": [t[1] for t in tried]}


class NextHop(nn.Module):
    """Scores every next situation for a ``(current, goal)`` pair (``flat`` or ``gnn_goal``)."""

    def __init__(self, kind: str, features: np.ndarray, edges: torch.Tensor, hidden: int):
        """``features``: ``(K, F)``; ``edges``: ``(2, E)`` for ``gnn_goal``."""
        super().__init__()
        self.kind = kind
        self.register_buffer("x", torch.from_numpy(features))
        self.register_buffer("edges", edges)
        f = features.shape[1]
        if kind == "flat":
            self.query = _mlp(2 * f, hidden, hidden)
            self.key = _mlp(f, hidden, hidden)
        else:
            self.encode = _mlp(2 * f + 1, hidden, hidden)
            self.convs = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(SAGE_LAYERS + 2))
            self.a = nn.Linear(hidden, hidden, bias=False)
            self.b = nn.Linear(hidden, hidden, bias=False)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """``(N, K)`` scores of every candidate next situation, ``s`` itself excluded."""
        k, dev = len(self.x), self.x.device
        if self.kind == "flat":
            q = self.query(torch.cat([self.x[s], self.x[g]], 1))
            scores = q @ self.key(self.x).T
        else:
            goals, back = torch.unique(g, return_inverse=True)  # one graph pass per distinct goal
            n = len(goals)
            flag = (torch.arange(k, device=dev)[None] == goals[:, None]).float()  # (n, K)
            x = torch.cat([self.x[None].expand(n, -1, -1), self.x[goals][:, None].expand(-1, k, -1),
                           flag[..., None]], 2).reshape(n * k, -1)  # fmt: skip
            offset = (torch.arange(n, device=dev) * k).repeat_interleave(self.edges.shape[1])
            edges = self.edges.repeat(1, n) + offset
            h = self.encode(x)
            for conv in self.convs:
                h = h + torch.relu(conv(h, edges))
            h = h.reshape(n, k, -1)[back]  # (N, K, H): each sample's goal pass
            here = h[torch.arange(len(s), device=dev), s]  # (N, H)
            scores = torch.einsum("nh,nkh->nk", self.a(here), self.b(h))
        return scores.masked_fill(nn.functional.one_hot(s, k).bool(), float("-inf"))


def _fit_next_hop_once(kind, features, train_counts, train, val, seed, cfg, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 5])
    model = NextHop(kind, features, graph_edges(train_counts), cfg.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ts, tg, tn = (torch.from_numpy(a).to(device) for a in train)
    keep = np.random.default_rng([seed, 6]).permutation(len(val[0]))[:VAL_SAMPLES]
    vs, vg, vn = (torch.from_numpy(a[keep]).to(device) for a in val)
    best, best_loss = copy.deepcopy(model.state_dict()), np.inf
    batch = 64 if kind == "gnn_goal" else 256
    for step in range(STEPS):
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                v = np.mean([
                    float(nn.functional.cross_entropy(model(vs[i : i + 256], vg[i : i + 256]),
                                                      vn[i : i + 256]))
                    for i in range(0, len(vs), 256)
                ])  # fmt: skip
            if v < best_loss:
                best, best_loss = copy.deepcopy(model.state_dict()), float(v)
        idx = torch.from_numpy(rng.integers(0, len(ts), batch)).to(device)
        loss = nn.functional.cross_entropy(model(ts[idx], tg[idx]), tn[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.load_state_dict(best)
    return model.eval(), best_loss


def fit_next_hop(
    kind: str,
    features: np.ndarray,
    train_counts: np.ndarray,
    train,
    val,
    seed: int,
    device: str = "cpu",
) -> tuple[NextHop, dict]:
    """The best of ``GRID`` by validation loss, on hindsight samples ``(s, g, next)``."""
    tried = [
        (*_fit_next_hop_once(kind, features, train_counts, train, val, seed, cfg, device), cfg)
        for cfg in GRID
    ]
    model, loss, cfg = min(tried, key=lambda t: t[1])
    return model, {"config": cfg.__dict__, "val_loss": loss, "grid": [t[1] for t in tried]}
