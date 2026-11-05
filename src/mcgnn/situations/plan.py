"""Planning on a transition model: shortest paths, and the next step toward a goal.

A move ``i → j`` costs ``-log p(j | i)``: the cheapest route is the most likely
chain of transitions. ``shortest`` gives every pair's cheapest route cost
(Floyd–Warshall, vectorised in torch: ``K`` rounds of ``D ← min(D, D[:, m] + D[m, :])``);
``next_hop_scores`` scores each candidate next situation ``j`` from ``s`` toward
``g`` as ``cost(s → j) + route(j → g)``, lower is better. Unreachable routes
count as ``FAR``, so with no route to the goal the ranking falls back to the
likeliest next situation.
"""

from __future__ import annotations

import numpy as np
import torch

FAR = 1e6


def costs_from_counts(counts: np.ndarray) -> np.ndarray:
    """``(K, K)`` ``-log`` of the observed transition frequencies (``inf`` where never seen)."""
    totals = counts.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(totals > 0, counts / np.maximum(totals, 1), 0.0)
        return -np.log(p)


def shortest(cost: np.ndarray) -> np.ndarray:
    """``(K, K)`` cheapest route cost between every pair (``inf`` if none); ``cost``: ``(K, K)``."""
    d = torch.from_numpy(np.minimum(cost, FAR * 10).astype(np.float64))
    d.fill_diagonal_(0.0)
    for m in range(len(d)):
        d = torch.minimum(d, d[:, m : m + 1] + d[m : m + 1, :])
    out = d.numpy()
    out[out >= FAR] = np.inf
    return out


def next_hop_scores(
    cost: np.ndarray, route: np.ndarray, s: np.ndarray, g: np.ndarray
) -> np.ndarray:
    """``(N, K)`` ``cost(s → j) + route(j → g)`` for every candidate ``j`` (``s`` excluded)."""
    scores = np.minimum(cost[s], FAR) + np.minimum(route[:, g].T, FAR)
    scores[np.arange(len(s)), s] = np.inf
    return scores
