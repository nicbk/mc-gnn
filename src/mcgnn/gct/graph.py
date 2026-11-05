"""The instance graph (U2-U7, U29, U30, U33, U45): instances, time edges, and hub nodes.

An **instance** is one training step: (DINOv3 look, action, goal text; U2).
Edges:

- **time edges** (U6): each instance to the next step of its episode;
- **hubs** (U7, U33): one featureless node per cluster, linked to every member.
  Clusters come from **HDBSCAN-soft** (U29), run separately on the looks
  (DINOv3 CLS), the actions (``action_emb``) and the goal texts (U3-U5). An
  instance joins a cluster's hub when its soft-membership probability is at
  least ``THRESHOLD`` (0.95, the user's value; the agent reads "thresholding
  similarity at 0.95" as this probability). Not every instance joins a hub
  (U45: "as long as there is a path across clusters where a random walk has
  significant probability of reaching"); ``summary`` reports the shares.

Clustering runs on PCA projections (``PCA_DIMS``, fitted on the training
instances) and is fitted on a subsample (``FIT_SAMPLE``); every instance's
memberships are then predicted (``hdbscan.membership_vector``). The cluster
counts follow from ``MIN_CLUSTER`` (the user's 128 / 32 / 32 "were just
guesses", U45); the agent's starting values (2026-11-05). The goal texts are
few (one per event), so they are clustered directly, each instance taking its
goal's memberships. Only training instances are in the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

THRESHOLD = 0.95
PCA_DIMS = {"look": 16, "action": 16}
MIN_CLUSTER = {"look": 100, "action": 200, "goal": 2}  # on the fitting subsample
FIT_SAMPLE = 50_000
TYPES = ("look", "action", "goal")


@dataclass
class InstanceGraph:
    """The graph over training instances (module docstring).

    Attributes:
        rows: ``(M,)`` int64 dataset rows of the instances, in dataset order.
        hubs: ``(M, 3)`` int64 hub id per type (look, action, goal), ``-1`` for none.
        hub_type: ``(H,)`` int64, 0 / 1 / 2 for each hub.
        member_ptr, members: CSR lists of each hub's instances (indices into ``rows``).
        prev, next: ``(M,)`` int64 time neighbours (indices into ``rows``), ``-1`` at an end.
    """

    rows: np.ndarray
    hubs: np.ndarray
    hub_type: np.ndarray
    member_ptr: np.ndarray
    members: np.ndarray
    prev: np.ndarray
    next: np.ndarray


def _pca(x: np.ndarray, dims: int) -> np.ndarray:
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x[:: max(1, len(x) // 20000)], full_matrices=False)
    return (x @ vt[:dims].T).astype(np.float64)


def soft_clusters(x: np.ndarray, min_cluster: int, rng: np.random.Generator) -> np.ndarray:
    """``(N, F)`` points → ``(N,)`` cluster id where membership ≥ ``THRESHOLD``, else -1."""
    import hdbscan

    fit = x if len(x) <= FIT_SAMPLE else x[rng.choice(len(x), FIT_SAMPLE, replace=False)]
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster,
        min_samples=min(min_cluster, 10),
        prediction_data=True,
        core_dist_n_jobs=-1,
    ).fit(fit)
    if model.labels_.max() < 0:
        return np.full(len(x), -1, dtype=np.int64)
    out = np.full(len(x), -1, dtype=np.int64)
    for i in range(0, len(x), 20000):
        m = np.atleast_2d(hdbscan.membership_vector(model, x[i : i + 20000]))
        best = m.argmax(1)
        out[i : i + 20000] = np.where(m.max(1) >= THRESHOLD, best, -1)
    return out


def build(
    cls: np.ndarray,
    action_emb: np.ndarray,
    goal: np.ndarray,
    goal_vectors: np.ndarray,
    episode: np.ndarray,
    is_val: np.ndarray,
    seed: int = 0,
) -> tuple[InstanceGraph, dict]:
    """The graph over the training rows; returns it and a summary of the clusters."""
    rng = np.random.default_rng([seed, 2])
    rows = np.flatnonzero(~is_val)
    assigned = {
        "look": soft_clusters(
            _pca(np.asarray(cls[rows], dtype=np.float32), PCA_DIMS["look"]),
            MIN_CLUSTER["look"],
            rng,
        ),
        "action": soft_clusters(
            _pca(action_emb[rows], PCA_DIMS["action"]), MIN_CLUSTER["action"], rng
        ),
        "goal": soft_clusters(goal_vectors.astype(np.float64), MIN_CLUSTER["goal"], rng)[
            goal[rows]
        ],
    }
    hubs = np.full((len(rows), 3), -1, dtype=np.int64)
    hub_type, offset = [], 0
    for t, name in enumerate(TYPES):
        a = assigned[name]
        n_clusters = int(a.max()) + 1 if (a >= 0).any() else 0
        hubs[:, t] = np.where(a >= 0, a + offset, -1)
        hub_type += [t] * n_clusters
        offset += n_clusters
    flat_inst = np.repeat(np.arange(len(rows)), 3)[hubs.reshape(-1) >= 0]
    flat_hub = hubs.reshape(-1)[hubs.reshape(-1) >= 0]
    order = np.argsort(flat_hub, kind="stable")
    member_ptr = np.zeros(offset + 1, dtype=np.int64)
    np.add.at(member_ptr, flat_hub + 1, 1)
    member_ptr = np.cumsum(member_ptr)
    same_next = episode[rows][1:] == episode[rows][:-1]
    contiguous = rows[1:] == rows[:-1] + 1
    link = same_next & contiguous
    nxt = np.full(len(rows), -1, dtype=np.int64)
    prv = np.full(len(rows), -1, dtype=np.int64)
    nxt[:-1][link] = np.arange(1, len(rows))[link]
    prv[1:][link] = np.arange(len(rows) - 1)[link]
    graph = InstanceGraph(
        rows, hubs, np.array(hub_type, dtype=np.int64), member_ptr, flat_inst[order], prv, nxt
    )
    return graph, summary(graph)


def summary(g: InstanceGraph) -> dict[str, Any]:
    """Counts per hub type: hubs, sizes, and the share of instances in a hub."""
    sizes = np.diff(g.member_ptr)
    out: dict[str, Any] = {"instances": len(g.rows)}
    for t, name in enumerate(TYPES):
        s = sizes[g.hub_type == t]
        out[name] = {
            "hubs": len(s),
            "share_of_instances_in_a_hub": round(float((g.hubs[:, t] >= 0).mean()), 4),
            "size_median": int(np.median(s)) if len(s) else 0,
            "size_max": int(s.max()) if len(s) else 0,
        }
    out["share_in_no_hub"] = round(float((g.hubs < 0).all(1).mean()), 4)
    return out
