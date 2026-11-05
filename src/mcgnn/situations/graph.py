"""The situation graph: clusters of VPT's states, their sequences, and the transitions between them.

From the episodes (``situations.cluster.load``): VPT's hidden states, averaged
over a causal window, are reduced (PCA fitted on the fitting episodes) and
clustered into ``k`` situations. Each episode becomes the **sequence of
situations it passed through** (runs of one situation collapsed into one step),
and the fitting episodes' sequences give the **transition counts**
``counts[i, j]``: how often situation ``i`` was followed by ``j`` (``i != j``).

Splits (by world seed, so no world is on two sides): **fitting** (even seeds),
within it **validation** (seeds 2 mod 4, used only to stop the learned models'
training), and **held out** (odd seeds: worlds never seen in fitting).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcgnn.situations.cluster import kmeans, nearest, reduce, runs, smooth

GOAL_OFFSETS = (2, 3, 4, 5, 6)  # hindsight goals: 2 to 6 situations ahead


@dataclass
class SituationGraph:
    """Everything the transition test needs, for one ``k`` (module docstring).

    Attributes:
        k: the number of situations.
        features: ``(k, 64)`` float32, each situation's centre (PCA space, standardised).
        train, val, held: lists of ``(L,)`` int64 situation sequences per episode.
        counts: ``(k, k)`` float64, transitions in ``train`` + ``val`` episodes.
        train_counts: ``(k, k)`` float64, transitions in ``train`` episodes only.
    """

    k: int
    features: np.ndarray
    train: list[np.ndarray]
    val: list[np.ndarray]
    held: list[np.ndarray]
    counts: np.ndarray
    train_counts: np.ndarray


def sequence(assign: np.ndarray) -> np.ndarray:
    """``(L,)`` the situations an episode passed through, each run collapsed to one step."""
    return np.array([c for c, _ in runs(assign)], dtype=np.int64)


def transition_counts(seqs: list[np.ndarray], k: int) -> np.ndarray:
    """``(k, k)`` how often each situation was followed by each other one."""
    counts = np.zeros((k, k))
    for s in seqs:
        np.add.at(counts, (s[:-1], s[1:]), 1.0)
    return counts


def build(episodes: list[dict], k: int, window: int, rng: np.random.Generator) -> SituationGraph:
    """Cluster, split and count (module docstring)."""
    fit = [e for e in episodes if e["seed"] % 2 == 0]
    smoothed = {e["name"]: smooth(e["hidden"], window) for e in episodes}
    project = reduce(np.concatenate([smoothed[e["name"]] for e in fit]), rng)
    restarts = 3 if k <= 256 else 1
    centres = kmeans(project(np.concatenate([smoothed[e["name"]] for e in fit])), k, rng, restarts)
    seqs = {e["name"]: sequence(nearest(project(smoothed[e["name"]]), centres)) for e in episodes}
    train = [seqs[e["name"]] for e in episodes if e["seed"] % 4 == 0]
    val = [seqs[e["name"]] for e in episodes if e["seed"] % 4 == 2]
    held = [seqs[e["name"]] for e in episodes if e["seed"] % 2 == 1]
    features = ((centres - centres.mean(0)) / (centres.std(0) + 1e-6)).astype(np.float32)
    return SituationGraph(
        k, features, train, val, held,
        transition_counts(train + val, k), transition_counts(train, k),
    )  # fmt: skip


def hindsight(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(s, g, next)``: from ``s``, heading for ``g`` (2–6 steps later), the next step taken."""
    out: list[tuple[int, int, int]] = []
    for s in seqs:
        for a in range(len(s) - 1):
            out.extend(
                (int(s[a]), int(s[a + d]), int(s[a + 1]))
                for d in GOAL_OFFSETS
                if a + d < len(s) and s[a + d] != s[a]
            )
    arr = np.array(out, dtype=np.int64).reshape(-1, 3)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def pairs(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Every consecutive ``(source, destination)`` pair in ``seqs``."""
    src = np.concatenate([s[:-1] for s in seqs if len(s) > 1])
    dst = np.concatenate([s[1:] for s in seqs if len(s) > 1])
    return src, dst
