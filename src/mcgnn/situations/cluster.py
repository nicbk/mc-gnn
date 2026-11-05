"""Situations from VPT's hidden states: loading, smoothing, PCA and k-means (numpy only).

Shared by the clustering check (``scripts/situation_clusters.py``) and the
transition test (``situations.run``). An episode is a dict with its world
``seed``, VPT's ``hidden`` states ``(T, 2048)`` float32, the ``image``
encodings, ``pixels`` ``(T, 768)``, behaviour ``label`` ``(T,)`` and ``rates``
``(T, 6)``, and its ``frames`` ``(T, 128, 128, 3)`` uint8.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("outputs/waypoint")
HORIZON = 10  # ticks ahead for "moving" and "turning"


def load(root: Path = ROOT) -> list[dict]:
    """Every recorded episode that has VPT latents (module docstring)."""
    episodes = []
    for latent_path in sorted((root / "latents-v1").glob("*/seed*.npz")):
        data_set, seed = latent_path.parent.name, int(latent_path.stem[4:])
        with np.load(latent_path) as f:
            hidden, image = f["hidden"].astype(np.float32), f["image"].astype(np.float32)
        with np.load(root / data_set / latent_path.name) as f:
            frames, pos = f["frames"], f["pos"]
            keys = {k: f[k].astype(bool) for k in ("forward", "attack", "jump")}
            scripted = f["scripted"].astype(bool) if "scripted" in f else np.zeros(len(pos), bool)
        t = len(pos)
        ahead = np.minimum(np.arange(t) + HORIZON, t - 1)
        moving = np.linalg.norm(pos[ahead][:, [0, 2]] - pos[:, [0, 2]], axis=1) > 1.0
        turning = np.abs((pos[ahead, 3] - pos[:, 3] + 180) % 360 - 180) > 20
        bits = [keys["attack"], keys["forward"], keys["jump"], scripted, moving, turning]
        label = sum(b.astype(int) << i for i, b in enumerate(bits))
        small = frames.reshape(t, 16, 8, 16, 8, 3).mean((2, 4)).reshape(t, -1).astype(np.float32)
        episodes.append({
            "name": f"{data_set}/seed{seed}", "seed": seed, "hidden": hidden, "image": image,
            "pixels": small, "label": label, "frames": frames,
            "rates": np.stack(bits, 1).astype(float),
        })  # fmt: skip
    return episodes


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """``(T, D)`` mean over the current tick and the ``window - 1`` before it (causal)."""
    if window <= 1:
        return x
    total = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0)
    t = np.arange(len(x))
    lo = np.maximum(0, t - window + 1)
    return (total[t + 1] - total[lo]) / (t + 1 - lo)[:, None]


def reduce(train: np.ndarray, rng: np.random.Generator, dims: int = 64):
    """A standardise-then-PCA map (to ``dims`` dimensions) fitted on ``train`` rows."""
    mean, std = train.mean(0), train.std(0) + 1e-6
    sample = train[rng.choice(len(train), min(20000, len(train)), replace=False)]
    _, _, vt = np.linalg.svd((sample - mean) / std, full_matrices=False)
    basis = vt[:dims].T
    return lambda x: ((x - mean) / std) @ basis


def kmeans(
    x: np.ndarray, k: int, rng: np.random.Generator, restarts: int = 3, iterations: int = 50
) -> np.ndarray:
    """``(k, D)`` centres: k-means++ starts, Lloyd iterations, the best of ``restarts``."""
    best, best_cost = None, np.inf
    for _ in range(restarts):
        centres = [x[rng.integers(len(x))]]
        closest = ((x - centres[0]) ** 2).sum(1)  # each row's distance to its nearest centre
        for _ in range(k - 1):  # k-means++: far points are likelier next centres
            centres.append(x[rng.choice(len(x), p=closest / closest.sum())])
            closest = np.minimum(closest, ((x - centres[-1]) ** 2).sum(1))
        c = np.array(centres)
        for _ in range(iterations):
            assign = nearest(x, c)
            c = np.array(
                [x[assign == j].mean(0) if (assign == j).any() else c[j] for j in range(k)]
            )
        cost = ((x - c[nearest(x, c)]) ** 2).sum()
        if cost < best_cost:
            best, best_cost = c, cost
    assert best is not None
    return best


def nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Each row's nearest centre."""
    d = (x**2).sum(1)[:, None] - 2 * x @ centres.T + (centres**2).sum(1)[None]
    return d.argmin(1)


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised mutual information, ``2 I(a; b) / (H(a) + H(b))``."""
    joint = Counter(zip(a.tolist(), b.tolist(), strict=True))
    n = len(a)
    pa, pb = Counter(a.tolist()), Counter(b.tolist())
    mi = sum(c / n * np.log(c * n / (pa[x] * pb[y])) for (x, y), c in joint.items())

    def entropy(p: Counter) -> float:
        return -sum(c / n * np.log(c / n) for c in p.values())

    return float(2 * mi / (entropy(pa) + entropy(pb)))


def runs(assign: np.ndarray) -> list[tuple[int, int]]:
    """``(cluster, length)`` of each run of one cluster."""
    out, start = [], 0
    for t in range(1, len(assign) + 1):
        if t == len(assign) or assign[t] != assign[start]:
            out.append((int(assign[start]), t - start))
            start = t
    return out
