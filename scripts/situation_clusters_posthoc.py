"""POST HOC: after the fixed check failed bar (c), does smoothing or a smaller K stop the flicker?

    python scripts/situation_clusters_posthoc.py

Not part of the check (``situation_clusters.py``, bars fixed in advance); run
after seeing its result, so it cannot change that verdict. For K = 32 and 12
clusters, VPT's hidden states are averaged over a **causal** window (the
current tick and the ones before it, so it could run during play) of 1, 10 or
20 ticks before clustering; prints the held-out NMI with the behaviour labels,
the median run length, and the share of clusters seen in 5+ held-out worlds.
The pixel baseline is not smoothed here.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "scripts")
import situation_clusters as sc


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """``(T, D)`` mean over the current tick and the ``window - 1`` before it."""
    if window <= 1:
        return x
    total = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0)
    t = np.arange(len(x))
    lo = np.maximum(0, t - window + 1)
    return (total[t + 1] - total[lo]) / (t + 1 - lo)[:, None]


def main() -> None:
    """Print the post-hoc grid (module docstring)."""
    rng = np.random.default_rng(0)
    episodes = sc.load()
    fit = [e for e in episodes if e["seed"] % 2 == 0]
    held = [e for e in episodes if e["seed"] % 2 == 1]
    labels = np.concatenate([e["label"] for e in held])
    for k in (32, 12):
        sc.K = k
        for window in (1, 10, 20):
            train = np.concatenate([smooth(e["hidden"], window) for e in fit])
            project = sc.reduce(train, rng)
            centres = sc.kmeans(project(train), rng)
            per = [sc.nearest(project(smooth(e["hidden"], window)), centres) for e in held]
            dwell = np.median([n for a in per for _, n in sc.runs(a)])
            worlds = np.array([
                len({e["seed"] for e, a in zip(held, per, strict=True) if (a == j).any()})
                for j in range(k)
            ])  # fmt: skip
            print(
                f"K={k:2d} window {window:2d}: NMI {sc.nmi(np.concatenate(per), labels):.3f}, "
                f"median run {dwell:.0f} ticks, clusters in >=5 worlds {np.mean(worlds >= 5):.2f}"
            )


if __name__ == "__main__":
    main()
