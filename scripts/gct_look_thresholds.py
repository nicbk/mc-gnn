"""Look clusters under relaxed membership rules: share, reach, and what the extra frames look like.

    python scripts/gct_look_thresholds.py <dataset dir> <out dir>

The user's option 1 (2026-11-06): keep HDBSCAN's leaf clusters (PCA-16 of the
CLS, fitted on the same 50,000 training frames as ``gct_look_clusters.py``)
and relax the 0.95 membership threshold for look hubs. Rules measured, each at
thresholds 0.95, 0.8 and 0.5 on the membership given a cluster:

- ``not-noise``: as now, also requiring HDBSCAN not to call the frame noise;
- ``any``: the threshold alone.

For each: the share of frames in a cluster and the reach (time steps from a
frame to the nearest clustered frame of its episode) on 200 held-back
episodes. ``admitted.json`` lists, per cluster, up to 8 random frames that the
``any`` rule admits at ``ADMIT`` but the current rule does not (for a contact sheet:
``modal_gct.look_sheets``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from mcgnn.gct.graph import _pca

SIZES = (100, 50)
THRESHOLDS = (0.95, 0.8, 0.5)
ADMIT = 0.95  # the sheet shows frames the ``any`` rule admits at this threshold


def reach(joined: np.ndarray, episode: np.ndarray, pos: np.ndarray) -> dict:
    """Share of frames joined, and steps to the nearest joined frame of the same episode."""
    steps, empty = [], 0
    for e in np.unique(episode):
        idx = episode == e
        hit = pos[idx][joined[idx]]
        if not len(hit):
            empty += 1
            continue
        steps.append(np.abs(pos[idx][:, None] - hit[None]).min(1))
    s = np.concatenate(steps)
    return {
        "share": round(float(joined.mean()), 3),
        "steps_p50_p75_p90": [int(np.percentile(s, q)) for q in (50, 75, 90)],
        "episodes_without": empty,
    }


def main() -> None:
    """Every size, rule and threshold (module docstring)."""
    import hdbscan

    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((root / "episodes.json").read_text())
    n = sum(e["n_steps"] for e in episodes)
    episode, pos = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    for i, e in enumerate(episodes):
        episode[e["start"] : e["start"] + e["n_steps"]] = i
        pos[e["start"] : e["start"] + e["n_steps"]] = np.arange(e["n_steps"])
    train = np.flatnonzero(~np.array([episodes[i]["is_val"] for i in episode]))
    x = _pca(np.load(root / "cls.npy")[train].astype(np.float32), 16)
    rng = np.random.default_rng(0)
    fit_i = rng.choice(len(train), 50_000, replace=False)
    probe_eps = rng.choice(np.unique(episode[train]), 200, replace=False)
    probe_i = np.flatnonzero(np.isin(episode[train], probe_eps))
    ep, ps = episode[train][probe_i], pos[train][probe_i]
    report, admitted = {}, []
    for size in SIZES:
        model = hdbscan.HDBSCAN(
            min_cluster_size=size,
            min_samples=10,
            prediction_data=True,
            cluster_selection_method="leaf",
            core_dist_n_jobs=-1,
        ).fit(x[fit_i])
        labels, _ = hdbscan.approximate_predict(model, x[probe_i])
        m = np.atleast_2d(hdbscan.membership_vector(model, x[probe_i]))
        given = m / m.sum(1, keepdims=True).clip(min=1e-12)
        best, top = given.argmax(1), given.max(1)
        for t in THRESHOLDS:
            for rule, joined in (("not-noise", (labels >= 0) & (top >= t)), ("any", top >= t)):
                key = f"leaf-{size} {rule} {t}"
                report[key] = reach(joined, ep, ps)
                print(key, report[key], flush=True)
        current = (labels >= 0) & (top >= 0.95)
        extra = np.flatnonzero((top >= ADMIT) & ~current)
        for c in range(int(model.labels_.max()) + 1):
            members = extra[best[extra] == c]
            for j in rng.permutation(members)[:8]:
                row = int(train[probe_i[j]])
                admitted.append(
                    {
                        "setting": f"leaf-{size}-admitted",
                        "cluster": c,
                        "clip_id": episodes[episode[row]]["clip_id"],
                        "step": int(pos[row]),
                        "event": episodes[episode[row]]["event"],
                    }
                )
    (out / "thresholds.json").write_text(json.dumps(report, indent=1))
    (out / "admitted.json").write_text(json.dumps(admitted))


if __name__ == "__main__":
    main()
