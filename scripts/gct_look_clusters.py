"""Look clusters of the graph-contrastive dataset under HDBSCAN settings: reach and exemplars.

    python scripts/gct_look_clusters.py <dataset dir with cls.npy, episodes.json> <out dir>

For each setting (cluster selection, min cluster size; the PCA-16 projection
and the 0.95 membership rule of ``gct.graph``), fitted on the same 50,000
training frames:

- cluster count and share of frames in a cluster (on 200 held-back episodes);
- **reach**: for every frame of those episodes, how many time steps to the
  nearest clustered frame in its own episode (the user's criterion, U45: a
  path should not need to be long to hop into a cluster);
- exemplars: up to 8 frames per cluster with the highest membership
  strength, each from a different episode, written to ``exemplars.json`` as
  (setting, cluster, clip id, decision step) for ``modal_gct.gct_frames``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from mcgnn.gct.graph import THRESHOLD, _pca

SETTINGS = (("leaf", 100), ("leaf", 50))
EXEMPLARS = 8


def main() -> None:
    """Run every setting (module docstring)."""
    import hdbscan

    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((root / "episodes.json").read_text())
    n = sum(e["n_steps"] for e in episodes)
    episode = np.zeros(n, dtype=np.int64)
    pos = np.zeros(n, dtype=np.int64)
    for i, e in enumerate(episodes):
        episode[e["start"] : e["start"] + e["n_steps"]] = i
        pos[e["start"] : e["start"] + e["n_steps"]] = np.arange(e["n_steps"])
    train = np.flatnonzero(~np.array([episodes[i]["is_val"] for i in episode]))
    x = _pca(np.load(root / "cls.npy")[train].astype(np.float32), 16)
    rng = np.random.default_rng(0)
    fit_i = rng.choice(len(train), 50_000, replace=False)
    train_eps = np.unique(episode[train])
    probe_eps = rng.choice(train_eps, 200, replace=False)
    probe_i = np.flatnonzero(np.isin(episode[train], probe_eps))
    report, exemplars = {}, []
    for method, size in SETTINGS:
        name = f"{method}-{size}"
        started = time.time()
        model = hdbscan.HDBSCAN(
            min_cluster_size=size,
            min_samples=10,
            prediction_data=True,
            cluster_selection_method=method,
            core_dist_n_jobs=-1,
        ).fit(x[fit_i])
        labels, _ = hdbscan.approximate_predict(model, x[probe_i])
        m = np.atleast_2d(hdbscan.membership_vector(model, x[probe_i]))
        given = m / m.sum(1, keepdims=True).clip(min=1e-12)
        joined = (labels >= 0) & (given.max(1) >= THRESHOLD)
        # Reach: steps to the nearest clustered frame within the same episode.
        steps = []
        for e in probe_eps:
            idx = np.flatnonzero(episode[train][probe_i] == e)
            hit = pos[train][probe_i][idx][joined[idx]]
            here = pos[train][probe_i][idx]
            steps.append(
                np.abs(here[:, None] - hit[None]).min(1) if len(hit) else np.full(len(here), 10**6)
            )
        steps = np.concatenate(steps)
        found = steps < 10**6
        report[name] = {
            "clusters": int(model.labels_.max() + 1),
            "share_of_frames_in_a_cluster": round(float(joined.mean()), 3),
            "episodes_with_no_clustered_frame": int(
                sum(1 for e in probe_eps if not joined[episode[train][probe_i] == e].any())
            ),
            "steps_to_a_clustered_frame_percentiles_50_75_90": [
                int(np.percentile(steps[found], q)) for q in (50, 75, 90)
            ],
            "cluster_sizes_in_fit": np.bincount(model.labels_[model.labels_ >= 0]).tolist(),
            "seconds": round(time.time() - started),
        }
        print(name, report[name], flush=True)
        for c in range(model.labels_.max() + 1):
            members = np.flatnonzero(model.labels_ == c)
            members = members[np.argsort(-model.probabilities_[members])]
            seen: set[int] = set()
            for j in members:
                row = int(train[fit_i[j]])
                if episode[row] in seen:
                    continue
                seen.add(int(episode[row]))
                exemplars.append(
                    {
                        "setting": name,
                        "cluster": c,
                        "clip_id": episodes[episode[row]]["clip_id"],
                        "step": int(pos[row]),
                        "event": episodes[episode[row]]["event"],
                    }
                )
                if len(seen) == EXEMPLARS:
                    break
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "exemplars.json").write_text(json.dumps(exemplars))


if __name__ == "__main__":
    main()
