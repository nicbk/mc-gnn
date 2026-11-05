"""The transition test: where, if anywhere, a graph network beats other planners over situations.

    python -m mcgnn.situations.run --k 64 256 1024

For each number of situations ``k`` (``situations.graph``; VPT's states
averaged over the past ``WINDOW`` ticks), every arm answers, on worlds never
seen in fitting:

1. **Next step toward a goal**: from situation ``s``, heading for ``g`` (a
   situation 2–6 steps later in the same held-out episode), which situation
   comes next? Top-1 and top-5 accuracy, over all samples and over the
   **novel** ones whose true next step was never observed from ``s`` in fitting.
2. **Transitions** (the arms with a transition model): for every consecutive
   pair in the held-out episodes, the rank of the true next situation among all
   ``k``; mean reciprocal rank and top-5, over all pairs and the novel ones.

Arms: ``counts`` (observed frequencies, then shortest paths); ``mlp``, ``mf``
and ``gnn`` transition models (``situations.models``), each then shortest
paths; ``flat`` and ``gnn_goal`` next-hop predictors (no planner).

**Expectation, written before running** (2026-11-05): the graph network wins
only at large ``k``, where most real transitions are never observed; everything
ties at ``k = 64``; if the ``mlp`` transition model matches the ``gnn`` at
``k = 1024``, there is no graph case here.

Writes ``outputs/situations/transitions-k<k>.json``; prints a table.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mcgnn.situations.cluster import load
from mcgnn.situations.graph import build, hindsight, pairs
from mcgnn.situations.models import fit_next_hop, fit_transitions
from mcgnn.situations.plan import costs_from_counts, next_hop_scores, shortest

OUT = Path("outputs/situations")
WINDOW = 10  # ticks, the post-hoc smoothing that stopped the flicker
SEED = 0


def _rank(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """``(N,)`` 1-based rank of ``truth`` among lower-is-better ``scores`` (ties: pessimistic)."""
    own = scores[np.arange(len(truth)), truth]
    return (scores <= own[:, None]).sum(1)


def _hits(scores: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-1 and top-5 hits, by pessimistic rank: a tie with the truth counts against the arm."""
    rank = _rank(scores, truth)
    return rank <= 1, rank <= 5


def _summary(hits1, hits5, novel) -> dict[str, float]:
    out = {"top1": float(hits1.mean()), "top5": float(hits5.mean()), "n": len(hits1)}
    if novel.any():
        out |= {"novel_top1": float(hits1[novel].mean()), "novel_top5": float(hits5[novel].mean()),
                "novel_n": int(novel.sum())}  # fmt: skip
    return out


def run_k(episodes: list[dict], k: int, device: str = "cpu") -> dict:
    """The whole test at one ``k`` (module docstring); ``device``: where the learned arms train."""
    began = time.time()
    rng = np.random.default_rng([SEED, k])
    graph = build(episodes, k, WINDOW, rng)
    s, g, nxt = hindsight(graph.held)
    novel_hop = graph.counts[s, nxt] == 0
    src, dst = pairs(graph.held)
    novel_pair = graph.counts[src, dst] == 0
    val_counts = graph.counts - graph.train_counts
    result: dict = {
        "k": k, "window": WINDOW,
        "held_transitions": len(src),
        "held_transitions_unseen_in_fitting": float(novel_pair.mean()),
        "fitting_transitions_observed_pairs": int((graph.counts > 0).sum()),
        "arms": {},
    }  # fmt: skip

    def planner(name: str, cost: np.ndarray, link_scores: np.ndarray) -> None:
        route = shortest(cost)
        hop = next_hop_scores(cost, route, s, g)
        ranks = _rank(link_scores[src], dst)
        result["arms"][name] = {
            "next_step": _summary(*_hits(hop, nxt), novel_hop),
            "transitions": {
                "mrr": float((1 / ranks).mean()), "top5": float((ranks <= 5).mean()),
                "novel_mrr": float((1 / ranks[novel_pair]).mean()) if novel_pair.any() else None,
                "novel_top5": float((ranks[novel_pair] <= 5).mean()) if novel_pair.any() else None,
            },
        }  # fmt: skip

    counts_cost = costs_from_counts(graph.counts)
    noise = rng.random(counts_cost.shape) * 1e-6  # break ties among unseen transitions at random
    planner("counts", counts_cost, np.where(np.isfinite(counts_cost), counts_cost, 1e3) + noise)
    tuning: dict = {}
    for kind in ("mlp", "mf", "gnn"):
        model, tuning[kind] = fit_transitions(
            kind, graph.features, graph.train_counts, val_counts, SEED, device
        )
        with torch.no_grad():
            cost = -model.log_probs().cpu().numpy().astype(np.float64)
        planner(kind, cost, cost)
    train_samples, val_samples = hindsight(graph.train), hindsight(graph.val)
    for kind in ("flat", "gnn_goal"):
        model, tuning[kind] = fit_next_hop(
            kind, graph.features, graph.train_counts, train_samples, val_samples, SEED, device
        )
        with torch.no_grad():
            hop = np.concatenate([
                -model(torch.from_numpy(s[i : i + 256]).to(device),
                       torch.from_numpy(g[i : i + 256]).to(device)).cpu().numpy()
                for i in range(0, len(s), 256)
            ])  # fmt: skip
        result["arms"][kind] = {"next_step": _summary(*_hits(hop, nxt), novel_hop)}
    result["tuning"] = tuning
    result["seconds"] = time.time() - began
    return result


def print_table(result: dict) -> None:
    """The arms' scores at one ``k``, as a plain table."""
    print(f"\nk={result['k']}: {result['held_transitions']} held-out transitions, "
          f"{result['held_transitions_unseen_in_fitting']:.0%} never seen in fitting "
          f"({result['seconds'] / 60:.1f} min)")  # fmt: skip
    print("arm       next top1  top5 | novel top1  top5 | transitions MRR top5 | novel MRR top5")
    for name, arm in result["arms"].items():
        n = arm["next_step"]
        t = arm.get("transitions", {})
        print(f"{name:9s} {n['top1']:9.3f} {n['top5']:5.3f} | {n.get('novel_top1', 0):10.3f} "
              f"{n.get('novel_top5', 0):5.3f} | {t.get('mrr', float('nan')):15.3f} "
              f"{t.get('top5', float('nan')):4.3f} | {t.get('novel_mrr') or float('nan'):9.3f} "
              f"{t.get('novel_top5') or float('nan'):4.3f}", flush=True)  # fmt: skip


def main() -> None:
    """Run each ``--k`` and print the table (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", default=[64, 256, 1024])
    args = parser.parse_args()
    torch.set_num_threads(4)
    episodes = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in args.k:
        result = run_k(episodes, k)
        (OUT / f"transitions-k{k}.json").write_text(json.dumps(result, indent=2))
        print_table(result)


if __name__ == "__main__":
    main()
