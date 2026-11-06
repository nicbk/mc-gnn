"""Origins and partners for policy training (U17-U19), from the learned node embedding.

- **Origins** (U17): K-means with ``K_ORIGINS`` centres over the instances'
  ``[q, k]`` vectors, each centre replaced by its nearest instance (the
  medoid), so the origins are spread over the space of "functional
  differences".
- **Partners** (U18): for each origin, the ``PARTNERS`` instances with the
  highest score ``q_origin · k_x`` over all training instances, except the
  origin's own moment (``embedding.SAME_MOMENT``); the earlier fix (U34)
  trained the space globally, so a global search is meaningful.

The result is ``(K × PARTNERS, 2)`` dataset rows ``(origin, partner)``: the
ends of the two subsequences the policy trains on together (U24, U25).
K and the partner count are the agent's choice (2026-11-05).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mcgnn.gct.embedding import SAME_MOMENT

K_ORIGINS, PARTNERS, KMEANS_ITERS = 2000, 16, 25
CANDIDATES, PARTNER_CAP = 512, 2  # each instance is a partner at most twice


def kmeans_medoids(x: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """``(M, F)`` points → ``(k,)`` indices of the instances nearest the K-means centres."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    centres = x[torch.randperm(len(x), generator=gen, device=x.device)[:k]].clone()
    for _ in range(KMEANS_ITERS):
        assign = torch.cat(
            [torch.cdist(x[i : i + 65536], centres).argmin(1) for i in range(0, len(x), 65536)]
        )
        sums = torch.zeros_like(centres).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).clamp(min=1)[:, None].float()
        centres = torch.where(counts > 0, sums / counts, centres)
    medoids = torch.cat([torch.cdist(centres[i : i + 256], x).argmin(1) for i in range(0, k, 256)])
    return torch.unique(medoids)


def mine_pairs(
    q: torch.Tensor, k: torch.Tensor, episode: torch.Tensor, pos: torch.Tensor, seed: int = 0
) -> tuple[torch.Tensor, dict[str, Any]]:
    """``(P, 2)`` instance indices ``(origin, partner)`` and a summary."""
    origins = kmeans_medoids(torch.cat([q, k], 1), K_ORIGINS, seed)
    scores = q[origins] @ k.T  # (K, M)
    same = (episode[None] == episode[origins, None]) & (
        (pos[None] - pos[origins, None]).abs() <= SAME_MOMENT
    )
    scores = scores.masked_fill(same, float("-inf"))
    top = scores.topk(CANDIDATES, dim=1)
    chosen = torch.as_tensor(_capped(top.indices.cpu().numpy(), top.values.cpu().numpy()))
    chosen = chosen.to(q.device)
    keep = chosen >= 0
    owner = origins[:, None].expand(-1, PARTNERS)[keep]
    partner = chosen[keep]
    pairs = torch.stack([owner, partner], -1)
    return pairs, {
        "origins": len(origins),
        "pairs": len(pairs),
        "score_mean": float((q[owner] * k[partner]).sum(-1).mean()),
        "distinct_partners": int(torch.unique(partner).numel()),
        "distinct_partners_without_cap": int(torch.unique(top.indices[:, :PARTNERS]).numel()),
        "partners_in_other_episode": float((episode[partner] != episode[owner]).float().mean()),
    }


def _capped(candidates: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """``(K, PARTNERS)`` partners from ``(K, CANDIDATES)`` ranked candidates (-1: none left).

    Each instance is a partner at most ``PARTNER_CAP`` times. Inner-product
    search returns the same few instances for many origins (the shakeout of
    2026-11-05: 350 distinct partners in 31,456 pairs); the cap keeps the
    pairs spread over the data (U17's intent). Greedy, best scores first.
    """
    out = np.full((len(candidates), PARTNERS), -1, dtype=np.int64)
    filled = np.zeros(len(candidates), dtype=np.int64)
    used: dict[int, int] = {}
    for flat in np.argsort(-scores, axis=None, kind="stable"):
        o, r = divmod(int(flat), candidates.shape[1])
        c = int(candidates[o, r])
        if filled[o] < PARTNERS and used.get(c, 0) < PARTNER_CAP and np.isfinite(scores[o, r]):
            out[o, filled[o]] = c
            filled[o] += 1
            used[c] = used.get(c, 0) + 1
    return out


def describe(
    pairs_idx: np.ndarray, hubs: np.ndarray, traj_unit: np.ndarray, cls_unit: np.ndarray
) -> dict:
    """Diagnostics of the mined pairs against random pairs: look hub, CLS and trajectory cosine."""
    o, p = pairs_idx[:, 0], pairs_idx[:, 1]
    rng = np.random.default_rng(0)
    r = rng.integers(0, len(hubs), len(o))
    look = lambda a, b: float(((hubs[a, 0] == hubs[b, 0]) & (hubs[a, 0] >= 0)).mean())  # noqa: E731
    cos = lambda a, b: float((traj_unit[a] * traj_unit[b]).sum(1).mean())  # noqa: E731
    return {
        "pairs_share_look_hub": look(o, p),
        "random_share_look_hub": look(o, r),
        "pairs_traj_cosine": cos(o, p),
        "random_traj_cosine": cos(o, r),
        "pairs_cls_cosine": float((cls_unit[o] * cls_unit[p]).sum(1).mean()),
        "random_cls_cosine": float((cls_unit[o] * cls_unit[r]).sum(1).mean()),
    }


CLS_MARGIN = 0.1  # fixed 2026-11-06, before the run it gates


def gate(summary: dict) -> list[str]:
    """Why the mined pairs must not train the graph arm (empty: they pass).

    The pairs are meant to be same look, different function (U16): they must
    look more alike than random pairs (DINOv3 CLS cosine above by
    ``CLS_MARGIN``) and have less similar trajectories. The first real mining
    (2026-11-06) failed this: CLS cosine -0.14 against 0.01 for random pairs.
    """
    failures = []
    if summary["pairs_cls_cosine"] < summary["random_cls_cosine"] + CLS_MARGIN:
        failures.append(
            f"pairs do not look alike: CLS cosine {summary['pairs_cls_cosine']:.3f} "
            f"vs random {summary['random_cls_cosine']:.3f} (+{CLS_MARGIN} needed)"
        )
    if summary["pairs_traj_cosine"] >= summary["random_traj_cosine"]:
        failures.append("pairs' trajectories are not less similar than random pairs'")
    return failures
