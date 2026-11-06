"""The graph stage end to end: trajectory embeddings → graph → node embedding → pairs.

``run`` writes into ``out``:

- ``trajectory.npy``: ``(N, 64)`` float32, every step's frozen trajectory embedding;
- ``graph.npz``: the instance graph's arrays (``gct.graph.InstanceGraph``);
- ``encoder.pt``: the node encoder's weights;
- ``pairs.npy``: ``(P, 2)`` int64 dataset rows ``(origin, partner)``;
- ``walk_reach.json`` and the summary (returned): cluster counts, the share
  of instances in a hub, how far walks travel across clusters (U45), the
  encoder's loss curve, and diagnostics of the mined pairs.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mcgnn.gct import embedding, graph, pairs, trajectory
from mcgnn.gct.walks import Walker

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.gct.dataset import Dataset


def walk_reach(
    walker: Walker, g: graph.InstanceGraph, starts: int = 4096, seed: int = 0
) -> dict[str, Any]:
    """U45's check: do walks of ``embedding.WALK_LENGTH`` steps reach other look clusters?"""
    gen = torch.Generator().manual_seed(seed)
    start = torch.randint(0, len(g.rows), (starts,), generator=gen).to(walker.device)
    path = walker.walk(start, embedding.WALK_LENGTH, seed).cpu().numpy()
    look = g.hubs[path, 0]  # (S, L + 1)
    distinct = [len(set(row[row >= 0].tolist())) for row in look]
    return {
        "walks": starts,
        "mean_distinct_look_hubs_visited": float(np.mean(distinct)),
        "share_visiting_2_or_more_look_hubs": float(np.mean(np.array(distinct) >= 2)),
        "share_of_steps_in_a_look_hub": float((look >= 0).mean()),
    }


def run(
    data: Dataset,
    out: Path,
    device: str,
    seed: int = 0,
    log=print,
    trajectory_epochs: int = 8,
    embedding_steps: int = 3000,
) -> dict[str, Any]:
    """The whole graph stage (module docstring)."""
    out.mkdir(parents=True, exist_ok=True)
    traj_path = out / "trajectory.npy"
    if traj_path.exists():
        traj, traj_summary = np.load(traj_path), json.loads((out / "trajectory.json").read_text())
    else:
        traj, traj_summary = trajectory.fit_and_embed(
            data, device, epochs=trajectory_epochs, seed=seed, log=log
        )
        np.save(traj_path, traj)
        (out / "trajectory.json").write_text(json.dumps(traj_summary))
    log("trajectory embeddings done")

    g, graph_summary = graph.build(
        data.cls, data.action_emb, data.goal, data.goal_vectors, data.episode, data.is_val, seed
    )
    np.savez(out / "graph.npz", **asdict(g))
    log(f"graph: {graph_summary}")
    walker = Walker(g, device)
    reach = walk_reach(walker, g, seed=seed)
    log(f"walk reach: {reach}")

    inputs = embedding.NodeInputs(
        data.cls, data.action_emb, data.goal_vectors, data.goal, traj, g.rows, device
    )
    ep, ps = data.episode[g.rows], data.pos[g.rows]
    model, emb_summary = embedding.train(
        walker, inputs, ep, ps, device, steps=embedding_steps, seed=seed, log=log
    )
    torch.save(model.state_dict(), out / "encoder.pt")
    q, k = embedding.embed_all(model, inputs)
    pair_idx, pair_summary = pairs.mine_pairs(
        q, k, torch.as_tensor(ep, device=device), torch.as_tensor(ps, device=device), seed
    )
    pair_idx = pair_idx.cpu().numpy()
    traj_unit = traj[g.rows] / np.linalg.norm(traj[g.rows], axis=1, keepdims=True).clip(1e-6)
    cls = np.asarray(data.cls[g.rows], dtype=np.float32)
    cls -= cls.mean(0)
    cls_unit = cls / np.linalg.norm(cls, axis=1, keepdims=True).clip(1e-6)
    pair_summary |= pairs.describe(pair_idx, g.hubs, traj_unit, cls_unit)
    np.save(out / "pairs.npy", g.rows[pair_idx])
    log(f"pairs: {pair_summary}")
    return {
        "trajectory": {"last": traj_summary["curve"][-1], "seconds": traj_summary["seconds"]},
        "graph": graph_summary,
        "walk_reach": reach,
        "embedding": embedding.summary_of(emb_summary["curve"]),
        "pairs": pair_summary,
    }
