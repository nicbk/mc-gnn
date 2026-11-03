"""Overfit one batch through the training stage's own path: a known-answer check.

AGENTS.md ("Verify against intent"): a model should be able to overfit a
single batch, and a check that cannot fail is not a check. Before paying for
a full annotation or a training run, this trains one fixed batch of windows
for a few hundred optimiser steps with the train stage's own data path
(``load``, ``_gather``, ``_to_device``, micro-batched forward) and returns
the loss at every step. A loss that does not fall towards zero points at the
plumbing (misaligned labels, graphs that do not reach the action, numerics),
not at the data's difficulty.

``zero_features`` blanks the DINOv3 tokens, so only Qwen's graphs (and step
positions) tell the windows apart: then the graph arms should still fit the
batch, and the same arm with every graph removed should not.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mcgnn.objectives import BCCounts, CameraLookup, bc_terms
from mcgnn.policy import Policy, PolicyConfig
from mcgnn.stages.train import _gather, _slice_graph, _to_device, add_graphs, load

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.configs.train import TrainConfig


def overfit(
    cfg: TrainConfig,
    sources: list[tuple[Path, ...]],
    graphs: tuple[Path, Path],
    device: torch.device,
    steps: int = 300,
    windows: int = 16,
    zero_features: bool = False,
    without_graphs: bool = False,
) -> dict[str, Any]:
    """Train ``cfg.fusion`` (an E5 arm) on one batch of ``windows`` annotated windows.

    The batch is drawn once (seeded by ``cfg.seed``) from the annotated
    training clips, loaded alone (``load(only=...)``). Returns the loss and
    accuracies per step, and timings.
    """
    from mcgnn.configs.targets import TargetConfig
    from mcgnn.graphs.tensors import GraphTable

    table = GraphTable.load(graphs[0])
    texts = torch.from_numpy(np.load(graphs[1]).astype(np.float32)).to(device)
    started = time.time()
    data = load(sources, only=set(table.clip_rows))
    load_seconds = time.time() - started
    usable = add_graphs(data, table, TargetConfig().period_steps)
    rng = np.random.default_rng(cfg.seed)
    clips = rng.choice(np.nonzero(usable & ~data.is_val)[0], windows, replace=False)
    width = cfg.window_steps
    starts = rng.integers(0, data.clip_steps[clips] - width + 1)
    if without_graphs:  # the control: every step without a graph
        data.graph_tick = [np.full_like(t, -1) for t in data.graph_tick or []]
    batch = _to_device(_gather(data, clips, starts, width), device, texts)
    if zero_features:
        batch["features"] = torch.zeros_like(batch["features"])
    torch.manual_seed(cfg.seed)
    pcfg = PolicyConfig(
        n_tasks=1,
        tokens_per_step=batch["features"].shape[2],
        feature_dim=batch["features"].shape[3],
        ticks_per_step=batch["buttons"].shape[-1],
        camera_head=cfg.camera_head,
        fusion=cfg.fusion,
        graph_layers=cfg.graph_layers,
        used_parameters_only=cfg.used_parameters_only,
    )
    policy = Policy(replace(pcfg, dropout=0.0)).to(device)  # no dropout: a pure fit
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0)
    lookup = CameraLookup.build(device)
    counts = BCCounts.from_batch(batch, lookup)
    task = torch.zeros(windows, dtype=torch.long, device=device)
    history = []
    fit_started = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        total = {"loss": 0.0, "button_nll": 0.0, "camera_loss": 0.0}
        for m in range(0, windows, cfg.micro_batch):
            part = slice(m, m + cfg.micro_batch)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                bl, co = policy(
                    batch["features"][part], task[part], None, None, None,
                    _slice_graph(batch["graph"], part, width, windows),
                )  # fmt: skip
                piece = {k: batch[k][part] for k in ("buttons", "camera", "camera_deg")}
                terms = bc_terms(policy, bl, co, piece, lookup, counts=counts)
            terms["loss"].backward()
            for k in total:
                if k in terms:
                    total[k] += float(terms[k].detach())
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        opt.step()
        history.append({k: round(v, 4) for k, v in total.items()})
    return {
        "arm": cfg.fusion,
        "zero_features": zero_features,
        "without_graphs": without_graphs,
        "windows": windows,
        "clips_loaded": len(data.clip_ids),
        "first": history[0],
        "last": history[-1],
        "history": history,
        "load_seconds": round(load_seconds, 1),
        "fit_seconds": round(time.time() - fit_started, 1),
    }
