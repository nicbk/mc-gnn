"""Scoring a planner: greedy descent on its prediction, played out in the true world.

The same rule for every arm. From the start node, the agent takes the
candidate move with the **lowest predicted trip cost** (``arms``). If that
move is truly impossible (a wall, a climb too high), the step is wasted (cost
1) and the agent will not try that move again; otherwise it moves and pays the
move's true cost. It stops at the target, or fails after
``4 × (best route's step count) + 20`` steps.

Measures, per world:

- ``success``: reached the target;
- ``spl``: success weighted by path length (Anderson et al. 2018):
  ``success × best cost / max(cost paid, best cost)``;
- ``next_step``: over every node that can reach the target, the share whose
  chosen move is on a best route (a dense measure of the prediction,
  independent of where the rollout happens to go).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import Data


@dataclass(frozen=True)
class Score:
    """One world's measures (module docstring)."""

    success: bool
    spl: float
    next_step: float


def _successors(graph: Data) -> list[list[tuple[int, int, float]]]:
    """Each node's candidate moves: ``(move, neighbour, true cost)``, ``inf`` if impossible."""
    out: list[list[tuple[int, int, float]]] = [[] for _ in range(graph.num_nodes)]
    moves = graph.edge_index.T.tolist()
    for e, ((v, u), c) in enumerate(zip(moves, graph.move_cost.tolist(), strict=True)):
        out[v].append((e, u, c))
    return out


def true_move_values(graph: Data) -> torch.Tensor:
    """``(P,)`` each candidate move's true trip cost: its cost plus its end's (``inf``: none)."""
    _, u = graph.edge_index
    return graph.move_cost + graph.y[u]


def score(graph: Data, predicted: torch.Tensor) -> Score:
    """Play the greedy descent on ``predicted`` (``(P,)`` trip cost per move) in the true world."""
    pred = predicted.detach().cpu().numpy().astype(np.float64)
    best = graph.y.numpy().astype(np.float64)
    succ = _successors(graph)
    start, target = int(graph.start_index), int(graph.target_index)

    # Dense: is each reachable node's choice on a best route?
    hits, total = 0, 0
    for v in np.flatnonzero(np.isfinite(best)):
        if v == target or not succ[v]:
            continue
        _, u, c = min(succ[v], key=lambda s: pred[s[0]])
        total += 1
        hits += int(np.isfinite(c) and abs(c + best[u] - best[v]) < 1e-6)
    next_step = hits / max(total, 1)

    # The rollout.
    steps = trace(graph, predicted)
    reached = (steps[-1].node if steps else start) == target
    paid = sum(s.cost for s in steps)
    spl = float(reached) * best[start] / max(paid, best[start])
    return Score(bool(reached), float(spl), float(next_step))


@dataclass(frozen=True)
class Step:
    """One tick of a rollout: where the agent is after it, what it paid, and if it bumped."""

    node: int
    cost: float
    bumped: bool  # the chosen move was impossible: the agent stayed and lost a step


def trace(graph: Data, predicted: torch.Tensor) -> list[Step]:
    """The greedy rollout (module docstring), step by step, for scoring and for videos."""
    pred = predicted.detach().cpu().numpy().astype(np.float64)
    best = graph.y.numpy().astype(np.float64)
    succ = _successors(graph)
    start, target = int(graph.start_index), int(graph.target_index)
    hops = _best_hops(graph, succ, best, start, target)
    v, failed, steps = start, set(), []
    for _ in range(4 * hops + 20):
        if v == target:
            break
        options = [s for s in succ[v] if s[0] not in failed]
        if not options:
            break
        e, u, c = min(options, key=lambda s: pred[s[0]])
        if np.isfinite(c):
            v = u
            steps.append(Step(v, float(c), False))
        else:
            failed.add(e)
            steps.append(Step(v, 1.0, True))
    return steps


def _best_hops(graph, succ, best, start, target) -> int:
    """Steps on one best route from ``start`` (following best costs downhill)."""
    v, hops = start, 0
    while v != target and hops < graph.num_nodes:
        v = next(u for _, u, c in succ[v] if np.isfinite(c) and abs(c + best[u] - best[v]) < 1e-6)
        hops += 1
    return hops
