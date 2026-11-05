"""Data sets, fitting one arm, and scoring it, for the route probe.

- **Data**: worlds are generated and perceived from a seed derived from
  ``(seed, width, purpose)``, so every arm sees exactly the same train and test
  worlds, and each set has its own random stream.
- **Fitting**: Adam, batches of 16 graphs, a fixed number of steps for every
  arm and data size. Every arm but ``costs_dijkstra`` is fitted on each
  candidate move's true trip cost (``rollout.true_move_values``; Huber loss),
  from every node that can reach the target; a move that is impossible, or
  lands where the target cannot be reached, gets the target ``d(v) + 20`` (much
  worse than the best move). ``costs_dijkstra`` is fitted on the true move
  costs instead (possible or not, and the cost of the possible ones).
- **Rounds**: an iterated arm runs ``2 W`` rounds on a ``W``-wide map, in
  training and in testing alike (information moves one column per round, and a
  detour can be about twice the width). With ``random_rounds`` training draws
  the count uniformly from ``W`` to ``3 W`` for each batch instead (a common
  way to make an iterated network hold up when run for more rounds than it was
  trained with); testing still runs ``2 W``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from mcgnn.route_probe.arms import build
from mcgnn.route_probe.arms.bellman import FAR, MoveCosts, dijkstra_costs
from mcgnn.route_probe.observe import Noise, observe
from mcgnn.route_probe.rollout import score, true_move_values
from mcgnn.route_probe.worlds import generate

PURPOSES = {"train": 1, "test": 2}
BATCH = 16


def make_set(seed: int, width: int, count: int, purpose: str, noise: Noise) -> list[Data]:
    """``count`` perceived worlds of width ``width``, the same for every arm."""
    rng = np.random.default_rng([seed, width, PURPOSES[purpose]])
    return [observe(generate(rng, width), noise, rng) for _ in range(count)]


def rounds(width: int) -> int:
    """How many rounds an iterated arm runs on a ``width``-wide map."""
    return 2 * width


@dataclass
class Fitted:
    """A trained arm, with what its training cost."""

    arm: str
    model: nn.Module | None
    seconds: float
    final_loss: float


def fit(arm: str, data: list[Data], steps: int, seed: int, random_rounds: bool = False) -> Fitted:
    """Train ``arm`` on ``data`` for ``steps`` batches (``oracle``: nothing to train)."""
    if arm == "oracle":
        return Fitted(arm, None, 0.0, 0.0)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 7])
    model = build(arm)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    width = int(data[0].width)
    began, losses = time.time(), []
    for _ in range(steps):
        batch = Batch.from_data_list([data[i] for i in rng.integers(0, len(data), BATCH)])
        k = int(rng.integers(width, 3 * width + 1)) if random_rounds else rounds(width)
        loss = _loss(arm, model, batch, k)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        losses.append(float(loss.detach()))
    return Fitted(arm, model, time.time() - began, float(np.mean(losses[-50:])))


def _loss(arm: str, model: nn.Module, batch: Batch, k: int) -> torch.Tensor:
    """The training loss of one batch (module docstring)."""
    if arm == "costs_dijkstra":
        assert isinstance(model, MoveCosts)
        cost, possible = model(batch)
        truth = batch.move_cost
        ok = torch.isfinite(truth)
        bce = nn.functional.binary_cross_entropy_with_logits(possible, ok.float())
        return bce + nn.functional.huber_loss(cost[ok], truth[ok])
    predicted = model(batch, k)  # k rounds (ignored by the non-iterated arms)
    return nn.functional.huber_loss(*_move_targets(predicted, batch))


def _move_targets(predicted: torch.Tensor, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The predicted and target trip costs (/ 10) of the moves the loss counts."""
    v, _ = batch.edge_index
    from_reachable = torch.isfinite(batch.y[v])
    truth = true_move_values(batch)
    target = torch.where(torch.isfinite(truth), truth, batch.y[v] + 20.0)
    return predicted[from_reachable] / 10.0, target[from_reachable] / 10.0


def predict(fitted: Fitted, graph: Data) -> torch.Tensor:
    """``(P,)`` the arm's predicted trip cost of every candidate move on one perceived world."""
    if fitted.arm == "oracle":
        return torch.nan_to_num(true_move_values(graph), posinf=FAR)
    batch = Batch.from_data_list([graph])
    model = fitted.model
    assert model is not None
    model.eval()
    if fitted.arm == "costs_dijkstra":
        assert isinstance(model, MoveCosts)
        return dijkstra_costs(model, batch)
    with torch.no_grad():
        return model(batch, rounds(int(graph.width)))


def evaluate(fitted: Fitted, test: list[Data]) -> dict[str, float]:
    """Mean success, SPL and next-step accuracy over ``test``, each with its standard error."""
    scores = [score(g, predict(fitted, g)) for g in test]
    out: dict[str, float] = {"worlds": float(len(scores))}
    for name in ("success", "spl", "next_step"):
        values = np.array([float(getattr(s, name)) for s in scores])
        out[name] = float(values.mean())
        out[f"{name}_se"] = float(values.std(ddof=1) / np.sqrt(len(values)))
    return out
