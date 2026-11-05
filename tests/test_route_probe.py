"""Known answers for the route probe (``mcgnn.route_probe``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from mcgnn.route_probe.arms import ARMS, build
from mcgnn.route_probe.arms.bellman import FAR, BellmanFord
from mcgnn.route_probe.arms.vin import top_cells
from mcgnn.route_probe.observe import N_TYPES, Noise, observe
from mcgnn.route_probe.rollout import score, true_move_values
from mcgnn.route_probe.train import Fitted, evaluate, fit, make_set, rounds
from mcgnn.route_probe.worlds import (
    CLIMB,
    GRASS,
    PLANK,
    STEP,
    SWIM,
    WATER,
    costs_to,
    generate,
    move_cost,
)


def test_move_rules():
    assert move_cost(1, 1, GRASS) == STEP
    assert move_cost(1, 2, GRASS) == CLIMB
    assert move_cost(1, 3, GRASS) == float("inf")  # a two-block climb
    assert move_cost(4, 1, GRASS) == STEP  # a three-block drop
    assert move_cost(5, 1, GRASS) == float("inf")
    assert move_cost(1, 0, WATER) == SWIM


def test_every_world_is_a_reachable_detour_with_two_level_bridges():
    rng = np.random.default_rng(0)
    for _ in range(10):
        w = generate(rng, 12)
        assert np.isfinite(w.dist[w.start])
        assert w.dist[w.target] == 0.0
        straight = np.abs(w.col[w.start] - w.col[w.target]).sum()
        assert w.dist[w.start] >= 1.4 * straight
        for i in np.flatnonzero(w.kind == PLANK):  # a deck sits over a water node
            below = np.flatnonzero((w.col == w.col[i]).all(1) & (w.kind == WATER))
            assert below.size == 1
            assert w.y[i] > w.y[below[0]]


def test_dijkstra_matches_a_hand_made_line():
    edges = np.array([[0, 1, 2], [1, 2, 3]])  # 0 → 1 → 2 → 3
    dist = costs_to(3, 4, edges, np.array([1.0, 2.0, 4.0]))
    assert dist.tolist() == [7.0, 6.0, 4.0, 0.0]


def test_the_target_is_always_seen_and_marked():
    rng = np.random.default_rng(1)
    w = generate(rng, 12)
    g = observe(w, Noise(unseen=1.0), rng)
    target = int(g.target_index)
    assert g.x[target, N_TYPES + 2] == 1.0  # the target flag
    assert g.x[target, N_TYPES + 1] == 0.0  # not unseen, even when everything else is
    assert g.x[:, N_TYPES + 2].sum() == 1.0


def test_the_oracle_is_perfect():
    test = make_set(3, 12, 10, "test", Noise())
    result = evaluate(Fitted("oracle", None, 0.0, 0.0), test)
    assert result["success"] == 1.0
    assert result["spl"] == pytest.approx(1.0)
    assert result["next_step"] == 1.0


def test_a_random_ranking_scores_below_the_oracle():
    g = make_set(4, 12, 1, "test", Noise())[0]
    random = torch.rand(g.edge_index.shape[1], generator=torch.Generator().manual_seed(0))
    assert score(g, random).next_step < 0.8


def test_bellman_ford_with_the_true_costs_finds_the_true_values():
    g = make_set(5, 12, 1, "test", Noise())[0]
    model = BellmanFord(8)
    true = torch.nan_to_num(g.move_cost, posinf=FAR)
    model.costs.expected = lambda batch: true  # the iteration alone, on perfect costs
    batch = Batch.from_data_list([g])
    with torch.no_grad():
        values = model(batch, rounds(12) * 3)
    truth = true_move_values(g)
    ok = torch.isfinite(truth)
    assert torch.allclose(values[ok], truth[ok])


def test_the_grid_keeps_each_column_s_highest_node():
    g = make_set(6, 12, 1, "test", Noise(flip=0.0, height_noise=0.0, unseen=0.0))[0]
    grid, w = top_cells(Batch.from_data_list([g]))
    deck = int(torch.nonzero(g.x[:, PLANK] == 1.0)[0])
    x, z = divmod(int(g.cell[deck]), w)
    assert grid[0, PLANK, x, z] == 1.0  # the deck, not the water below it
    assert grid[0, WATER, x, z] == 0.0


@pytest.mark.parametrize("arm", [a for a in ARMS if a != "oracle"])
def test_every_arm_trains_a_few_steps_and_scores_every_move(arm):
    train = make_set(7, 12, 4, "train", Noise())
    fitted = fit(arm, train, 2, seed=0)
    assert np.isfinite(fitted.final_loss)
    result = evaluate(fitted, make_set(8, 12, 2, "test", Noise()))
    assert 0.0 <= result["next_step"] <= 1.0
    assert build(arm) is not None
