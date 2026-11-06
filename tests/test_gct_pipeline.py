"""The graph-contrastive pipeline end to end on small synthetic data (CPU, a few steps each)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mcgnn.gct import graph, mining, pairs, train
from mcgnn.gct.policy import HISTORY, MemoryPolicy, PolicyConfig, grid_distance_buckets
from mcgnn.gct.synthetic import make_dataset
from mcgnn.gct.walks import Walker

if TYPE_CHECKING:
    from mcgnn.gct.dataset import Dataset


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Dataset:
    return make_dataset(tmp_path_factory.mktemp("gct"))


def test_grid_buckets_follow_grid_distance():
    b = grid_distance_buckets()
    assert b[0].eq(-1).all()
    assert b[:, 0].eq(-1).all()
    assert b[1, 1] == 0
    assert b[1, 2] == 1
    assert b[1, 17] == 1
    assert b[1, 18] == 2
    assert b[1, 144].item() == 5  # far corners: the "5 or more" bucket


def test_walks_stay_on_instances_and_move(data):
    g, summary = graph.build(
        data.cls, data.action_emb, data.goal, data.goal_vectors, data.episode, data.is_val
    )
    assert summary["instances"] == int((~data.is_val).sum())
    assert summary["look"]["hubs"] >= 2  # the synthetic looks are found
    walker = Walker(g, "cpu")
    path = walker.walk(torch.arange(50), 20, seed=0)
    assert path.shape == (50, 21)
    assert path.min() >= 0
    assert path.max() < len(g.rows)
    assert (path[:, 1:] != path[:, :-1]).float().mean() > 0.5


def test_instance_level_distance(data):
    g, _ = graph.build(
        data.cls, data.action_emb, data.goal, data.goal_vectors, data.episode, data.is_val
    )
    w = Walker(g, "cpu")
    i = torch.tensor([5])
    assert w._distance(i, i).item() == 0
    assert w._distance(i, torch.tensor([6])).item() == 1  # time neighbour
    hub = g.hubs[5, 0]
    if hub >= 0:
        mate = int(
            np.flatnonzero((g.hubs[:, 0] == hub) & (np.abs(np.arange(len(g.rows)) - 5) > 1))[0]
        )
        assert w._distance(i, torch.tensor([mate])).item() == 1  # shares a hub


def test_mining_end_to_end(data, tmp_path, monkeypatch):
    monkeypatch.setattr(pairs, "K_ORIGINS", 20)
    monkeypatch.setattr(pairs, "PARTNERS", 4)
    summary = mining.run(
        data, tmp_path, "cpu", trajectory_epochs=1, embedding_steps=5, log=lambda *_: None
    )
    p = np.load(tmp_path / "pairs.npy")
    assert p.shape[1] == 2
    assert len(p) > 0
    assert (~data.is_val[p]).all()  # only training rows are mined
    assert summary["walk_reach"]["walks"] > 0
    traj = np.load(tmp_path / "trajectory.npy")
    assert traj.shape == (len(data), 64)
    assert np.isfinite(traj).all()


def test_gather_runs_up_from_the_episode_start_and_weights_the_event(data):
    ep = data.episodes[1]
    node = ep["start"] + 30
    x = train.gather(data, np.array([node, data.episodes[0]["start"]]))
    n = ep["n_steps"]
    assert x["valid"].shape == (2, n)
    assert x["node"].tolist() == [30, 0]
    w = x["weight"][0]
    assert (w[:30] == 0).all()  # run-up: no action loss before the node
    assert w[30] == pytest.approx(train.RAMP_START)
    assert w[n - 1] == pytest.approx(train.EVENT_WEIGHT)  # ramp 1 at the end, x3 in the event
    last = n - train.EVENT_STEPS
    assert w[last] / w[last - 1] > 2.5  # the jump into the event window
    grad = x["grad"][0]
    assert not grad[: 30 - train.MEMORY_GRAD_STEPS].any()
    assert grad[30 - train.MEMORY_GRAD_STEPS :].all()


def test_memory_at_the_node_depends_on_the_run_up(data):
    torch.manual_seed(0)
    policy = MemoryPolicy(PolicyConfig(layers=1, width=32, heads=2, memory_dim=16)).eval()
    node = data.episodes[0]["start"] + 40
    x = train.to_device(train.gather(data, np.array([node])), "cpu")
    with torch.no_grad():
        _, m1 = train.unroll(policy, x, 60)
        x["vision"][:, :10] = 0  # change only the run-up, far before the gradient window
        _, m2 = train.unroll(policy, x, 60)
    assert not torch.allclose(m1, m2)  # memory at the node carries the run-up


def test_no_gradient_before_the_memory_window(data, monkeypatch):
    monkeypatch.setattr(train, "MEMORY_GRAD_STEPS", 5)
    torch.manual_seed(0)
    policy = MemoryPolicy(PolicyConfig(layers=1, width=32, heads=2, memory_dim=16))
    node = data.episodes[0]["start"] + 40
    x = train.to_device(train.gather(data, np.array([node])), "cpu")
    x["vision"].requires_grad_(True)
    loss, m = train.unroll(policy, x, 60)
    (loss.sum() + m.sum()).backward()
    g = x["vision"].grad[0].abs().sum((1, 2))
    assert (g[:35] == 0).all()  # before node - 5: the run-up passes no gradient
    assert (g[35:41] > 0).all()  # memory building and the node itself


@pytest.mark.parametrize("arm", train.ARMS)
def test_training_runs_and_learns(data, arm, monkeypatch):
    monkeypatch.setattr(train, "BATCH", 8)
    rows = np.flatnonzero(~data.is_val)
    fake_pairs = np.stack([rows[::50][:10], rows[25::50][:10]], 1)
    _policy, s = train.run(
        data, arm, fake_pairs if arm == "graph" else None, 0, "cpu", steps=30, log=lambda *_: None
    )
    assert s["curve"][-1]["bc"] < s["curve"][0]["bc"]  # it learns the goal-and-look action
    if arm == "graph":
        assert s["curve"][0]["memory_loss"] > 0  # the pair loss is active


def test_sampler_weights(data, monkeypatch):
    rows = np.flatnonzero(~data.is_val)
    p = np.stack([rows[:5], rows[100:105]], 1)
    ends = np.array([rows[0], rows[300]])
    assert (train.Sampler(data, "graph", p, 0).weight(ends) == 1).all()  # off (U54)
    monkeypatch.setattr(train, "IMPORTANCE_WEIGHTS", True)
    w = train.Sampler(data, "graph", p, 0).weight(ends)
    assert w[1] == pytest.approx(1.0)
    assert w[0] < 1.0


def test_memory_is_used_across_steps():
    torch.manual_seed(0)
    policy = MemoryPolicy(PolicyConfig(layers=1, width=32, heads=2, memory_dim=16)).eval()
    vision, goal = torch.randn(2, 145, 256), torch.randn(2, 1024)
    empty = torch.zeros(2, HISTORY, 16), torch.zeros(2, HISTORY, dtype=torch.bool)
    full = torch.randn(2, HISTORY, 16), torch.ones(2, HISTORY, dtype=torch.bool)
    with torch.no_grad():
        a, _, _ = policy.step(vision, goal, *empty)
        b, _, _ = policy.step(vision, goal, *full)
        c, _, _ = policy.step(
            vision, goal, torch.randn(2, HISTORY, 16), empty[1]
        )  # masked: ignored
    assert not torch.allclose(a, b)
    assert torch.allclose(a, c, atol=1e-5)


def test_live_agent_steps_slots_with_their_own_memory(tmp_path, monkeypatch):
    import mcgnn.features.encoders as encoders
    import mcgnn.features.grid as grid
    from mcgnn.gct.live import MemoryAgent

    cfg = PolicyConfig(layers=1, width=32, heads=2, memory_dim=16)
    policy = MemoryPolicy(cfg)
    torch.save(
        {
            "kind": "gct_memory",
            "config": cfg.__dict__,
            "policy": policy.state_dict(),
            "pca": {
                "mean": np.zeros(1024, np.float32),
                "basis": np.eye(1024, 256, dtype=np.float32),
            },
            "goals": {"events": ["kill_entity:sheep"], "vectors": np.ones((1, 1024), np.float32)},
        },
        tmp_path / "policy.pt",
    )
    monkeypatch.setattr(encoders, "FrozenEncoder", lambda *a, **k: None)
    monkeypatch.setattr(
        grid, "grid_tokens", lambda enc, frames: torch.randn(len(frames), 145, 1024)
    )
    agent = MemoryAgent(tmp_path / "policy.pt", "dinov3_vitl", torch.device("cpu"), 1.0)
    agent.start(0, "kill_entity:sheep", 1)
    agent.start(3, "kill_entity:sheep", 2)
    frames = {s: np.zeros((360, 640, 3), np.uint8) for s in (0, 3)}
    out = agent.act(frames)
    assert sorted(out) == [0, 3]
    assert all(len(a) == 4 for a in out.values())
    assert agent.slots[0].filled[0]
    assert not agent.slots[0].filled[1]
    with pytest.raises(KeyError):
        agent.start(1, "kill_entity:zombie", 0)


def test_evaluate_main_registers_the_mining_task():
    from mcgnn.evaluation.agent import Agent
    from mcgnn.evaluation.tasks import TASKS
    from mcgnn.gct import evaluate_main
    from mcgnn.gct.live import MemoryAgent
    from mcgnn.stages import evaluate

    assert evaluate.Agent is MemoryAgent
    evaluate.Agent = Agent  # undo the import's patch for the rest of the test session
    assert set(evaluate_main.TASKS_EVALUATED) <= set(TASKS)
    assert TASKS["mine_block:iron_ore"].max_steps == 500


def test_pairs_gate_refuses_pairs_that_do_not_look_alike():
    good = {
        "pairs_cls_cosine": 0.5,
        "random_cls_cosine": 0.0,
        "pairs_traj_cosine": 0.6,
        "random_traj_cosine": 0.8,
    }
    assert pairs.gate(good) == []
    first_real_mining = good | {"pairs_cls_cosine": -0.138, "random_cls_cosine": 0.009}
    assert len(pairs.gate(first_real_mining)) == 1
    assert len(pairs.gate(good | {"pairs_traj_cosine": 0.9})) == 1


def test_only_look_hubs_are_on(data):
    g, summary = graph.build(
        data.cls, data.action_emb, data.goal, data.goal_vectors, data.episode, data.is_val
    )
    assert summary["goal"]["hubs"] == 0
    assert summary["action"]["hubs"] == 0
    assert (g.hubs[:, 1:] == -1).all()
    assert summary["look"]["hubs"] > 0
