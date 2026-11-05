"""The graph-contrastive pipeline end to end on small synthetic data (CPU, a few steps each)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mcgnn.gct import graph, mining, pairs, train
from mcgnn.gct.dataset import Dataset
from mcgnn.gct.policy import HISTORY, MemoryPolicy, PolicyConfig, grid_distance_buckets
from mcgnn.gct.walks import Walker

if TYPE_CHECKING:
    from pathlib import Path


def make_dataset(root: Path, episodes: int = 30, steps: int = 60, seed: int = 0) -> Dataset:
    """Episodes drifting between 6 looks; goal and look decide the actions (something to learn)."""
    rng = np.random.default_rng(seed)
    n = episodes * steps
    centres = rng.normal(size=(6, 1024)).astype(np.float32) * 3
    look = np.repeat(rng.integers(0, 6, (episodes, steps // 10)), 10, axis=1).reshape(-1)
    cls = centres[look] + rng.normal(size=(n, 1024)).astype(np.float32)
    goal_of_ep = rng.integers(0, 3, episodes)
    eps = [
        {
            "clip_id": f"c{i}",
            "event": f"e:{goal_of_ep[i]}",
            "goal": int(goal_of_ep[i]),
            "is_val": i % 6 == 5,
            "start": i * steps,
            "n_steps": steps,
        }
        for i in range(episodes)
    ]
    goal = np.repeat(goal_of_ep, steps)
    buttons = np.repeat((goal * 7 + look)[:, None], 4, 1).astype(np.int16)
    camera = np.full((n, 4), 60, dtype=np.int16)
    action_emb = rng.normal(size=(n, 88)).astype(np.float32) * 0.1 + goal[:, None]
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "cls.npy", cls.astype(np.float16))
    np.save(root / "action_emb.npy", action_emb)
    np.save(root / "buttons.npy", buttons)
    np.save(root / "camera.npy", camera)
    np.save(root / "tokens.npy", rng.integers(-100, 100, (n, 145, 256), dtype=np.int8))
    np.save(root / "token_scales.npy", np.full((n, 145), 0.01, dtype=np.float16))
    np.savez(
        root / "goals.npz",
        events=np.array(["e:0", "e:1", "e:2"]),
        texts=np.array(["a", "b", "c"]),
        vectors=rng.normal(size=(3, 1024)).astype(np.float32),
    )
    (root / "episodes.json").write_text(json.dumps(eps))
    return Dataset(root, tokens="memory")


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
    assert summary["look"]["hubs"] >= 2  # the 6 synthetic looks are found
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


def test_gather_pads_at_episode_start(data, monkeypatch):
    monkeypatch.setattr(train, "LENGTH", 10)
    ends = np.array([data.episodes[0]["start"] + 3, data.episodes[1]["start"] + 20])
    x = train.gather(data, ends)
    assert x["valid"][0].sum() == 4
    assert x["valid"][0, -4:].all()
    assert not x["valid"][0, :6].any()
    assert x["valid"][1].all()
    assert (x["rank"][0, -1], x["rank"][1, -1]) == (3, 9)


@pytest.mark.parametrize("arm", train.ARMS)
def test_training_runs_and_learns(data, arm, monkeypatch):
    monkeypatch.setattr(train, "LENGTH", 8)
    monkeypatch.setattr(train, "BATCH", 8)
    rows = np.flatnonzero(~data.is_val)
    fake_pairs = np.stack([rows[::50][:10], rows[25::50][:10]], 1)
    _policy, s = train.run(
        data, arm, fake_pairs if arm == "graph" else None, 0, "cpu", steps=30, log=lambda *_: None
    )
    assert s["curve"][-1]["bc"] < s["curve"][0]["bc"]  # it learns the goal-and-look action
    if arm == "graph":
        assert s["curve"][0]["memory_loss"] > 0  # the pair loss is active


def test_sampler_weights_downweight_pair_ends(data):
    rows = np.flatnonzero(~data.is_val)
    p = np.stack([rows[:5], rows[100:105]], 1)
    s = train.Sampler(data, "graph", p, 0)
    w = s.weight(np.array([rows[0], rows[300]]))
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
