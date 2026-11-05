"""Fit the waypoint follower on VPT's own play with hindsight goals (GCSL), and check it uses them.

**Data** (``waypoint.rollouts`` episodes): chunks of ``CHUNK`` ticks. Within a
chunk, goal ticks are packed as STEVE-1 does: the first ``U(GAP)`` ticks after
the chunk's start, each next one ``U(GAP)`` after the last; every tick's goal
is the position at the next goal tick, expressed relative to the player at
that tick (``follower.offsets``), so it changes as the player moves, as it will
when following a planner. Ticks with no later goal tick in the episode are
left out of the loss. A whole chunk's goal is dropped (all zeros) with
probability ``GOAL_DROP`` (classifier-free guidance, decision 20).

**Model**: ``follower.make_follower`` on VPT (``FollowerConfig.weights``: the
decided ``rl-from-foundation-2x``, or another 2x checkpoint);
the loss is VPT's own negative log-likelihood of the action it took (both
heads, as VPT's behavioural cloning). Only LoRA and the goal injection train.

**The gate, offline** (validation episodes, held out by seed): the loss with
the true goal, with a goal taken from another chunk (shuffled), and with no
goal. A follower that uses its goal beats both by at least ``GATE_MARGIN``
nats (fixed 2026-11-05 before the first full run: a 5-step shakeout already
showed "true < shuffled" by 0.001, noise); the script reports the three and
whether that holds. Nothing online is run here.

Shapes: frames ``(B, CHUNK, 128, 128, 3)`` uint8; goal ``(B, CHUNK, 7)``;
actions ``(B, CHUNK, 1)`` int64 per head.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mcgnn.waypoint.follower import GOAL_FEATURES, goal_features, make_follower, offsets
from mcgnn.waypoint.rollouts import fetch_vpt

CHUNK = 64
GAP = (20, 100)  # ticks between packed goals: 1 to 5 seconds
GOAL_DROP = 0.1
GATE_MARGIN = 0.05  # nats per tick the true goal must beat a shuffled goal and no goal by


@dataclass(frozen=True)
class FollowerConfig:
    """Everything that shapes a training run (stored with its result)."""

    steps: int = 1500
    batch: int = 8
    lr: float = 1e-4
    rank: int = 8
    validation_seeds: tuple[int, ...] = (14, 15)
    seed: int = 0
    weights: str = "rl-from-foundation-2x"


def load(folder: Path) -> dict[int, dict[str, np.ndarray]]:
    """Every recorded episode in ``folder``, keyed by its world seed."""
    out = {}
    for path in sorted(folder.glob("seed*.npz")):
        with np.load(path) as f:
            out[int(path.stem[4:])] = {k: f[k] for k in ("frames", "buttons", "camera", "pos")}
    return out


def chunk_goals(pos: np.ndarray, start: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """``(CHUNK, 7)`` goal features and ``(CHUNK,)`` mask for the chunk at ``start``."""
    end = len(pos)
    goal_ticks = []
    g = start + int(rng.integers(*GAP))
    while g < end and g < start + CHUNK + GAP[1]:
        goal_ticks.append(g)
        g += int(rng.integers(*GAP))
    ticks = np.arange(start, start + CHUNK)
    feats = np.zeros((CHUNK, GOAL_FEATURES), np.float32)
    mask = np.zeros(CHUNK, bool)
    for i, t in enumerate(ticks):
        later = [g for g in goal_ticks if g > t]
        if later:
            f, r, dy = offsets(pos[t : t + 1], pos[later[0] : later[0] + 1])
            feats[i] = goal_features(f, r, dy)[0]
            mask[i] = True
    return feats, mask


def sample(episodes, keys, n, rng) -> dict[str, np.ndarray]:
    """``n`` random chunks from the episodes ``keys``: frames, goals, masks and actions."""
    out: dict[str, list[np.ndarray]] = {
        k: [] for k in ("frames", "goal", "mask", "buttons", "camera")
    }
    for _ in range(n):
        ep = episodes[int(rng.choice(keys))]
        start = int(rng.integers(0, len(ep["pos"]) - CHUNK))
        goal, mask = chunk_goals(ep["pos"], start, rng)
        out["frames"].append(ep["frames"][start : start + CHUNK])
        out["goal"].append(goal)
        out["mask"].append(mask)
        out["buttons"].append(ep["buttons"][start : start + CHUNK])
        out["camera"].append(ep["camera"][start : start + CHUNK])
    return {k: np.stack(v) for k, v in out.items()}


def nll(policy, injection, chunks: dict[str, np.ndarray], goal: np.ndarray, device) -> torch.Tensor:
    """Mean negative log-likelihood of the recorded actions over the masked ticks."""
    injection.goal = torch.from_numpy(goal).to(device)
    frames = torch.from_numpy(chunks["frames"]).to(device)
    logits = _pi_logits(policy, frames)
    actions = {
        "buttons": torch.from_numpy(chunks["buttons"]).to(device)[..., None],
        "camera": torch.from_numpy(chunks["camera"]).to(device)[..., None],
    }
    logp = policy.pi_head.logprob(actions, logits)  # (B, T)
    mask = torch.from_numpy(chunks["mask"]).to(device)
    return -(logp * mask).sum() / mask.sum().clamp(min=1)


def _pi_logits(policy, frames: torch.Tensor) -> dict[str, torch.Tensor]:
    """VPT's action logits for ``(B, T, 128, 128, 3)`` frames, from an empty memory.

    The same steps as MineStudio's ``VPTPolicy.forward``, called directly: that
    method catches every exception to open a debugger, which hides the error.
    """
    b, t = frames.shape[:2]
    first = torch.zeros(b, t, dtype=torch.bool, device=frames.device)
    state = policy.initial_state(b)
    (pi_h, _), _ = policy.net({"image": frames}, state, context={"first": first})
    return policy.pi_head(pi_h)


def run(folder: Path, out: Path, cache: Path, cfg: FollowerConfig) -> dict[str, Any]:
    """Train, then the offline gate; writes ``out/result.json`` and ``out/follower.pt``."""
    from minestudio.models.vpt.body import load_vpt_policy

    began = time.time()
    device = "cuda"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng([cfg.seed, 11])
    episodes = load(folder)
    val = [s for s in cfg.validation_seeds if s in episodes]
    train = [s for s in episodes if s not in val]
    model_path, weights_path = fetch_vpt(cache, cfg.weights)
    policy = load_vpt_policy(str(model_path), str(weights_path))
    injection, replaced = make_follower(policy, cfg.rank)
    policy.to(device)  # after the LoRA layers are added, so they move too
    injection.to(device)
    params = [
        p for p in list(policy.parameters()) + list(injection.parameters()) if p.requires_grad
    ]
    optimiser = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    policy.train()
    losses = []
    for _ in range(cfg.steps):
        chunks = sample(episodes, train, cfg.batch, rng)
        goal = chunks["goal"].copy()
        goal[rng.random(cfg.batch) < GOAL_DROP] = 0.0  # goal dropout, per chunk
        loss = nll(policy, injection, chunks, goal, device)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        losses.append(float(loss.detach()))
    policy.eval()
    gate_rng = np.random.default_rng([cfg.seed, 12])
    held = sample(episodes, val, 64, gate_rng)
    shuffled = held["goal"][gate_rng.permutation(len(held["goal"]))]
    with torch.no_grad():
        scores = {
            name: float(
                np.mean(
                    [
                        float(nll(policy, injection, _slice(held, i), g[i : i + 8], device))
                        for i in range(0, 64, 8)
                    ]
                )
            )
            for name, g in (
                ("true_goal", held["goal"]),
                ("shuffled_goal", shuffled),
                ("no_goal", np.zeros_like(held["goal"])),
            )
        }
    result = {
        "config": asdict(cfg),
        "data": str(folder),
        "train_seeds": train,
        "validation_seeds": val,
        "lora_layers": replaced,
        "trainable_parameters": int(sum(p.numel() for p in params)),
        "loss_first_50": float(np.mean(losses[:50])),
        "loss_last_50": float(np.mean(losses[-50:])),
        "validation_nll": scores,
        "gate_margin": GATE_MARGIN,
        "uses_goal": scores["true_goal"] + GATE_MARGIN
        <= min(scores["shuffled_goal"], scores["no_goal"]),
        "seconds": time.time() - began,
    }
    out.mkdir(parents=True, exist_ok=True)
    trained = {k: v for k, v in policy.state_dict().items() if k.endswith((".a", ".b"))}
    torch.save({"lora": trained, "injection": injection.state_dict(), "config": asdict(cfg)},
               out / "follower.pt")  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _slice(chunks: dict[str, np.ndarray], i: int) -> dict[str, np.ndarray]:
    return {k: v[i : i + 8] for k, v in chunks.items()}


if __name__ == "__main__":
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else FollowerConfig.steps
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]),
                         FollowerConfig(steps=steps))))  # fmt: skip
