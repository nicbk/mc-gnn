"""Behaviour cloning of the move-edge decisions (C5) for one arm and seed.

**Data** (``Table``): the decisions of the training split (``features``); a
sample's node vectors are its 47 crops' item codes (their codes' centres, ``items``), its goal
the Qwen3-Embedding vector of a task text: the episode's own paraphrase or the template
(``recipes.task_text``), each with probability ½ (evaluation uses the template).

**Optimisation** (agent's choice): AdamW, learning rate ``LR`` with linear
warm-up over ``WARMUP`` steps and cosine decay, weight decay 0.01, batch
``BATCH``, ``STEPS`` steps, gradient norm clipped at 1. Each run draws from its
own generators, derived from the seed (sampling, goal choice, initialisation).

**Validation** every ``EVAL_EVERY`` steps and at the end, on the validation
split with the template text: the share of decisions whose source (or stop)
and target are both right, a put-down's or output's target counting as right
when it is any empty player slot (``move_acc``, ``evaluate``). Gate 4 needs it ≥ 90% (arm 1, the
no-position floor, is exempt).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from mcgnn.crafting.arms import ARMS, build, count
from mcgnn.crafting.graph import Thresholds, empty
from mcgnn.crafting.items import Items
from mcgnn.crafting.layout import HOTBAR, INVENTORY, N_SLOTS, ROLES
from mcgnn.crafting.recipes import all_recipes, task_text

if TYPE_CHECKING:
    from pathlib import Path

LR, WARMUP, BATCH, STEPS, EVAL_EVERY = 3e-4, 200, 64, 4000, 500


@dataclass
class Table:
    """The decision table in memory (``features.build`` / ``encode`` outputs)."""

    crop: np.ndarray  # (D, N_NODES) int32
    source: np.ndarray  # (D,) int64, -1 stop
    target: np.ndarray  # (D,)
    split: np.ndarray  # (D,) 0 train, 1 val, 2 held out
    recipe: np.ndarray  # (D,)
    episode: np.ndarray  # (D,)
    codes: np.ndarray  # (U,) int64 each unique crop's item code
    items: Items  # the codes' centres and the output slot's rule
    own_goal: np.ndarray  # (D,) row of ``goals`` with the episode's own task text
    template_goal: np.ndarray  # (D,) row of ``goals`` with the template
    goals: torch.Tensor  # (G, 1024) float32
    texts: list[str]


def load(table: Path, embed=None) -> Table:
    """Read the table and embed every task text once (cached as ``goals.npz``)."""
    d = np.load(table / "decisions.npz")
    tasks = {int(k): v for k, v in json.loads((table / "tasks.json").read_text()).items()}
    recipes = all_recipes()
    texts = sorted(set(tasks.values()) | {task_text(r) for r in recipes})
    cache = table / "goals.npz"
    if cache.exists() and list(np.load(cache)["texts"]) == texts:
        vectors = np.load(cache)["vectors"]
    else:
        if embed is None:
            from mcgnn.text_embedding import embed
        vectors = embed(texts)
        np.savez(cache, texts=np.array(texts), vectors=vectors)
    index = {t: i for i, t in enumerate(texts)}
    return Table(
        crop=d["crop"], source=d["source"], target=d["target"], split=d["split"],
        recipe=d["recipe"], episode=d["episode"],
        # Each crop's item code (``items``); a node's vector is its code's centre (``batch``).
        codes=np.load(table / "codes.npy"),
        items=Items.load(table / "items.npz"),
        own_goal=np.array([index[tasks[int(e)]] for e in d["episode"]]),
        template_goal=np.array([index[task_text(recipes[r])] for r in d["recipe"]]),
        goals=torch.from_numpy(vectors.astype(np.float32)), texts=texts,
    )  # fmt: skip


def batch(
    t: Table, rows: np.ndarray, goal_rows: np.ndarray, device: str
) -> dict[str, torch.Tensor]:
    """Gather ``rows`` of ``t`` onto ``device``.

    ``vectors`` ``(B, N_NODES, D)`` float, ``goal`` ``(B, TEXT_DIM)``, ``source`` and ``target``
    ``(B,)``.
    """
    codes = t.items.output_rule(t.codes[t.crop[rows]])  # (B, N_NODES)
    return {
        "vectors": torch.from_numpy(t.items.centres[codes]).float().to(device),
        "goal": t.goals[torch.from_numpy(goal_rows)].to(device),
        "source": torch.from_numpy(t.source[rows]).to(device),
        "target": torch.from_numpy(t.target[rows]).to(device),
    }


@torch.no_grad()
def evaluate(policy, t: Table, rows: np.ndarray, device: str, th: Thresholds) -> dict[str, float]:
    """Decision accuracy on ``rows`` with the template text (module docstring).

    ``move_acc`` (gate 4): the source (or stop) is right and the target is right,
    where a target in the inventory or hotbar (a put-down, or taking the output)
    is right when it is any empty inventory or hotbar slot: the script puts
    stacks down in an arbitrary empty slot (never back where they came from, 0 of
    2,071 put-downs), so only "empty" can be learned, and it is all the game
    needs. ``exact_move_acc`` also asks for the script's own slot.
    """
    policy.eval()
    right, exact, n = 0, 0, 0
    player = torch.as_tensor(np.isin(ROLES[:N_SLOTS], (INVENTORY, HOTBAR)), device=device)
    for i in range(0, len(rows), 256):
        r = rows[i : i + 256]
        b = batch(t, r, t.template_goal[r], device)
        src, tgt = policy.decide(b["vectors"], b["goal"])
        same_src = src == b["source"]
        is_stop = b["source"] < 0
        tgt_c = tgt.clamp(min=0)
        free = empty(b["vectors"], th)[torch.arange(len(r)), tgt_c] & player[tgt_c]
        wants_free = player[b["target"].clamp(min=0)] & ~is_stop
        ok_target = (tgt == b["target"]) | (wants_free & free)
        right += int((same_src & (is_stop | ok_target)).sum())
        exact += int((same_src & (is_stop | (tgt == b["target"]))).sum())
        n += len(r)
    policy.train()
    return {"move_acc": right / max(n, 1), "exact_move_acc": exact / max(n, 1)}


def run(t: Table, arm: str, seed: int, th: Thresholds, device: str = "cpu", steps: int = STEPS,
        log=print) -> tuple[torch.nn.Module, dict]:  # fmt: skip
    """Train one arm; returns the policy and its record."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    torch.manual_seed(seed)  # initialisation
    policy = build(arm, th).to(device)
    rng = np.random.default_rng([seed, 11])  # sampling and goal choice
    train_rows = np.flatnonzero(t.split == 0)
    val_rows = np.flatnonzero(t.split == 1)
    opt = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
        ),
    )
    curve, t0 = [], time.time()
    for step in range(steps):
        rows = rng.choice(train_rows, BATCH)
        own = rng.random(BATCH) < 0.5
        goal_rows = np.where(own, t.own_goal[rows], t.template_goal[rows])
        b = batch(t, rows, goal_rows, device)
        loss, stats = policy.loss(b["vectors"], b["goal"], b["source"], b["target"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % EVAL_EVERY == 0 or step + 1 == steps:
            point = {"step": step + 1, "loss": round(float(loss), 4),
                     **{k: round(float(v), 4) for k, v in stats.items()},
                     **evaluate(policy, t, val_rows, device, th),
                     "seconds": round(time.time() - t0)}  # fmt: skip
            curve.append(point)
            log(json.dumps({"arm": arm, "seed": seed, **point}))
    record = {"arm": arm, "seed": seed, "parameters": count(policy), "steps": steps, "batch": BATCH,
              "lr": LR, "train_decisions": len(train_rows), "val_decisions": len(val_rows),
              "curve": curve, "val_move_acc": curve[-1]["move_acc"], "device": device,
              "torch": torch.__version__, "seconds": round(time.time() - t0)}  # fmt: skip
    return policy, record
