"""Training the memory policy: the uniform baseline (arm 1) and the graph-mined arm (arm 4).

**Stage A' scheme: run-up, then train to the episode's end** (user, 2026-11-06,
U55). A sample is a **node** ``i`` (a training step) and its whole episode
(a 60 s window that ends at its event):

1. **Run-up**: the policy runs forward from the episode's first step with
   empty memory, exactly as it plays, so the memory at ``i`` is the one it
   would really have. No gradient flows through steps before
   ``i - MEMORY_GRAD_STEPS``.
2. **Memory building** (the user: "we can train in the memory building as
   well"): the ``MEMORY_GRAD_STEPS`` steps before ``i`` carry gradients but no
   action loss, so the memory loss at ``i`` trains how memory is built.
3. **Training** from ``i`` to the episode's end: VPT's behavioural cloning per
   step (button cross-entropy on every tick; camera cross-entropy on ticks
   where the camera moved), weighted by a ramp from ``RAMP_START`` at ``i`` to 1
   at the end (U26, U40), and ×``EVENT_WEIGHT`` on the episode's last
   ``EVENT_STEPS`` steps, where the approach, hits or recipe happen (user: ×3).
   Every sample therefore contains its window's event; stage A's 50-step
   subsequences ending at ``i`` reached the last 2 s only 3.3% of the time.

**The arms** (one variable between them is which nodes are sampled):

- ``uniform`` (arm 1, U22): every node is a uniformly drawn training step; no
  memory loss.
- ``graph``: half of each batch is graph-mined pairs (``gct.pairs``, both
  nodes of a pair in the same batch, A12), half uniform nodes (A2). A **memory
  loss** pushes apart the memories the policy writes at a pair's two nodes
  (U25): ``MEMORY_WEIGHT · relu(cos(m_origin, m_partner))``. Importance
  weights are off (U54): every sample weighs 1.

Both arms take the same number of updates and batch size. Validation loss
(the same scheme, fixed validation nodes) is logged to catch a broken run,
never to choose a checkpoint (U39): the final weights are kept. Stage A's
scheme (subsequences of 50 steps ending at the node) is at commit ``af444a9``.
"""

from __future__ import annotations

import math
import threading
import time
from queue import Queue
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from mcgnn.gct.policy import HISTORY, MemoryPolicy, PolicyConfig

if TYPE_CHECKING:
    from mcgnn.gct.dataset import Dataset

# Per update: BATCH episodes of up to 300 steps run in sequence, so an update is several times
# a stage-A one. 2,000 updates x 12 episodes x ~150 trained steps is about 3.6M supervised
# steps (user, 2026-11-06: "let's match experiment 1's compute"). Experiment 1 itself had
# 2,385 updates and about 2.4M (15 epochs x 10,119 clips x one 16-step window; corrected
# 2026-11-06 from an earlier 3.6M), so this is about 1.5x its supervised steps.
BATCH, STEPS = 12, 2000
MEMORY_GRAD_STEPS = 25  # steps before the node that carry gradients (memory building)
EVENT_STEPS, EVENT_WEIGHT = 25, 3.0  # the last 5 s of an episode, weighted x3 (user)
LR, WARMUP, MIN_LR_FRACTION = 3e-4, 200, 0.1
RAMP_START = 0.5
MEMORY_WEIGHT, BETA = 0.1, 0.5
# Off (user, 2026-11-06, U54): they were a second difference from the baseline and cut an
# origin's loss to a tenth, undoing most of the emphasis the sampling puts on it.
IMPORTANCE_WEIGHTS = False
ARMS = ("uniform", "graph")


class Sampler:
    """The end steps of each batch's subsequences, for one arm (module docstring)."""

    def __init__(self, data: Dataset, arm: str, pairs: np.ndarray | None, seed: int):
        """``pairs``: ``(P, 2)`` dataset rows (graph arm only); ``seed``: its own stream."""
        self.rng = np.random.default_rng([seed, 7])
        self.train_rows = np.flatnonzero(~data.is_val)
        self.arm = arm
        self.pairs = pairs
        if arm == "graph":
            if pairs is None or not len(pairs):
                raise ValueError("the graph arm needs mined pairs")
            # P(i) under the mixed sampler: half from pair ends, half uniform (A2).
            ends, counts = np.unique(pairs.reshape(-1), return_counts=True)
            n = len(self.train_rows)
            self.pair_prob = dict(
                zip(ends.tolist(), (0.5 * counts / counts.sum()).tolist(), strict=False)
            )
            self.uniform_prob = 0.5 / n
            self.n = n
            self.max_weight = (1 / (n * self.uniform_prob)) ** BETA

    def weight(self, rows: np.ndarray) -> np.ndarray:
        """``(B,)`` float32 importance weights of subsequences ending at ``rows`` (A2)."""
        if self.arm == "uniform" or not IMPORTANCE_WEIGHTS:
            return np.ones(len(rows), dtype=np.float32)
        p = np.array([self.uniform_prob + self.pair_prob.get(int(r), 0.0) for r in rows])
        return ((1 / (self.n * p)) ** BETA / self.max_weight).astype(np.float32)

    def batch(self) -> tuple[np.ndarray, int]:
        """``(BATCH,)`` node rows and the number of leading pair slots (pairs interleaved)."""
        if self.arm == "uniform":
            return self.rng.choice(self.train_rows, BATCH), 0
        n_pairs = BATCH // 4  # half the batch: BATCH / 4 pairs of two nodes
        chosen = self.pairs[self.rng.integers(0, len(self.pairs), n_pairs)].reshape(-1)
        rest = self.rng.choice(self.train_rows, BATCH - len(chosen))
        return np.concatenate([chosen, rest]), len(chosen)


def gather(data: Dataset, nodes: np.ndarray) -> dict[str, np.ndarray]:
    """Each node's whole episode, right-padded to the longest (``valid`` marks real steps).

    Also per sample: ``node`` (the node's step in its episode), the loss weight
    of every step (``weight``: 0 before the node, the ramp from the node to the
    end, ×``EVENT_WEIGHT`` on the last ``EVENT_STEPS``) and ``grad`` (True from
    ``MEMORY_GRAD_STEPS`` before the node on).
    """
    b = len(nodes)
    starts = nodes - data.pos[nodes]
    lengths = np.array([data.episodes[data.episode[n]]["n_steps"] for n in nodes])
    t = int(lengths.max())
    steps = np.arange(t)[None]  # (1, T)
    valid = steps < lengths[:, None]
    idx = np.where(valid, starts[:, None] + steps, nodes[:, None])  # padding reads a real row
    flat = idx.reshape(-1)
    node = data.pos[nodes][:, None]
    span = (lengths[:, None] - 1 - node).clip(min=1)
    ramp = RAMP_START + (1 - RAMP_START) * (steps - node) / span
    weight = np.where(valid & (steps >= node), ramp, 0.0)
    weight = np.where(steps >= lengths[:, None] - EVENT_STEPS, weight * EVENT_WEIGHT, weight)
    return {
        "tokens": data.tokens[flat].reshape(b, t, *data.tokens.shape[1:]),
        "scales": data.scales[flat].reshape(b, t, -1),
        "buttons": data.buttons[flat].reshape(b, t, -1).astype(np.int64),
        "camera": data.camera[flat].reshape(b, t, -1).astype(np.int64),
        "goal": data.goal_vectors[data.goal[nodes]],
        "valid": valid,
        "weight": weight.astype(np.float32),
        "grad": valid & (steps >= node - MEMORY_GRAD_STEPS),
        "node": data.pos[nodes].astype(np.int64),
    }


def to_device(batch: dict[str, np.ndarray], device: str) -> dict[str, torch.Tensor]:
    """A gathered batch on ``device``; ``vision`` ``(B, L, 145, 256)`` dequantised."""
    out = {
        k: torch.from_numpy(np.ascontiguousarray(v)).to(device, non_blocking=True)
        for k, v in batch.items()
    }
    out["vision"] = out.pop("tokens").float() * out.pop("scales").float()[..., None]
    return out


def unroll(
    policy: MemoryPolicy, x: dict[str, torch.Tensor], null_camera: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run every episode forward from its start (module docstring).

    Returns the per-sample weighted BC loss ``(B,)`` and the memory each sample
    wrote at its node ``(B, memory_dim)``. Steps before a sample's gradient
    window still run (the run-up) but pass on a detached memory; steps before
    every sample's window run without autograd at all.
    """
    b, length = x["valid"].shape
    history = x["vision"].new_zeros(b, HISTORY, policy.cfg.memory_dim)
    filled = torch.zeros(b, HISTORY, dtype=torch.bool, device=x["valid"].device)
    loss = x["vision"].new_zeros(b)
    at_node = x["vision"].new_zeros(b, policy.cfg.memory_dim)
    first_grad = int(x["grad"].float().argmax(1).min())  # the earliest gradient step in the batch
    for t in range(length):
        with torch.set_grad_enabled(torch.is_grad_enabled() and t >= first_grad):
            logits_b, logits_c, mem = policy.step(x["vision"][:, t], x["goal"], history, filled)
            w = x["weight"][:, t]
            if bool((w > 0).any()):
                nll_b = (
                    nn.functional.cross_entropy(
                        logits_b.flatten(0, 1).float(),
                        x["buttons"][:, t].reshape(-1),
                        reduction="none",
                    )
                    .reshape(b, -1)
                    .mean(1)
                )
                moved = (x["camera"][:, t] != null_camera).float()
                nll_c = nn.functional.cross_entropy(
                    logits_c.flatten(0, 1).float(), x["camera"][:, t].reshape(-1), reduction="none"
                ).reshape(b, -1)
                nll_c = (nll_c * moved).sum(1) / moved.sum(1).clamp(min=1)
                loss = loss + w * (nll_b + nll_c)
            mem = mem.float()
            mem = torch.where(x["grad"][:, t, None], mem, mem.detach())  # run-up: no gradient
            here = x["node"] == t
            at_node = torch.where(here[:, None], mem, at_node)
            ok = x["valid"][:, t, None]
            mem = torch.where(ok, mem, history[:, 0])  # padding (right) keeps the last memory
            history = torch.cat([mem[:, None], history[:, :-1]], 1)
            filled = torch.cat([ok, filled[:, :-1]], 1)
    return loss / x["weight"].sum(1).clamp(min=1e-6), at_node


def _lr(step: int, total: int) -> float:
    warmup = min(WARMUP, total // 10)
    if step < warmup:
        return LR * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return LR * (MIN_LR_FRACTION + (1 - MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress)))


def _prefetch(data: Dataset, sampler: Sampler, steps: int) -> Queue:
    """Batches gathered on a background thread, in order (the sampler is used only there)."""
    q: Queue = Queue(maxsize=3)

    def work() -> None:
        for _ in range(steps):
            nodes, n_pair = sampler.batch()
            q.put((gather(data, nodes), sampler.weight(nodes), n_pair))

    threading.Thread(target=work, daemon=True).start()
    return q


def run(
    data: Dataset,
    arm: str,
    pairs: np.ndarray | None,
    seed: int,
    device: str,
    steps: int = STEPS,
    log=print,
) -> tuple[MemoryPolicy, dict[str, Any]]:
    """Train one arm with one seed; returns the final policy and a summary with the loss curve."""
    from mcgnn.actions import VPTActionCodec

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    torch.manual_seed(seed)
    null_camera = VPTActionCodec().null_camera_index
    policy = MemoryPolicy(
        PolicyConfig(token_dim=data.tokens.shape[-1], goal_dim=data.goal_vectors.shape[1])
    ).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=0.05)
    sampler = Sampler(data, arm, pairs, seed)
    val_rows = np.flatnonzero(data.is_val)
    val_nodes = np.random.default_rng([seed, 9]).choice(
        val_rows, min(48, len(val_rows)), replace=False
    )
    batches = _prefetch(data, sampler, steps)
    started, curve = time.time(), []
    for step in range(steps):
        batch, weight, n_pair = batches.get()
        for g in opt.param_groups:
            g["lr"] = _lr(step, steps)
        x = to_device(batch, device)
        with torch.autocast(
            "cuda" if device.startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda"),
        ):
            per_seq, at_node = unroll(policy, x, null_camera)
        w = torch.from_numpy(weight).to(device)
        bc = (w * per_seq).sum() / w.sum()
        memory_loss = per_seq.new_zeros(())
        if n_pair:
            e = nn.functional.normalize(at_node[:n_pair].float(), dim=-1).reshape(
                -1, 2, at_node.shape[-1]
            )
            memory_loss = torch.relu((e[:, 0] * e[:, 1]).sum(-1)).mean()
        loss = bc + MEMORY_WEIGHT * memory_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            row = {
                "step": step,
                "bc": float(bc.detach()),
                "memory_loss": float(memory_loss.detach()),
                "seconds": round(time.time() - started, 1),
            }
            if step % 500 == 0 or step == steps - 1:
                row["val_bc"] = validate(policy, data, val_nodes, null_camera, device)
            curve.append(row)
            log(f"train {arm} seed {seed}: {row}")
    return policy.eval(), {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "curve": curve,
        "seconds": round(time.time() - started, 1),
    }


@torch.no_grad()
def validate(
    policy: MemoryPolicy, data: Dataset, nodes: np.ndarray, null_camera: int, device: str
) -> float:
    """Mean weighted BC loss on fixed validation nodes (a health check, not a selector)."""
    policy.eval()
    out = []
    for i in range(0, len(nodes), BATCH):
        x = to_device(gather(data, nodes[i : i + BATCH]), device)
        with torch.autocast(
            "cuda" if device.startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda"),
        ):
            per_seq, _ = unroll(policy, x, null_camera)
        out.append(per_seq.float().cpu())
    policy.train()
    return float(torch.cat(out).mean())
