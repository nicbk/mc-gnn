"""Training the memory policy: the uniform baseline (arm 1) and the graph-mined arm (arm 4).

**Sequence training with consistent memory** (U24). A sample is a
subsequence of one episode, ``LENGTH`` steps (10 s) ending at a chosen step
(shorter at an episode's start). It runs forward in time from empty memory,
each step reading the memories the policy itself wrote at the steps before
(backpropagation through the whole subsequence).

**Loss per step**: VPT's behavioural cloning (button cross-entropy on every
tick; camera cross-entropy on ticks where the camera moved), weighted by a
linear ramp from ``RAMP_START`` (0.5) at the subsequence's first step to 1 at
its end (U26, U40: later steps count more, and "we do need good loss signal
across the subsequence, regardless"; A11: early steps have little memory).

**The arms** (U22, stage A; one variable between them is the sampling):

- ``uniform`` (arm 1, U22): every subsequence ends at a uniformly drawn
  training step; no memory loss.
- ``graph`` (arm 4): each batch is half graph-mined pairs and half uniform
  ends (A2). A pair (origin, partner; ``gct.pairs``) puts both subsequences
  in the same batch (A12), and a **memory loss** pushes apart their end
  memories (U25): ``MEMORY_WEIGHT · relu(cos(m_origin, m_partner))``, the
  agent's form (U40). Prioritised-replay importance weights
  ``(1 / (N · P(i)))^BETA`` (A2) are implemented but **off** (``IMPORTANCE_WEIGHTS``,
  U54): every sample weighs 1 in both arms.

Both arms take the same number of updates, batch size and length, so they
see the same number of supervised steps. Validation loss is logged to catch a
broken run, never to choose a checkpoint (U39): the final weights are kept.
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

LENGTH, BATCH, STEPS = 50, 32, 3000  # 0.8 s per update on an L4 (2026-11-05 shakeout)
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
        """``(BATCH,)`` end rows and the number of leading pair slots (pairs interleaved)."""
        if self.arm == "uniform":
            return self.rng.choice(self.train_rows, BATCH), 0
        n_pairs = BATCH // 4  # half the batch: BATCH / 4 pairs of two
        chosen = self.pairs[self.rng.integers(0, len(self.pairs), n_pairs)].reshape(-1)
        rest = self.rng.choice(self.train_rows, BATCH - len(chosen))
        return np.concatenate([chosen, rest]), len(chosen)


def gather(data: Dataset, ends: np.ndarray) -> dict[str, np.ndarray]:
    """Subsequences ending at ``ends``, left-padded to ``LENGTH`` (``valid`` marks real steps)."""
    b = len(ends)
    starts = np.maximum(ends - LENGTH + 1, ends - data.pos[ends])
    raw = np.arange(LENGTH)[None] + (ends - LENGTH + 1)[:, None]  # (B, L), may precede the episode
    valid = raw >= starts[:, None]
    idx = np.where(valid, raw, ends[:, None])  # padding reads a real row; its loss weight is 0
    flat = idx.reshape(-1)
    return {
        "tokens": data.tokens[flat].reshape(b, LENGTH, *data.tokens.shape[1:]),
        "scales": data.scales[flat].reshape(b, LENGTH, -1),
        "buttons": data.buttons[flat].reshape(b, LENGTH, -1).astype(np.int64),
        "camera": data.camera[flat].reshape(b, LENGTH, -1).astype(np.int64),
        "goal": data.goal_vectors[data.goal[ends]],
        "valid": valid,
        "rank": np.cumsum(valid, 1) - 1,  # step number within the real subsequence
        "length": valid.sum(1),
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
    """Run the subsequences forward; per-subsequence weighted BC loss ``(B,)`` and end memories."""
    b, length = x["valid"].shape
    m = policy.cfg.memory_dim
    history = x["vision"].new_zeros(b, HISTORY, m)
    filled = torch.zeros(b, HISTORY, dtype=torch.bool, device=x["valid"].device)
    loss = x["vision"].new_zeros(b)
    weights = (
        RAMP_START
        + (1 - RAMP_START) * x["rank"].float() / (x["length"][:, None] - 1).clamp(min=1).float()
    )
    weights = weights * x["valid"]
    for t in range(length):
        logits_b, logits_c, mem = policy.step(x["vision"][:, t], x["goal"], history, filled)
        nll_b = (
            nn.functional.cross_entropy(
                logits_b.flatten(0, 1).float(), x["buttons"][:, t].reshape(-1), reduction="none"
            )
            .reshape(b, -1)
            .mean(1)
        )
        moved = (x["camera"][:, t] != null_camera).float()
        nll_c = nn.functional.cross_entropy(
            logits_c.flatten(0, 1).float(), x["camera"][:, t].reshape(-1), reduction="none"
        ).reshape(b, -1)
        nll_c = (nll_c * moved).sum(1) / moved.sum(1).clamp(min=1)
        loss = loss + weights[:, t] * (nll_b + nll_c)
        ok = x["valid"][:, t, None]
        mem = torch.where(ok, mem.float(), history[:, 0])
        history = torch.cat([mem[:, None], history[:, :-1]], 1)
        filled = torch.cat([ok, filled[:, :-1]], 1)  # padding is only ever on the left
    return loss / weights.sum(1).clamp(min=1e-6), history[:, 0]


def _lr(step: int) -> float:
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * (MIN_LR_FRACTION + (1 - MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress)))


def _prefetch(data: Dataset, sampler: Sampler, steps: int) -> Queue:
    """Batches gathered on a background thread, in order (the sampler is used only there)."""
    q: Queue = Queue(maxsize=3)

    def work() -> None:
        for _ in range(steps):
            ends, n_pair = sampler.batch()
            q.put((gather(data, ends), sampler.weight(ends), n_pair))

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
    val_rows = np.flatnonzero(data.is_val & (data.pos >= LENGTH - 1))
    val_ends = np.random.default_rng([seed, 9]).choice(
        val_rows, min(256, len(val_rows)), replace=False
    )
    batches = _prefetch(data, sampler, steps)
    started, curve = time.time(), []
    for step in range(steps):
        batch, weight, n_pair = batches.get()
        for g in opt.param_groups:
            g["lr"] = _lr(step)
        x = to_device(batch, device)
        with torch.autocast(
            "cuda" if device.startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda"),
        ):
            per_seq, ends = unroll(policy, x, null_camera)
        w = torch.from_numpy(weight).to(device)
        bc = (w * per_seq).sum() / w.sum()
        memory_loss = per_seq.new_zeros(())
        if n_pair:
            e = nn.functional.normalize(ends[:n_pair].float(), dim=-1).reshape(
                -1, 2, ends.shape[-1]
            )
            memory_loss = torch.relu((e[:, 0] * e[:, 1]).sum(-1)).mean()
        loss = bc + MEMORY_WEIGHT * memory_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            row = {
                "step": step,
                "bc": float(bc),
                "memory_loss": float(memory_loss),
                "seconds": round(time.time() - started, 1),
            }
            if step % 1000 == 0 or step == steps - 1:
                row["val_bc"] = validate(policy, data, val_ends, null_camera, device)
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
    policy: MemoryPolicy, data: Dataset, ends: np.ndarray, null_camera: int, device: str
) -> float:
    """Mean weighted BC loss on fixed validation subsequences (a health check, not a selector)."""
    policy.eval()
    out = []
    for i in range(0, len(ends), BATCH):
        x = to_device(gather(data, ends[i : i + BATCH]), device)
        with torch.autocast(
            "cuda" if device.startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda"),
        ):
            per_seq, _ = unroll(policy, x, null_camera)
        out.append(per_seq.float().cpu())
    policy.train()
    return float(torch.cat(out).mean())
