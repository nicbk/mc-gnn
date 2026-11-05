"""The trajectory encoder (U8-U11, U35, U36): a memory embedding per step, frozen once trained.

"Not meant to be used for a policy nor can we expect it to be performant": its
purpose, through an information bottleneck, is to "capture some notion of
trajectory similarity from the data" (U8). At step ``t`` of an episode it

- reads the step's full inputs (DINOv3 CLS and the action embedding), the
  task's text vector (U36) and its own **previous memory embeddings at 0.2 s
  intervals over the past 5 s** (25 of them; U9 adapted to 5 Hz, U35);
- outputs **one memory embedding** ``m_t`` (``BOTTLENECK`` = 64 numbers, U41,
  the agent's choice);
- from ``m_t`` alone predicts **the next five steps' actions** (U10, "t + 5",
  five 5 Hz steps; each step's 4 ticks of 20 keys and camera) and **the DINOv3
  CLS 3 s ahead** (15 steps; U10: "forces the model to try and learn some
  longer-term reasoning into the current memory").

Training runs whole episodes forward in time, so memory is built exactly as at
inference; gradients are truncated every ``TBPTT`` steps. Losses: binary
cross-entropy on keys, squared error on the (scaled) camera, and 1 - cosine
on the future CLS (centred by the training mean); targets past an episode's
end are masked. Sizes are the agent's choice (2026-11-05).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from mcgnn.gct.dataset import Dataset

BOTTLENECK = 64
HISTORY = 25  # previous memories: every 0.2 s over the past 5 s
FUTURE_ACTIONS = 5  # steps
FUTURE_CLS = 15  # steps (3 s)
WIDTH, LAYERS, HEADS = 256, 2, 4
TBPTT = 50
KEYS, TICKS = 20, 4


class TrajectoryEncoder(nn.Module):
    """One step of the encoder; ``step`` is called once per 5 Hz step (module docstring)."""

    def __init__(self, cls_dim: int, action_dim: int, goal_dim: int):
        """Input widths: CLS (1024), action embedding (88), goal text (1024)."""
        super().__init__()
        self.cls_in = nn.Linear(cls_dim, WIDTH)
        self.action_in = nn.Linear(action_dim, WIDTH)
        self.goal_in = nn.Linear(goal_dim, WIDTH)
        self.memory_in = nn.Linear(BOTTLENECK, WIDTH)
        self.age = nn.Parameter(torch.zeros(HISTORY, WIDTH))  # which past slot a memory is in
        self.out_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        layer = nn.TransformerEncoderLayer(
            WIDTH, HEADS, 4 * WIDTH, 0.0, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.to_memory = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, BOTTLENECK))
        self.action_head = nn.Sequential(
            nn.Linear(BOTTLENECK, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, FUTURE_ACTIONS * TICKS * (KEYS + 2)),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(BOTTLENECK, WIDTH), nn.GELU(), nn.Linear(WIDTH, cls_dim)
        )

    def step(
        self,
        cls: torch.Tensor,
        action: torch.Tensor,
        goal: torch.Tensor,
        history: torch.Tensor,
        filled: torch.Tensor,
    ) -> torch.Tensor:
        """One step → ``(B, 64)`` memory.

        Args:
            cls: ``(B, 1024)`` centred CLS.
            action: ``(B, 88)`` action embedding.
            goal: ``(B, 1024)`` task text vector.
            history: ``(B, 25, 64)`` previous memories, newest first.
            filled: ``(B, 25)`` bool, False where a slot has no memory yet.
        """
        b = len(cls)
        current = (self.cls_in(cls) + self.action_in(action))[:, None]
        tokens = torch.cat(
            [
                self.out_token.expand(b, -1, -1),
                self.goal_in(goal)[:, None],
                current,
                self.memory_in(history) + self.age,
            ],
            1,
        )
        pad = torch.cat([torch.zeros(b, 3, dtype=torch.bool, device=cls.device), ~filled], 1)
        return self.to_memory(self.body(tokens, src_key_padding_mask=pad)[:, 0])


def _episode_batches(data: Dataset, episodes: list[int], batch: int, rng: np.random.Generator):
    order = rng.permutation(episodes)
    for i in range(0, len(order), batch):
        yield order[i : i + batch]


def _gather(
    data: Dataset, eps: np.ndarray, cls_mean: np.ndarray, device: str
) -> dict[str, torch.Tensor]:
    """Episode-major arrays ``(B, T, ...)`` for episodes ``eps``, padded to the longest."""
    lengths = [data.episodes[e]["n_steps"] for e in eps]
    t = max(lengths)
    cls = np.zeros((len(eps), t, data.cls.shape[1]), dtype=np.float32)
    act = np.zeros((len(eps), t, data.action_emb.shape[1]), dtype=np.float32)
    valid = np.zeros((len(eps), t), dtype=bool)
    for i, e in enumerate(eps):
        s, n = data.episodes[e]["start"], lengths[i]
        cls[i, :n] = data.cls[s : s + n].astype(np.float32) - cls_mean
        act[i, :n] = data.action_emb[s : s + n]
        valid[i, :n] = True
    goal = data.goal_vectors[[data.episodes[e]["goal"] for e in eps]]
    to = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return {"cls": to(cls), "action": to(act), "valid": to(valid), "goal": to(goal)}


def _losses(model: TrajectoryEncoder, memory: torch.Tensor, x: dict, t: int) -> torch.Tensor:
    """Prediction losses of the memories ``(B, 64)`` made at step ``t``; masked past the end."""
    b, horizon = len(memory), x["valid"].shape[1]
    pred = model.action_head(memory).reshape(b, FUTURE_ACTIONS, TICKS, KEYS + 2)
    total, count = memory.new_zeros(()), 0
    for k in range(FUTURE_ACTIONS):
        if t + 1 + k >= horizon:
            break
        target = x["action"][:, t + 1 + k].reshape(b, TICKS, KEYS + 2)
        ok = x["valid"][:, t + 1 + k]
        if ok.any():
            keys = nn.functional.binary_cross_entropy_with_logits(
                pred[ok, k, :, :KEYS], target[ok, :, :KEYS]
            )
            cam = (pred[ok, k, :, KEYS:] - target[ok, :, KEYS:]).pow(2).mean()
            total, count = total + keys + cam, count + 1
    if t + FUTURE_CLS < horizon:
        ok = x["valid"][:, t + FUTURE_CLS]
        if ok.any():
            cos = nn.functional.cosine_similarity(
                model.cls_head(memory[ok]), x["cls"][ok, t + FUTURE_CLS], dim=-1
            )
            total, count = total + (1 - cos).mean(), count + 1
    return total / max(count, 1)


def run_episodes(
    model: TrajectoryEncoder, x: dict, train: bool, opt=None
) -> tuple[torch.Tensor, float]:
    """Run episodes ``x`` forward in time; returns ``(B, T, 64)`` memories and the mean loss.

    With ``train``, steps the optimiser every ``TBPTT`` steps (truncated
    backpropagation through time).
    """
    b, horizon = x["valid"].shape
    dev = x["valid"].device
    history = torch.zeros(b, HISTORY, BOTTLENECK, device=dev)
    filled = torch.zeros(b, HISTORY, dtype=torch.bool, device=dev)
    memories, losses, chunk = [], [], []
    for t in range(horizon):
        m = model.step(x["cls"][:, t], x["action"][:, t], x["goal"], history, filled)
        m = torch.where(x["valid"][:, t, None], m, torch.zeros_like(m))
        memories.append(m.detach())
        chunk.append(_losses(model, m, x, t))
        history = torch.cat([m[:, None], history[:, :-1]], 1)
        filled = torch.cat([x["valid"][:, t, None], filled[:, :-1]], 1)
        if len(chunk) == TBPTT or t == horizon - 1:
            loss = torch.stack(chunk).mean()
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                history = history.detach()
            losses.append(float(loss.detach()))
            chunk = []
    return torch.stack(memories, 1), float(np.mean(losses))


def fit_and_embed(
    data: Dataset, device: str, epochs: int = 8, batch: int = 128, seed: int = 0, log=print
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train on the training episodes, then embed every step; ``(N, 64)`` float32 and a summary."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    started = time.time()
    train = [i for i, e in enumerate(data.episodes) if not e["is_val"]]
    val = [i for i, e in enumerate(data.episodes) if e["is_val"]]
    cls_mean = np.asarray(data.cls[~data.is_val][::7], dtype=np.float32).mean(0)
    model = TrajectoryEncoder(
        data.cls.shape[1], data.action_emb.shape[1], data.goal_vectors.shape[1]
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    curve = []
    for epoch in range(epochs):
        model.train()
        train_loss = [
            run_episodes(model, _gather(data, eps, cls_mean, device), True, opt)[1]
            for eps in _episode_batches(data, train, batch, rng)
        ]
        model.eval()
        with torch.no_grad():
            val_loss = [
                run_episodes(
                    model, _gather(data, np.array(val[i : i + batch]), cls_mean, device), False
                )[1]
                for i in range(0, len(val), batch)
            ]
        curve.append(
            {
                "epoch": epoch,
                "train": float(np.mean(train_loss)),
                "val": float(np.mean(val_loss)) if val_loss else None,
            }
        )
        curve[-1]["seconds"] = round(time.time() - started, 1)
        log(f"trajectory epoch {epoch}: {curve[-1]}")
    out = np.zeros((len(data), BOTTLENECK), dtype=np.float32)
    model.eval()
    everything = np.arange(len(data.episodes))
    with torch.no_grad():
        for i in range(0, len(everything), batch):
            eps = everything[i : i + batch]
            mem, _ = run_episodes(model, _gather(data, eps, cls_mean, device), False)
            for j, e in enumerate(eps):
                s, n = data.episodes[e]["start"], data.episodes[e]["n_steps"]
                out[s : s + n] = mem[j, :n].cpu().numpy()
    return out, {"curve": curve, "seconds": round(time.time() - started, 1)}
