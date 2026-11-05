"""The experiment's dataset: every 5 Hz step of the 60 s windows, in arrays the later stages share.

Built once from the grid extraction (``mcgnn.stages.grid_extract``) and its
camera labels (``mcgnn.stages.labels``), by ``prepare`` (a paid stage,
``mcgnn.modal_gct.dataset``), into one directory:

- ``tokens.npy``: ``(N, 145, 256)`` int8 and ``token_scales.npy`` ``(N, 145)``
  fp16: the policy's vision tokens (CLS, then the 9×16 pooled grid), projected
  from DINOv3's 1024 dimensions onto the training tokens' top 256 principal
  components and requantised per token. The agent's choice (2026-11-05): it
  fits the training batch gather in memory bandwidth (a 1024-dimensional batch
  of 32 subsequences of 50 steps is 237 MB); the projection is ``pca.npz``
  (``mean`` (1024,), ``basis`` (1024, 256)), applied identically live.
- ``cls.npy``: ``(N, 1024)`` float16, DINOv3's CLS (the "look" of an instance).
- ``buttons.npy``, ``camera.npy``: ``(N, 4)`` int16 VPT classes per tick;
  ``camera_deg.npy`` ``(N, 4, 2)`` float32 degrees.
- ``action_emb.npy``: ``(N, 88)`` float32, the action embedding (U32, the
  agent's choice): per tick the 20 keys (0/1) and the mu-law-encoded camera
  pitch and yaw divided by 10 (``mcgnn.camera.encode_degrees``), 4 ticks.
- ``episodes.json``: per window ``clip_id``, ``event``, ``goal`` (index into
  ``goals.npz``), ``is_val``, ``start`` (first row) and ``n_steps``.
- ``goals.npz``: ``texts`` (the task sentence of each event,
  ``graphs.annotate.task_sentence``) and ``vectors`` ``(G, 1024)``
  (``text_embedding.embed``).

**Goal of a step** (U37): its window's event, the event the window ends at.
A window is cut to end at that event, so every step in it leads there (a
hindsight goal, as in STEVE-1's relabelling); no other labelling.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PCA_DIM = 256
PCA_FIT_TOKENS = 200_000  # training tokens sampled to fit the projection
CHUNK = 4096  # steps projected at once


def action_embedding(
    buttons: np.ndarray, camera_deg: np.ndarray, key_table: np.ndarray
) -> np.ndarray:
    """``(N, 4)`` button classes and ``(N, 4, 2)`` degrees → ``(N, 88)`` float32 (module docstring).

    ``key_table``: ``(8641, 20)`` float32, the keys pressed by each button class.
    """
    import torch

    from mcgnn.camera import encode_degrees

    keys = key_table[buttons.astype(np.int64)]  # (N, 4, 20)
    cam = encode_degrees(torch.from_numpy(camera_deg)).numpy() / 10.0  # (N, 4, 2)
    return np.concatenate([keys, cam], axis=2).reshape(len(buttons), -1).astype(np.float32)


def button_key_table() -> np.ndarray:
    """``(8641, 20)`` float32: which of GameWAM's 20 keys each VPT button class presses."""
    from mcgnn.actions import GAMEWAM_BINARY_KEYS, N_BUTTON_CLASSES, VPTActionCodec

    codec = VPTActionCodec()
    table = np.zeros((N_BUTTON_CLASSES, len(GAMEWAM_BINARY_KEYS)), dtype=np.float32)
    for b in range(N_BUTTON_CLASSES):
        env = codec.policy_to_env(b, codec.null_camera_index)
        table[b] = [float(env.get(k, 0)) for k in GAMEWAM_BINARY_KEYS]
    return table


def _shards(grid_dir: Path) -> list[Path]:
    shards = sorted((grid_dir / "shards").glob("shard-*.labels.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards under {grid_dir / 'shards'}")
    return shards


def prepare(grid_dir: Path, labels_dir: Path, out: Path, device: str) -> dict[str, Any]:
    """Build the dataset directory ``out`` (module docstring); return a summary."""
    import torch

    from mcgnn.features.quantize import dequantize, quantize
    from mcgnn.graphs.annotate import task_sentence
    from mcgnn.text_embedding import embed

    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    label_paths = _shards(grid_dir)
    bases = [p.with_name(p.name.replace(".labels.npz", "")) for p in label_paths]
    metas = [dict(np.load(p)) for p in label_paths]
    n = sum(int(m["n_steps"].sum()) for m in metas)

    # Episodes, in shard order; rows are concatenated in the same order.
    episodes, row = [], 0
    for m in metas:
        for cid, ev, val, ns in zip(
            m["clip_ids"], m["events"], m["is_val"], m["n_steps"], strict=False
        ):
            episodes.append(
                {
                    "clip_id": str(cid),
                    "event": str(ev),
                    "is_val": bool(val),
                    "start": row,
                    "n_steps": int(ns),
                }
            )
            row += int(ns)
    events = sorted({e["event"] for e in episodes})
    texts = [task_sentence(e) for e in events]
    for e in episodes:
        e["goal"] = events.index(e["event"])
    np.savez(
        out / "goals.npz", events=np.array(events), texts=np.array(texts), vectors=embed(texts)
    )
    (out / "episodes.json").write_text(json.dumps(episodes))
    is_val = np.zeros(n, dtype=bool)
    for e in episodes:
        is_val[e["start"] : e["start"] + e["n_steps"]] = e["is_val"]

    # Labels and the action embedding.
    buttons = np.concatenate([m["buttons"] for m in metas])
    camera = np.concatenate([m["camera"] for m in metas])
    camera_deg = np.concatenate(
        [np.load(labels_dir / "shards" / f"{b.name}.camera_deg.npy") for b in bases]
    )
    if not (len(buttons) == len(camera_deg) == n):
        raise ValueError(f"row counts differ: {len(buttons)}, {len(camera_deg)}, {n}")
    np.save(out / "buttons.npy", buttons)
    np.save(out / "camera.npy", camera)
    np.save(out / "camera_deg.npy", camera_deg.astype(np.float32))
    np.save(out / "action_emb.npy", action_embedding(buttons, camera_deg, button_key_table()))

    # The projection: fitted on training tokens only (validation windows never shape it).
    rng = np.random.default_rng(0)
    grids = [np.load(b.with_suffix(".grid.npy"), mmap_mode="r") for b in bases]
    scales = [np.load(b.with_suffix(".grid_scales.npy"), mmap_mode="r") for b in bases]
    offsets = np.cumsum([0] + [len(g) for g in grids])
    train_rows = np.flatnonzero(~is_val)
    pick = np.sort(rng.choice(train_rows, PCA_FIT_TOKENS // 145 + 1, replace=False))
    sample = []
    for s, (g, sc) in enumerate(zip(grids, scales, strict=False)):
        local = pick[(pick >= offsets[s]) & (pick < offsets[s + 1])] - offsets[s]
        if len(local):
            sample.append(
                dequantize(
                    torch.from_numpy(np.asarray(g[local])), torch.from_numpy(np.asarray(sc[local]))
                ).reshape(-1, g.shape[-1])
            )
    x = torch.cat(sample).to(device)
    mean = x.mean(0)
    _, _, v = torch.linalg.svd(x - mean, full_matrices=False)
    basis = v[:PCA_DIM].T.contiguous()  # (1024, 256)
    explained = float(((x - mean) @ basis).var(0).sum() / (x - mean).var(0).sum())
    np.savez(out / "pca.npz", mean=mean.cpu().numpy(), basis=basis.cpu().numpy())

    # Project every step, and keep the raw CLS.
    # Built on the container's local disk, then moved to ``out`` whole: the Volume serves
    # large sequential files well and random writes poorly.
    local = Path(tempfile.mkdtemp()) / "tokens.npy"
    tokens = np.lib.format.open_memmap(local, "w+", np.int8, (n, 145, PCA_DIM))
    token_scales = np.zeros((n, 145), dtype=np.float16)
    cls = np.zeros((n, grids[0].shape[-1]), dtype=np.float16)
    for s, (g, sc) in enumerate(zip(grids, scales, strict=False)):
        for i in range(0, len(g), CHUNK):
            raw = dequantize(
                torch.from_numpy(np.asarray(g[i : i + CHUNK])).to(device),
                torch.from_numpy(np.asarray(sc[i : i + CHUNK])).to(device),
            )
            q, qs = quantize((raw - mean) @ basis)
            rows = slice(offsets[s] + i, offsets[s] + i + len(raw))
            tokens[rows] = q.cpu().numpy()
            token_scales[rows] = qs.cpu().numpy()
            cls[rows] = raw[:, 0].cpu().numpy().astype(np.float16)
    tokens.flush()
    del tokens
    shutil.move(str(local), out / "tokens.npy")
    np.save(out / "token_scales.npy", token_scales)
    np.save(out / "cls.npy", cls)
    by_event: dict[str, int] = {}
    for e in episodes:
        by_event[e["event"]] = by_event.get(e["event"], 0) + 1
    return {
        "n_steps": n,
        "n_episodes": len(episodes),
        "n_validation_episodes": sum(e["is_val"] for e in episodes),
        "n_goals": len(events),
        "episodes_by_event": by_event,
        "pca_explained_variance": round(explained, 4),
        "seconds": round(time.time() - started, 1),
    }


class Dataset:
    """The prepared arrays, read back (memory-mapped where large).

    Attributes:
        tokens: ``(N, 145, 256)`` int8; scales ``(N, 145)`` fp16.
        cls: ``(N, 1024)`` float16. action_emb: ``(N, 88)`` float32.
        buttons, camera: ``(N, 4)`` int16. goal: ``(N,)`` int64 goal index per step.
        episode: ``(N,)`` int64 episode index per step. pos: ``(N,)`` int64 step within it.
        is_val: ``(N,)`` bool. episodes: the ``episodes.json`` records.
        goal_vectors: ``(G, 1024)`` float32. goal_texts: ``(G,)`` str.
    """

    def __init__(self, root: Path, tokens: str = "mmap"):
        """``tokens``: ``"mmap"`` (read on demand), ``"memory"`` (loaded whole) or ``"none"``."""
        self.root = root
        self.episodes: list[dict[str, Any]] = json.loads((root / "episodes.json").read_text())
        self.cls = np.load(root / "cls.npy", mmap_mode="r")
        self.action_emb = np.load(root / "action_emb.npy")
        self.buttons = np.load(root / "buttons.npy")
        self.camera = np.load(root / "camera.npy")
        goals = np.load(root / "goals.npz")
        self.goal_vectors = goals["vectors"].astype(np.float32)
        self.goal_texts = goals["texts"]
        self.goal_events = goals["events"]
        n = len(self.buttons)
        self.goal = np.zeros(n, dtype=np.int64)
        self.episode = np.zeros(n, dtype=np.int64)
        self.pos = np.zeros(n, dtype=np.int64)
        self.is_val = np.zeros(n, dtype=bool)
        for i, e in enumerate(self.episodes):
            rows = slice(e["start"], e["start"] + e["n_steps"])
            self.goal[rows], self.episode[rows], self.is_val[rows] = e["goal"], i, e["is_val"]
            self.pos[rows] = np.arange(e["n_steps"])
        if tokens != "none":
            self.tokens = np.load(root / "tokens.npy", mmap_mode="r" if tokens == "mmap" else None)
            self.scales = np.load(root / "token_scales.npy")

    def __len__(self) -> int:
        """The number of steps."""
        return len(self.buttons)
