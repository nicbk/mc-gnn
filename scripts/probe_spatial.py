"""Probe: can small on-screen details be read out of the encoder tokens, by grid size?

Question (features/feasibility-gate/status.md, 2026-10-12): the gate's
policies move the camera and menu cursor almost randomly. Hypothesis: pooling
each frame's 16x16 patch tokens to the cached 4x4 grid (+ mean) erases small
details such as the 16 px cursor. This script trains the *same* small probe on
4x4, 8x8 and 16x16 token grids and compares how well each recovers:

- **cursor position** in menus (fine detail; what crafting needs);
- **selected hotbar slot** (small detail; the sheep agent lost its sword);
- **camera pitch** (whole-scene property; a control).

Labels come from GameWAM's ``observation.state``. Clips are taken from
players held out of the gate's training split, and the probe's own train and
test frames are split by player. Run locally (Apple GPU via MPS, or CPU):

    python scripts/probe_spatial.py <work_dir> [n_craft_clips] [n_other_clips]

Writes ``<work_dir>/probe_results.json`` and a contact sheet of menu frames.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mcgnn.configs.prepare import PrepareConfig
from mcgnn.data import gamewam
from mcgnn.features.encoders import GRID, FrozenEncoder

FRAME_W, FRAME_H = 640, 360
EVERY = 2  # use every 2nd frame of each clip
RESOLUTIONS = (4, 8, 16)
ENCODERS = ("vjepa2_vitl", "dinov3_vitl")


def _select(n_craft: int, n_other: int, cache: Path) -> list[gamewam.Clip]:
    cfg = PrepareConfig()
    index = [c for s in cfg.splits for c in gamewam.load_index(s, cache, cfg.revision)]
    held_out = [c for c in index if gamewam.is_validation(c, cfg.val_fraction)]
    rng = random.Random(0)
    craft = [c for c in held_out if c.event_key.startswith("craft_item:")]
    other = [c for c in held_out if c.event_key.startswith(("mine_block:", "kill_entity:"))]
    return rng.sample(craft, n_craft) + rng.sample(other, n_other)


def _load(clip: gamewam.Clip, root: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(T, 360, 640, 3)`` uint8 frames and ``(T, 6)`` state for one clip."""
    import av
    import pandas as pd
    from huggingface_hub import hf_hub_download

    for path in (clip.parquet_path, clip.video_path):
        if not (root / path).exists():
            hf_hub_download(
                gamewam.REPO_ID,
                path,
                repo_type="dataset",
                revision=PrepareConfig().revision,
                local_dir=str(root),
            )
    state = np.stack(list(pd.read_parquet(root / clip.parquet_path)["observation.state"]))
    with av.open(str(root / clip.video_path)) as c:
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    n = min(len(frames), len(state))
    return frames[:n], state[:n].astype(np.float32)


def _pool(tokens: torch.Tensor, res: int) -> torch.Tensor:
    """``(N, 256, D)`` -> ``(N, res*res, D)`` average-pooled grid."""
    n, _, d = tokens.shape
    grid = tokens.reshape(n, GRID, GRID, d).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(grid, res).flatten(2).transpose(1, 2)


def _centres(res: int, device: torch.device) -> torch.Tensor:
    """Cell centres in frame pixels, ``(res*res, 2)`` as (x, y)."""
    ys, xs = torch.meshgrid(torch.arange(res), torch.arange(res), indexing="ij")
    cx = (xs.flatten() + 0.5) * FRAME_W / res
    cy = (ys.flatten() + 0.5) * FRAME_H / res
    return torch.stack([cx, cy], 1).float().to(device)


class _AttnProbe(torch.nn.Module):
    """Score each cell, softmax, then read out from the attended mixture."""

    def __init__(self, dim: int, out: int, res: int, locate: bool):
        super().__init__()
        self.score = torch.nn.Linear(dim, 1)
        self.locate = locate
        self.head = torch.nn.Linear(dim, 2 if locate else out)
        self.res = res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x).squeeze(-1), -1)  # (N, C)
        if self.locate:  # position = attended cell centre + a per-cell learned offset
            cell = torch.tensor([FRAME_W / self.res, FRAME_H / self.res], device=x.device)
            pos = _centres(self.res, x.device)[None] + torch.tanh(self.head(x)) * cell
            return (w[..., None] * pos).sum(1)
        return self.head((w[..., None] * x).sum(1))


def _fit(x_tr, y_tr, x_te, y_te, res, kind, device, steps=600) -> dict[str, float]:
    mu, sd = x_tr.mean((0, 1), keepdim=True), x_tr.std((0, 1), keepdim=True) + 1e-5
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    out = 9 if kind == "hotbar" else 1
    probe = _AttnProbe(x_tr.shape[-1], out, res, locate=kind == "cursor").to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)
    scale = torch.tensor([FRAME_W, FRAME_H], device=device)
    for _ in range(steps):
        i = torch.randint(0, len(x_tr), (128,), generator=gen)
        pred = probe(x_tr[i])
        if kind == "cursor":
            loss = F.mse_loss(pred / scale, y_tr[i] / scale)
        elif kind == "hotbar":
            loss = F.cross_entropy(pred, y_tr[i].long())
        else:
            loss = F.mse_loss(pred.squeeze(-1) / 30, y_tr[i] / 30)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = torch.cat([probe(x_te[j : j + 256]) for j in range(0, len(x_te), 256)])
    if kind == "cursor":
        err = (pred - y_te).norm(dim=1)
        return {
            "median_px": float(err.median()),
            "within_9px": float((err < 9).float().mean()),
            "within_18px": float((err < 18).float().mean()),
        }
    if kind == "hotbar":
        return {"accuracy": float((pred.argmax(1) == y_te.long()).float().mean())}
    return {"mae_deg": float((pred.squeeze(-1) - y_te).abs().mean())}


def main() -> None:
    work = Path(sys.argv[1])
    n_craft = int(sys.argv[2]) if len(sys.argv) > 2 else 36
    n_other = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    clips = _select(n_craft, n_other, work / "hf-cache")
    frames, states, players = [], [], []
    for clip in clips:
        f, s = _load(clip, work / "gamewam")
        frames.append(f[::EVERY])
        states.append(s[::EVERY])
        players += [gamewam.player_of(clip)] * len(f[::EVERY])
    frames_all, state = np.concatenate(frames), np.concatenate(states)
    players_arr = np.array(players)
    print("frames", frames_all.shape, "players", len(set(players)), flush=True)

    # The cursor is recorded at 1280x720 (twice the frame size); check, don't assume.
    gui = state[:, 5] >= 0.5
    cur = state[:, 2:4]
    cursor_scale = 0.5 if cur[gui].max() > FRAME_W * 1.05 else 1.0
    cursor = cur * cursor_scale
    print("cursor range", cur[gui].min(0), cur[gui].max(0), "-> scale", cursor_scale, flush=True)

    # Contact sheet: the first menu frame of each crafting clip (layout check).
    from PIL import Image

    sheet = []
    start = 0
    for f, s in zip(frames, states, strict=True):
        g = np.where(s[:, 5] >= 0.5)[0]
        if len(g):
            sheet.append(np.asarray(Image.fromarray(f[g[0]]).resize((256, 144))))
        start += len(f)
    rows = [np.concatenate(sheet[i : i + 6], 1) for i in range(0, len(sheet) - len(sheet) % 6, 6)]
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(work / "menu_frames_sheet.png")

    held = sorted(set(players))[::4]  # every 4th player is the probe's test set
    test = np.isin(players_arr, held)
    results: dict[str, object] = {
        "n_frames": int(len(frames_all)),
        "n_players": len(set(players)),
        "n_test_frames": int(test.sum()),
        "baselines": {
            "cursor_median_px_predict_mean": float(
                np.median(np.linalg.norm(cursor[gui & test] - cursor[gui & ~test].mean(0), axis=1))
            ),
            "hotbar_majority": float(
                (state[test, 4] == np.bincount(state[~test, 4].astype(int)).argmax()).mean()
            ),
            "pitch_mae_predict_mean": float(np.abs(state[test, 0] - state[~test, 0].mean()).mean()),
        },
    }
    for name in ENCODERS:
        enc = FrozenEncoder(name, device, dtype=torch.float32)  # fp16 overflows for DINOv3 on MPS
        toks = torch.cat(
            [enc.patch_tokens(frames_all[i : i + 32]).half() for i in range(0, len(frames_all), 32)]
        )  # (N, 256, D)
        del enc
        res_out: dict[str, object] = {}
        for res in RESOLUTIONS:
            x = _pool(toks.float(), res).to(device)
            tr, te = torch.from_numpy(~test), torch.from_numpy(test)
            g = torch.from_numpy(gui)
            y_cur = torch.from_numpy(cursor).to(device)
            y_hot = torch.from_numpy(state[:, 4]).to(device)
            y_pit = torch.from_numpy(state[:, 0]).to(device)
            res_out[f"{res}x{res}"] = {
                "cursor": _fit(
                    x[tr & g], y_cur[tr & g], x[te & g], y_cur[te & g], res, "cursor", device
                ),
                "hotbar": _fit(x[tr], y_hot[tr], x[te], y_hot[te], res, "hotbar", device),
                "pitch": _fit(x[tr], y_pit[tr], x[te], y_pit[te], res, "pitch", device),
            }
            print(name, res, json.dumps(res_out[f"{res}x{res}"]), flush=True)
        results[name] = res_out
    (work / "probe_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
