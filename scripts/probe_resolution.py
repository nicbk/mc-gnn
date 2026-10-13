"""Probe: which preprocessing makes the menu cursor recoverable from frozen tokens?

Follows ``scripts/probe_spatial.py`` (2026-10-12), which found that the cached
4x4 pooled tokens cannot locate the 16 px cursor. Pass criterion, fixed before
running: **at least 80% of held-out menu frames within 18 px (one inventory
slot), and a median error of at most 9 px**. Variants, one factor at a time:

- A: 256x256 squash, 16x16 tokens (the reference);
- B: 512x288 (aspect kept), native 32x18 tokens;
- C: 640x368 (about native), native 40x23 tokens;
- D: B average-pooled 2x2 to 16x9 tokens (smaller to store);
- E: the better of B and C, with tokens projected from 1024 to 256 dimensions
  (PCA fit on training frames), as a storage check.

Labels: the cursor position in GameWAM's ``observation.state`` (frame pixels),
menu frames only. Train and test frames are split by player.

    python scripts/probe_resolution.py <work_dir> [n_craft_clips] [encoder]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probe_spatial import FRAME_H, FRAME_W, _load  # noqa: E402

from mcgnn.configs.prepare import PrepareConfig  # noqa: E402
from mcgnn.data import gamewam  # noqa: E402
from mcgnn.features.encoders import ENCODERS  # noqa: E402

PASS_WITHIN_18 = 0.80
PASS_MEDIAN_PX = 9.0
EVERY = 2


def _select(n: int, cache: Path) -> list[gamewam.Clip]:
    cfg = PrepareConfig()
    index = [c for s in cfg.splits for c in gamewam.load_index(s, cache, cfg.revision)]
    held = [c for c in index if gamewam.is_validation(c, cfg.val_fraction)]
    craft = [c for c in held if c.event_key.startswith("craft_item:")]
    return random.Random(1).sample(craft, n)


@torch.inference_mode()
def _tokens(model, frames: np.ndarray, size: tuple[int, int], mean, std, device, video: bool):
    """``(N, rows*cols, D)`` patch tokens for frames resized to ``size`` = (h, w)."""
    out = []
    for i in range(0, len(frames), 16):
        x = torch.from_numpy(frames[i : i + 16]).to(device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
        x = (x - mean) / std
        if video:
            t = model.get_vision_features(pixel_values_videos=x.unsqueeze(1))
        else:
            t = model(pixel_values=x).last_hidden_state
        n_patch = (size[0] // 16) * (size[1] // 16)
        out.append(t[:, -n_patch:].half().cpu())
    return torch.cat(out)


def _centres(rows: int, cols: int, device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    return (
        torch.stack(
            [(xs.flatten() + 0.5) * FRAME_W / cols, (ys.flatten() + 0.5) * FRAME_H / rows], 1
        )
        .float()
        .to(device)
    )


class _Locate(torch.nn.Module):
    """Attention over cells; position = attended cell centre + learned per-cell offset."""

    def __init__(self, dim: int, rows: int, cols: int):
        super().__init__()
        self.score, self.offset = torch.nn.Linear(dim, 1), torch.nn.Linear(dim, 2)
        self.rows, self.cols = rows, cols

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x).squeeze(-1), -1)
        cell = torch.tensor([FRAME_W / self.cols, FRAME_H / self.rows], device=x.device)
        pos = _centres(self.rows, self.cols, x.device)[None] + torch.tanh(self.offset(x)) * cell
        return (w[..., None] * pos).sum(1)


def _probe(x, y, train, rows, cols, device, steps=1500) -> dict[str, float]:
    x = x.float()
    mu, sd = x[train].mean((0, 1), keepdim=True), x[train].std((0, 1), keepdim=True) + 1e-5
    x = ((x - mu) / sd).to(device)
    y = y.to(device)
    tr, te = torch.nonzero(train).squeeze(1), torch.nonzero(~train).squeeze(1)
    model = _Locate(x.shape[-1], rows, cols).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scale = torch.tensor([FRAME_W, FRAME_H], device=device)
    gen = torch.Generator().manual_seed(0)
    for _ in range(steps):
        i = tr[torch.randint(0, len(tr), (64,), generator=gen)]
        loss = F.mse_loss(model(x[i]) / scale, y[i] / scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = torch.cat([model(x[te[j : j + 64]]) for j in range(0, len(te), 64)])
    err = (pred - y[te]).norm(dim=1).cpu()
    within, median = float((err < 18).float().mean()), float(err.median())
    return {
        "median_px": round(median, 1),
        "within_9px": round(float((err < 9).float().mean()), 3),
        "within_18px": round(within, 3),
        "passes": bool(within >= PASS_WITHIN_18 and median <= PASS_MEDIAN_PX),
    }


def main() -> None:
    from transformers import AutoImageProcessor, AutoModel

    work = Path(sys.argv[1])
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    encoder = sys.argv[3] if len(sys.argv) > 3 else "dinov3_vitl"
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"A", "B", "C", "D", "E"}
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    frames, cursor, players = [], [], []
    for clip in _select(n_clips, work / "hf-cache"):
        f, s = _load(clip, work / "gamewam")
        f, s = f[::EVERY], s[::EVERY]
        gui = s[:, 5] >= 0.5
        frames.append(f[gui])
        cursor.append(s[gui, 2:4])
        players += [gamewam.player_of(clip)] * int(gui.sum())
    frames_all = np.concatenate(frames)
    y = torch.from_numpy(np.concatenate(cursor)).float()
    names = sorted(set(players))
    held = set(names[::4])
    train = torch.tensor([p not in held for p in players])
    print(
        f"menu frames {len(frames_all)}, players {len(names)}, test players {len(held)}, "
        f"test frames {int((~train).sum())}",
        flush=True,
    )

    spec = ENCODERS[encoder]
    model = AutoModel.from_pretrained(spec.hf_id, revision=spec.revision, dtype=torch.float32)
    model = model.to(device).eval()
    proc = AutoImageProcessor.from_pretrained(spec.hf_id, revision=spec.revision)
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    results: dict[str, object] = {
        "encoder": encoder,
        "n_menu_frames": len(frames_all),
        "n_players": len(names),
        "n_test_frames": int((~train).sum()),
        "criterion": {"within_18px_at_least": PASS_WITHIN_18, "median_px_at_most": PASS_MEDIAN_PX},
        "blind_guess_median_px": round(
            float((y[~train] - y[train].mean(0)).norm(dim=1).median()), 1
        ),
    }
    variants = {
        k: v
        for k, v in {
            "A_256sq_16x16": (256, 256),
            "B_288x512_18x32": (288, 512),
            "C_368x640_23x40": (368, 640),
        }.items()
        if k[0] in only or (k[0] == "B" and "D" in only)
    }
    toks = {}
    for name, size in variants.items():
        rows, cols = size[0] // 16, size[1] // 16
        t = _tokens(model, frames_all, size, mean, std, device, spec.is_video)
        toks[name] = (t, rows, cols)
        results[name] = _probe(t, y, train, rows, cols, device)
        print(name, results[name], flush=True)
    if "D" not in only and "E" not in only:
        (work / f"probe_resolution_{encoder}_{''.join(sorted(only))}.json").write_text(
            json.dumps(results, indent=2)
        )
        return
    t, rows, cols = toks["B_288x512_18x32"]
    grid = t.float().reshape(len(t), rows, cols, -1).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
    results["D_288x512_pooled_9x16"] = _probe(pooled, y, train, rows // 2, cols // 2, device)
    print("D_288x512_pooled_9x16", results["D_288x512_pooled_9x16"], flush=True)
    candidates = [k for k in ("B_288x512_18x32", "C_368x640_23x40") if k in results]
    best = max(candidates, key=lambda k: results[k]["within_18px"])
    t, rows, cols = toks[best]
    flat = t[train].float().reshape(-1, t.shape[-1])
    sample = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:50000]]
    mean_vec = sample.mean(0)
    _, _, v = torch.linalg.svd(sample - mean_vec, full_matrices=False)
    proj = (t.float() - mean_vec) @ v[:256].T  # (N, cells, 256)
    results[f"E_{best}_pca256"] = _probe(proj, y, train, rows, cols, device)
    print(f"E_{best}_pca256", results[f"E_{best}_pca256"], flush=True)
    (work / f"probe_resolution_{encoder}_{''.join(sorted(only))}.json").write_text(
        json.dumps(results, indent=2)
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
