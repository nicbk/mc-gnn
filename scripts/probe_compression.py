"""Probe: does storing fewer bytes per token lose the menu cursor?

Follows ``scripts/probe_resolution.py`` on the same frames, split and pass
criterion (at least 80% of held-out menu frames within 18 px, median at most
9 px). All variants start from 640x368 input, which is about JARVIS-VLA's
644x364:

- C: native 40x23 tokens (reference; recomputed and cached on disk here);
- F: 2x2 average-pooled to 20x12 (about JARVIS-VLA's ~28 px token density).
  ``ceil_mode`` keeps the 23rd patch row, which holds the hotbar; plain 2x2
  pooling would drop it;
- F_int8: F with each token quantised to int8 (one absmax scale per token),
  then dequantised; half the storage of fp16, no directions discarded;
- F_pca256: F projected onto its top 256 principal components (fit on
  training frames). Retained variance is reported, but it alone does not show
  whether small details survive.

    python scripts/probe_compression.py <work_dir> [n_craft_clips] [encoder]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probe_resolution import EVERY, _probe, _select, _tokens  # noqa: E402
from probe_spatial import _load  # noqa: E402

from mcgnn.data import gamewam  # noqa: E402
from mcgnn.features.encoders import ENCODERS  # noqa: E402

SIZE = (368, 640)


def _int8_roundtrip(t: torch.Tensor) -> torch.Tensor:
    """Quantise each token to int8 with its own absmax scale, then dequantise."""
    scale = t.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 127
    return (t / scale).round().clamp(-127, 127) * scale


def main() -> None:
    from transformers import AutoImageProcessor, AutoModel

    work = Path(sys.argv[1])
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    encoder = sys.argv[3] if len(sys.argv) > 3 else "dinov3_vitl"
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

    cache = work / f"tokens_{encoder}_368x640.pt"
    if cache.exists():
        t = torch.load(cache)
    else:
        spec = ENCODERS[encoder]
        model = AutoModel.from_pretrained(spec.hf_id, revision=spec.revision, dtype=torch.float32)
        model = model.to(device).eval()
        proc = AutoImageProcessor.from_pretrained(spec.hf_id, revision=spec.revision)
        mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
        t = _tokens(model, frames_all, SIZE, mean, std, device, spec.is_video)  # (N, 920, D) fp16
        torch.save(t, cache)
        del model
    rows, cols = SIZE[0] // 16, SIZE[1] // 16
    grid = t.float().reshape(len(t), rows, cols, -1).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, 2, ceil_mode=True)  # (N, D, 12, 20): keeps row 23
    f_rows, f_cols = pooled.shape[2], pooled.shape[3]
    f_tok = pooled.flatten(2).transpose(1, 2)  # (N, 240, D)

    results: dict[str, object] = {
        "encoder": encoder,
        "n_menu_frames": len(frames_all),
        "n_test_frames": int((~train).sum()),
        "C_368x640_23x40": _probe(t, y, train, rows, cols, device),
    }
    print("C", results["C_368x640_23x40"], flush=True)
    results[f"F_pooled_{f_rows}x{f_cols}"] = _probe(f_tok, y, train, f_rows, f_cols, device)
    print("F", results[f"F_pooled_{f_rows}x{f_cols}"], flush=True)
    results["F_int8"] = _probe(_int8_roundtrip(f_tok), y, train, f_rows, f_cols, device)
    print("F_int8", results["F_int8"], flush=True)
    flat = f_tok[train].reshape(-1, f_tok.shape[-1])
    sample = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:60000]]
    centre = sample.mean(0)
    _, s, v = torch.linalg.svd(sample - centre, full_matrices=False)
    retained = float((s[:256] ** 2).sum() / (s**2).sum())
    results["F_pca256"] = {
        **_probe((f_tok - centre) @ v[:256].T, y, train, f_rows, f_cols, device),
        "retained_variance": round(retained, 3),
    }
    print("F_pca256", results["F_pca256"], flush=True)
    (work / f"probe_compression_{encoder}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
