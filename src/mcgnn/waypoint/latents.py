"""VPT's hidden states over recorded play, for the situation-clustering check.

For each recorded episode (``waypoint.rollouts``), runs VPT over its frames in
order, carrying VPT's memory from one 128-frame chunk to the next as in play,
and keeps per tick:

- ``hidden``: ``(T, 2048)`` float16, the transformer's output (after VPT's last
  layer and its LayerNorm): VPT's state given the frames so far;
- ``image``: ``(T, 2048)`` float16, the image encoder's output for that frame
  alone (the baseline without memory).

Saved as ``<out>/<data set>/seed<seed>.npz``. Runs on a GPU (``modal_waypoint.vpt_latents``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path

CHUNK = 128  # VPT's own chunk length


@torch.no_grad()
def episode_latents(policy, frames: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """``(T, 2048)`` hidden and image features of one episode's ``(T, 128, 128, 3)`` frames."""
    captured: list[torch.Tensor] = []
    hook = policy.net.img_process.register_forward_hook(
        lambda module, args, out: captured.append(out.detach())
    )
    state = policy.initial_state(1)
    hidden, image = [], []
    try:
        for start in range(0, len(frames), CHUNK):
            x = torch.from_numpy(frames[start : start + CHUNK]).to(device)[None]
            first = torch.zeros(1, x.shape[1], dtype=torch.bool, device=device)
            first[0, 0] = start == 0
            (pi_h, _), state = policy.net({"image": x}, state, context={"first": first})
            hidden.append(pi_h[0].float().cpu().numpy())
            image.append(captured.pop()[0].float().cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(hidden).astype(np.float16), np.concatenate(image).astype(np.float16)


def run(rollouts_root: Path, folders: list[str], out: Path, cache: Path, weights: str) -> dict:
    """Latents for every episode in ``folders`` (under ``rollouts_root``); returns counts."""
    from minestudio.models.vpt.body import load_vpt_policy

    from mcgnn.waypoint.rollouts import fetch_vpt

    device = "cuda"
    model_path, weights_path = fetch_vpt(cache, weights)
    policy = load_vpt_policy(str(model_path), str(weights_path)).to(device).eval()
    counts = {}
    for folder in folders:
        target = out / folder
        target.mkdir(parents=True, exist_ok=True)
        n = 0
        for path in sorted((rollouts_root / folder).glob("seed*.npz")):
            if (target / path.name).exists():
                continue
            with np.load(path) as f:
                frames = f["frames"]
            hidden, image = episode_latents(policy, frames, device)
            np.savez_compressed(target / path.name, hidden=hidden, image=image)
            n += 1
        counts[folder] = n
    return {"weights": weights, "episodes": counts}
