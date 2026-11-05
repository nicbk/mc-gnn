"""A small synthetic dataset in ``gct.dataset``'s layout, for tests and the paid stages' shakeout.

Episodes drift between 6 looks (CLS centres) every 10 steps; each episode has
one of 3 goals; the button class is a function of goal and look, so a working
policy can lower its loss. Tokens are random.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from mcgnn.gct.dataset import Dataset

if TYPE_CHECKING:
    from pathlib import Path


def make_dataset(root: Path, episodes: int = 30, steps: int = 60, seed: int = 0) -> Dataset:
    """Episodes drifting between 6 looks; goal and look decide the actions (something to learn)."""
    rng = np.random.default_rng(seed)
    n = episodes * steps
    centres = rng.normal(size=(6, 1024)).astype(np.float32) * 3
    look = np.repeat(rng.integers(0, 6, (episodes, steps // 10)), 10, axis=1).reshape(-1)
    cls = centres[look] + rng.normal(size=(n, 1024)).astype(np.float32)
    goal_of_ep = rng.integers(0, 3, episodes)
    eps = [
        {
            "clip_id": f"c{i}",
            "event": f"e:{goal_of_ep[i]}",
            "goal": int(goal_of_ep[i]),
            "is_val": i % 6 == 5,
            "start": i * steps,
            "n_steps": steps,
        }
        for i in range(episodes)
    ]
    goal = np.repeat(goal_of_ep, steps)
    buttons = np.repeat((goal * 7 + look)[:, None], 4, 1).astype(np.int16)
    camera = np.full((n, 4), 60, dtype=np.int16)
    action_emb = rng.normal(size=(n, 88)).astype(np.float32) * 0.1 + goal[:, None]
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "cls.npy", cls.astype(np.float16))
    np.save(root / "action_emb.npy", action_emb)
    np.save(root / "buttons.npy", buttons)
    np.save(root / "camera.npy", camera)
    np.save(root / "tokens.npy", rng.integers(-100, 100, (n, 145, 256), dtype=np.int8))
    np.save(root / "token_scales.npy", np.full((n, 145), 0.01, dtype=np.float16))
    np.savez(
        root / "goals.npz",
        events=np.array(["e:0", "e:1", "e:2"]),
        texts=np.array(["a", "b", "c"]),
        vectors=rng.normal(size=(3, 1024)).astype(np.float32),
    )
    (root / "episodes.json").write_text(json.dumps(eps))
    return Dataset(root, tokens="memory")
