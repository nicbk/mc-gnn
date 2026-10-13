"""Gate G2 (scripts/steering_check.py) passes a policy that follows instructions and fails one
that does not (a check that cannot fail is not a check)."""

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from mcgnn import instructions as ins

_SPEC = importlib.util.spec_from_file_location(
    "steering_check", Path(__file__).parents[1] / "scripts" / "steering_check.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
g2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(g2)

DIM, WIDTH = 8, 3


def _tokens(path: Path) -> None:
    """A fake held-out export: 4 clips of 6 steps, int8 tokens with unit scales."""
    rng = np.random.default_rng(0)
    n = 24
    np.savez(
        path,
        features=rng.integers(-60, 60, (n, 576, DIM), dtype=np.int8),
        scales=np.full((n, 576), 0.02, np.float16),
        step_offsets=np.arange(0, n + 1, 6),
    )


def _checkpoint(path: Path, train: bool) -> None:
    from mcgnn.objectives import CameraLookup
    from mcgnn.policy import Policy, PolicyConfig, bc_loss

    torch.manual_seed(0)
    cfg = PolicyConfig(
        n_tasks=2, feature_dim=DIM, d_model=32, heads=2, router_layers=1, temporal_layers=1,
        fusion="graph_full", instructions=True, dropout=0.0,
    )  # fmt: skip
    policy = Policy(cfg)
    if train:
        lookup = CameraLookup.build(torch.device("cpu"))
        bins = lookup.joint_to_bins  # (121, 2) bin indices (pitch, yaw); bin 5 = no move
        want = {  # instruction -> (pitch bin, yaw bin)
            ins.AHEAD: (5, 5), ins.LEFT: (5, 0), ins.RIGHT: (5, 10),
            ins.UP: (0, 5), ins.DOWN: (10, 5),
        }  # fmt: skip
        cls = {
            k: int(((bins[:, 0] == p) & (bins[:, 1] == y)).nonzero()[0])
            for k, (p, y) in want.items()
        }
        moving = int(lookup.camera_on.nonzero()[0])
        feats = torch.randn(10, WIDTH, 576, DIM)
        keys = list(want) * 2
        instr = torch.tensor(keys)[:, None].expand(-1, WIDTH)
        camera = torch.tensor([cls[k] for k in keys])[:, None, None].expand(-1, WIDTH, 4)
        buttons = torch.full((10, WIDTH, 4), moving)
        valid = torch.ones(10, WIDTH, 4, dtype=torch.bool)
        from mcgnn.evaluation.steering import no_targets

        targets = no_targets(10, WIDTH, cfg.max_targets)
        task = torch.ones(10, dtype=torch.long)
        opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
        for _ in range(120):
            bl, co = policy(feats, task, targets, None, instr)
            loss = bc_loss(bl, co, buttons, camera, valid, lookup.null_joint)["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(
        {"policy": policy.state_dict(), "config": asdict(cfg), "window_steps": WIDTH,
         "vocab": ["<none>", "kill_entity:sheep"]},
        path,
    )  # fmt: skip


@pytest.mark.parametrize("train", [True, False])
def test_g2_passes_a_follower_and_fails_an_untrained_policy(tmp_path: Path, monkeypatch, train):
    _tokens(tmp_path / "tokens.npz")
    _checkpoint(tmp_path / "policy.pt", train)
    out = tmp_path / "g2.json"
    argv = [
        "steering_check",
        str(tmp_path / "policy.pt"),
        str(tmp_path / "tokens.npz"),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    g2.main()
    verdict = json.loads(out.read_text())
    assert verdict["n_windows"] == 12
    assert verdict["pass"]["all"] is train
