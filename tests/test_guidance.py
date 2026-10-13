"""Classifier-free guidance on the instruction (mcgnn.guidance)."""

from __future__ import annotations

import pytest
import torch

from mcgnn.evaluation.steering import no_targets
from mcgnn.guidance import guided
from mcgnn.policy import Policy, PolicyConfig


def _policy(camera_head: str = "joint") -> Policy:
    torch.manual_seed(0)
    cfg = PolicyConfig(
        n_tasks=2, feature_dim=8, d_model=16, heads=2, fusion="graph_full", instructions=True,
        instruction_skip=True, instruction_vocab=8, instruction_slots=2, camera_head=camera_head,
    )  # fmt: skip
    return Policy(cfg).eval()


def _inputs(b: int = 3, s: int = 4):
    feats = torch.randn(b, s, 576, 8)
    task = torch.ones(b, dtype=torch.long)
    instr = torch.stack(
        [torch.full((b, s), 2), torch.full((b, s), 6)], dim=-1
    )  # (B, S, 2): "Turn the camera left." + "Attack."
    return feats, task, no_targets(b, s, 3), instr


def test_guidance_one_is_the_plain_policy_and_larger_extrapolates():
    policy = _policy()
    feats, task, targets, instr = _inputs()
    with torch.no_grad():
        plain = policy(feats, task, targets, None, instr)
        assert all(
            torch.equal(a, b)
            for a, b in zip(guided(policy, feats, task, targets, instr, 1.0), plain, strict=True)
        )
        blank = policy(feats, task, targets, None, torch.zeros_like(instr))
        w = 3.0
        out = guided(policy, feats, task, targets, instr, w)
    for got, cond, uncond in zip(out, plain, blank, strict=True):
        assert got.shape == cond.shape
        torch.testing.assert_close(got, uncond + w * (cond - uncond), rtol=1e-4, atol=1e-4)


def test_guidance_refuses_a_flow_camera_head():
    policy = _policy("flow")
    feats, task, targets, instr = _inputs()
    with pytest.raises(ValueError, match="camera logits"):
        guided(policy, feats, task, targets, instr, 2.0)
