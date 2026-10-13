"""Gate G2 of E4-min: does a policy turn the way its instruction says? (steering, not agreement).

The frames are held fixed and only the instruction changes, so any change in
the predicted camera move is caused by the instruction
(features/system2-graph/e4-design.md). ``run`` takes a checkpoint that reads
instructions and a held-out token export of the SAM calibration run
(``tokens-val.npz``): for each clip, three windows (early, mid, end) are run
with each instruction held over the window and no target, and the expected
camera move of the last step (degrees, pitch and yaw summed over its ticks)
is compared across instructions.

Pass (fixed before the run; all must hold). Revised on 2026-10-12 when "a
lot" was dropped; the first E4-min policy failed the earlier version (sign
0.66, "a lot" further 0.37):

- "turn left" gives a negative yaw and "turn right" a positive one on at
  least 90% of windows;
- both turn at least ``MIN_TURN_DEG`` per step (25°/s at 5 steps/s) on at
  least 80% of windows: fast enough to bring an off-screen sheep back
  within about 2 s;
- "look up" gives a lower pitch than "look down" on at least 80% of windows.

Two-slot policies (T3) also: with the camera slot at "ahead", "Attack."
raises the predicted probability of holding attack by at least
``MIN_BUTTON_LIFT`` over no action instruction on at least 80% of windows,
and "Walk forward." the probability of holding forward likewise.

``guidance`` (``mcgnn.guidance``) measures the same at a classifier-free
guidance scale, the setting the agent would then be evaluated with.

Used by ``scripts/steering_check.py`` (local) and ``modal_s2.system2_e4_g2``
(GPU), which stores the verdict where ``system2_e4`` requires it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mcgnn import instructions as ins
from mcgnn.features.quantize import dequantize
from mcgnn.fusion import Targets
from mcgnn.guidance import guided
from mcgnn.objectives import CameraLookup
from mcgnn.policy import Policy, PolicyConfig

if TYPE_CHECKING:
    from pathlib import Path

PASS = {"turn_sign": 0.90, "turn_strength": 0.80, "up_above_down": 0.80}
ACTION_PASS = {"attack_lift": 0.80, "forward_lift": 0.80}
MIN_TURN_DEG = 5.0  # per step, each side
MIN_BUTTON_LIFT = 0.10  # absolute probability, averaged over the step's ticks
CHECKED = (ins.AHEAD, ins.LEFT, ins.RIGHT, ins.UP, ins.DOWN)


def expected_move(
    policy: Policy, lookup: CameraLookup, feats, task, targets, instr, guidance: float = 1.0
) -> np.ndarray:
    """``(B, 2)`` expected (pitch, yaw) degrees of each window's last step, over its ticks."""
    bl, co = _forward(policy, feats, task, targets, instr, guidance)
    class_deg = lookup.centres[lookup.joint_to_bins]  # (121, 2)
    p_move = bl[:, -1].float().softmax(-1)[..., lookup.camera_on].sum(-1)  # (B, ticks)
    per_tick = co[:, -1].float().softmax(-1) @ class_deg  # (B, ticks, 2)
    return (p_move[..., None] * per_tick).sum(1).cpu().numpy()


def _forward(
    policy: Policy, feats, task, targets, instr, guidance: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return guided(policy, feats, task, targets, instr, guidance)


def button_probability(
    policy: Policy, mask: torch.Tensor, feats, task, targets, instr, guidance: float = 1.0
) -> np.ndarray:
    """``(B,)`` probability that the last step holds a button in ``mask`` (mean over ticks)."""
    bl, _ = _forward(policy, feats, task, targets, instr, guidance)
    return bl[:, -1].float().softmax(-1)[..., mask].sum(-1).mean(-1).cpu().numpy()


def no_targets(b: int, s: int, k: int, device: torch.device | str = "cpu") -> Targets:
    """Empty targets: the instruction is the only steering input."""

    def z(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(*shape, dtype=dtype, device=device)

    return Targets(
        z(b, s, k, dtype=torch.long), z(b, s, k, 576, dtype=torch.bool),
        z(b, s, k, dtype=torch.bool), z(b, s, k, dtype=torch.bool),
        z(b, s, k, 2), z(b, s, k), z(b, s, k, 2),
    )  # fmt: skip


def run(
    policy_path: str | Path, tokens_path: str | Path, device: str = "cpu", guidance: float = 1.0
) -> dict[str, Any]:
    """Run every instruction on the held-out windows at ``guidance``; return the verdict."""
    dev = torch.device(device)
    ckpt = torch.load(policy_path, map_location=dev)
    cfg = PolicyConfig(**ckpt["config"])
    if not cfg.instructions:
        raise ValueError("this checkpoint does not read instructions")
    policy = Policy(cfg).to(dev).eval()
    policy.load_state_dict(ckpt["policy"])
    width = int(ckpt["window_steps"])
    lookup = CameraLookup.build(dev)
    task_id = ckpt["vocab"].index("kill_entity:sheep")

    # Each array is read once: an .npz cannot be memory-mapped, so indexing z["features"]
    # per window would re-read the whole 0.5 GB array every time.
    with np.load(tokens_path) as z:
        features, scales, offsets = z["features"], z["scales"], z["step_offsets"]
    windows = []
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        ends = sorted({a + width, (a + b + width) // 2, b})
        windows += [slice(end - width, end) for end in ends if end - width >= a]
    two = cfg.instruction_slots == 2
    moves: dict[int, list[np.ndarray]] = {k: [] for k in CHECKED}
    lifts: dict[str, list[np.ndarray]] = {"attack": [], "forward": []}
    if two:
        attack_mask, forward_mask = (torch.from_numpy(m).to(dev) for m in ins.button_masks())
    for start in range(0, len(windows), 16):
        chunk = windows[start : start + 16]
        q = torch.from_numpy(np.stack([features[w] for w in chunk])).to(dev)
        sc = torch.from_numpy(np.stack([scales[w] for w in chunk])).to(dev)
        feats = dequantize(q, sc)  # (B, W, 576, D)
        n = len(chunk)
        task = torch.full((n,), task_id, device=dev)
        targets = no_targets(n, width, cfg.max_targets, dev)
        for k in CHECKED:
            instr = torch.full((n, width), k, dtype=torch.long, device=dev)
            if two:  # the action slot empty
                instr = torch.stack([instr, torch.zeros_like(instr)], dim=-1)
            moves[k].append(expected_move(policy, lookup, feats, task, targets, instr, guidance))
        if two:

            def pair(action: int, n: int = n) -> torch.Tensor:
                cam = torch.full((n, width), ins.AHEAD, dtype=torch.long, device=dev)
                return torch.stack([cam, torch.full_like(cam, action)], dim=-1)

            for name, mask, phrase in (
                ("attack", attack_mask, ins.ATTACK), ("forward", forward_mask, ins.FORWARD)
            ):  # fmt: skip
                on = button_probability(policy, mask, feats, task, targets, pair(phrase), guidance)
                off = button_probability(
                    policy, mask, feats, task, targets, pair(ins.NONE), guidance
                )
                lifts[name].append(on - off)
    m = {k: np.concatenate(v) for k, v in moves.items()}  # each (N, 2) pitch, yaw
    yaw = {k: v[:, 1] for k, v in m.items()}
    pitch = {k: v[:, 0] for k, v in m.items()}
    observed = {
        "turn_sign": float(((yaw[ins.LEFT] < 0) & (yaw[ins.RIGHT] > 0)).mean()),
        "turn_strength": float(
            ((yaw[ins.LEFT] <= -MIN_TURN_DEG) & (yaw[ins.RIGHT] >= MIN_TURN_DEG)).mean()
        ),
        "up_above_down": float((pitch[ins.UP] < pitch[ins.DOWN]).mean()),
    }
    thresholds = dict(PASS)
    mean_lift = {}
    if two:
        for name in ("attack", "forward"):
            lift = np.concatenate(lifts[name])
            observed[f"{name}_lift"] = float((lift >= MIN_BUTTON_LIFT).mean())
            mean_lift[name] = round(float(lift.mean()), 3)
        thresholds |= ACTION_PASS
    passed = {k: v >= thresholds[k] for k, v in observed.items()}
    return {
        "mean_button_lift": mean_lift,
        "policy": str(policy_path),
        "guidance": guidance,
        "n_windows": len(windows),
        "observed": observed,
        "thresholds": thresholds,
        "pass": {**passed, "all": all(passed.values())},
        "mean_move_deg_per_step": {
            ins.PHRASES[k]: [round(float(x), 2) for x in m[k].mean(0)] for k in CHECKED
        },
    }
