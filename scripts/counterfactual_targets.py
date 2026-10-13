"""Does a trained target-conditioned policy use its targets? A counterfactual check (free, CPU).

Takes a checkpoint (``policy.pt`` from a system2-graph E1 arm) and real DINOv3
tokens of a crafting clip with the menu open (an extract shard, e.g. the
dry-run shard). It holds one menu-click target at each of several screen
points in turn, and records the policy's expected cursor move for the last
step of a window. If the policy uses the target, the move should point
towards it: the cosine between the expected move and (target - cursor)
should be clearly positive for every placement. With the targets blanked, the
move should not depend on placement at all.

    python scripts/counterfactual_targets.py <policy.pt> <extract_shard_base> <parquet> [clip_index]

``extract_shard_base`` is the path without suffix, e.g.
``…/shards/shard-000``. ``parquet`` is the clip's GameWAM parquet, used for
the cursor position.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

from mcgnn.features.quantize import dequantize
from mcgnn.fusion import Targets
from mcgnn.objectives import CameraLookup
from mcgnn.policy import Policy, PolicyConfig
from mcgnn.targets.geometry import FRAME_H, FRAME_W, patch_of_point
from mcgnn.targets.tracker import KIND_GUI

PLACEMENTS = {  # offsets from the cursor, px
    "left": (-120.0, 0.0),
    "right": (120.0, 0.0),
    "up": (0.0, -70.0),
    "down": (0.0, 70.0),
}


def targets_at(points: list[tuple[float, float]] | None, steps: int, k: int) -> Targets:
    """One GUI target per step at ``points[s]`` (None = no target), batch of one."""
    kind = torch.zeros(1, steps, k, dtype=torch.long)
    mask = torch.zeros(1, steps, k, 576, dtype=torch.bool)
    visible = torch.zeros(1, steps, k, dtype=torch.bool)
    screen = torch.zeros(1, steps, k, 2)
    if points is not None:
        for s, (x, y) in enumerate(points):
            kind[0, s, 0] = KIND_GUI
            mask[0, s, 0, patch_of_point(x, y)] = True
            visible[0, s, 0] = True
            screen[0, s, 0] = torch.tensor([2 * x / FRAME_W - 1, 2 * y / FRAME_H - 1])
    zeros = torch.zeros(1, steps, k)
    return Targets(kind, mask, visible, visible.clone(), torch.zeros(1, steps, k, 2), zeros, screen)


def expected_move(policy: Policy, lookup: CameraLookup, feats, task, targets) -> np.ndarray:
    """Expected (pitch, yaw) degrees over the last step's ticks (as ``mcgnn.aim``)."""
    with torch.no_grad():
        bl, co = policy(feats, task, targets, torch.Generator().manual_seed(0))
    class_deg = lookup.centres[lookup.joint_to_bins]
    p_move = bl[0, -1].float().softmax(-1)[:, lookup.camera_on].sum(-1)  # (ticks,)
    move = (p_move[:, None] * (co[0, -1].float().softmax(-1) @ class_deg)).sum(0)
    return move.numpy()


def main() -> None:
    """Print, per placement, the expected cursor move and its cosine to the target."""
    ckpt = torch.load(sys.argv[1], map_location="cpu")
    cfg = PolicyConfig(**ckpt["config"])
    policy = Policy(cfg).eval()
    policy.load_state_dict(ckpt["policy"])
    width = ckpt["window_steps"]
    base = sys.argv[2]
    labels = np.load(base + ".labels.npz")
    clip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    start, n = int(labels["starts"][clip]), int(labels["n_steps"][clip])
    q = np.load(base + ".features.npy", mmap_mode="r")[start + n - width : start + n]
    scales = np.load(base + ".scales.npy", mmap_mode="r")[start + n - width : start + n]
    feats = dequantize(torch.from_numpy(np.array(q)), torch.from_numpy(np.array(scales)))[None]
    state = np.stack(list(pd.read_parquet(sys.argv[3])["observation.state"]))
    cursor = state[(n - 1) * 4, 2:4].astype(float)
    task = torch.tensor([ckpt["vocab"].index("craft_item:crafting_table")])
    lookup = CameraLookup.build(torch.device("cpu"))
    print(f"fusion {cfg.fusion}; clip {labels['clip_ids'][clip]}; cursor {cursor.round()}; "
          f"menu open {bool(state[(n - 1) * 4, 5] >= 0.5)}")  # fmt: skip
    none = expected_move(policy, lookup, feats, task, targets_at(None, width, cfg.max_targets))
    print(f"  no target: expected move (pitch, yaw) {none.round(3)}")
    for name, (dx, dy) in PLACEMENTS.items():
        point = (float(cursor[0] + dx), float(cursor[1] + dy))
        move = expected_move(
            policy, lookup, feats, task, targets_at([point] * width, width, cfg.max_targets)
        )
        xy = np.array([move[1], move[0]])  # cursor x follows yaw, y follows pitch
        shift = xy - np.array([none[1], none[0]])
        cos = float(shift @ np.array([dx, dy]) / (np.linalg.norm(shift) * np.hypot(dx, dy) + 1e-9))
        print(f"  target {name:5s}: move {move.round(3)}  change vs none {shift.round(3)}  "
              f"cos(change, target dir) {cos:+.2f}")  # fmt: skip


def bearing_check(ckpt_path: str, export_npz: str, clip: int = 0) -> None:
    """Sheep: an off-screen entity target with its bearing set left, right, up or down.

    Uses a calibration token export (``scripts/modal_target_check.py``).
    The bearing is the camera move that would centre the target, so a policy
    that uses it should turn the same way: cos(change in move, bearing) > 0.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = PolicyConfig(**ckpt["config"])
    policy = Policy(cfg).eval()
    policy.load_state_dict(ckpt["policy"])
    width = ckpt["window_steps"]
    z = np.load(export_npz)
    a, b = int(z["step_offsets"][clip]), int(z["step_offsets"][clip + 1])
    rows = slice(b - width, b)
    feats = dequantize(torch.from_numpy(z["features"][rows]), torch.from_numpy(z["scales"][rows]))
    task = torch.tensor([ckpt["vocab"].index("kill_entity:sheep")])
    lookup = CameraLookup.build(torch.device("cpu"))
    k = cfg.max_targets

    def with_bearing(pitch: float, yaw: float) -> Targets:
        t = targets_at(None, width, k)
        t.kind[0, :, 0] = 1  # KIND_ENTITY, off-screen
        t.has_bearing[0, :, 0] = True
        t.visible[0, :, 0] = False
        t.bearing[0, :, 0] = torch.tensor([pitch, yaw])
        t.age[0, :, 0] = 3.0
        return t

    none = expected_move(policy, lookup, feats[None], task, targets_at(None, width, k))
    print(f"fusion {cfg.fusion}; sheep clip {z['clip_ids'][clip]}; no target move {none.round(3)}")
    for name, (p, y) in {
        "left": (0, -40),
        "right": (0, 40),
        "up": (-25, 0),
        "down": (25, 0),
    }.items():
        move = expected_move(policy, lookup, feats[None], task, with_bearing(p, y))
        change = move - none
        cos = float(change @ np.array([p, y]) / (np.linalg.norm(change) * np.hypot(p, y) + 1e-9))
        print(f"  bearing {name:5s}: move {move.round(3)} change {change.round(3)} cos {cos:+.2f}")


def visible_entity_check(ckpt_path: str, export_npz: str, clip: int = 0) -> None:
    """Sheep: a visible entity target (2 x 2 patches) placed left/right/up/down of centre.

    Mask, screen position and bearing are set consistently, as the tracker
    would deliver a target seen there. A policy that uses the target should
    turn towards it: cos(change in move, bearing) > 0.
    """
    from mcgnn.targets.geometry import COLS, bearing_of_point

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = PolicyConfig(**ckpt["config"])
    policy = Policy(cfg).eval()
    policy.load_state_dict(ckpt["policy"])
    width = ckpt["window_steps"]
    z = np.load(export_npz)
    b = int(z["step_offsets"][clip + 1])
    rows = slice(b - width, b)
    feats = dequantize(torch.from_numpy(z["features"][rows]), torch.from_numpy(z["scales"][rows]))
    task = torch.tensor([ckpt["vocab"].index("kill_entity:sheep")])
    lookup = CameraLookup.build(torch.device("cpu"))
    k = cfg.max_targets
    none = expected_move(policy, lookup, feats[None], task, targets_at(None, width, k))
    print(f"fusion {cfg.fusion}; sheep clip {z['clip_ids'][clip]}; no target move {none.round(3)}")
    for name, (x, y) in {
        "left": (120.0, 180.0), "right": (520.0, 180.0), "up": (320.0, 60.0), "down": (320.0, 300.0)
    }.items():  # fmt: skip
        t = targets_at(None, width, k)
        p0 = patch_of_point(x, y)
        t.kind[0, :, 0] = 1
        t.visible[0, :, 0] = True
        t.has_bearing[0, :, 0] = True
        t.mask[0, :, 0, [p0, p0 + 1, p0 + COLS, p0 + COLS + 1]] = True
        t.screen[0, :, 0] = torch.tensor([2 * x / FRAME_W - 1, 2 * y / FRAME_H - 1])
        pitch, yaw = bearing_of_point(x + 10, y + 10)
        t.bearing[0, :, 0] = torch.tensor([pitch, yaw])
        move = expected_move(policy, lookup, feats[None], task, t)
        change = move - none
        cos = float(
            change @ np.array([pitch, yaw]) / (np.linalg.norm(change) * np.hypot(pitch, yaw) + 1e-9)
        )
        print(f"  visible {name:5s}: move {move.round(3)} change {change.round(3)} cos {cos:+.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "--visible":
        visible_entity_check(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
        sys.exit()
    if sys.argv[1] == "--bearing":
        bearing_check(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else:
        main()
