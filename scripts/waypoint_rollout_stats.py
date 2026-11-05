"""How varied is VPT's own movement? The hindsight waypoints its play would give.

    modal volume get mcgnn-data waypoint/rollouts-v1 outputs/waypoint/
    python scripts/waypoint_rollout_stats.py outputs/waypoint/rollouts-v1

For every tick ``t`` and horizon ``k`` (20, 60, 100 ticks: 1, 3, 5 s), the
hindsight goal is where VPT was at ``t + k``, in VPT's own frame at ``t``
(forward and right, in blocks). A follower can only learn goals the data
contains, so this prints, per horizon: the median distance, the share where VPT
barely moved (under 1 block), and the share of goals in each direction sector
(ahead within 45°, left, right, behind), plus how much VPT turned.

Minecraft's yaw: 0 faces +z, 90 faces -x; facing +z, the right hand points -x.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HORIZONS = (20, 60, 100)


def goals(pos: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(forward, right)`` blocks to the position ``k`` ticks later, and the yaw change (°)."""
    yaw = np.radians(pos[:-k, 3])
    d = pos[k:, [0, 2]] - pos[:-k, [0, 2]]  # (T-k, 2): dx, dz
    forward = -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]
    right = -np.cos(yaw) * d[:, 0] - np.sin(yaw) * d[:, 1]
    turn = (pos[k:, 3] - pos[:-k, 3] + 180.0) % 360.0 - 180.0
    return forward, right, turn


def main(folder: Path) -> None:
    """Print the summary for every episode file in ``folder`` (module docstring)."""
    episodes = [np.load(p) for p in sorted(folder.glob("seed*.npz"))]
    if not episodes:
        raise SystemExit(f"no seed*.npz in {folder}")
    ticks = sum(len(e["pos"]) for e in episodes)
    print(f"{len(episodes)} episodes, {ticks} ticks ({ticks / 20 / 60:.1f} min of play)")
    print(
        f"forward pressed {np.mean(np.concatenate([e['forward'] for e in episodes])):.2f}, "
        f"attack {np.mean(np.concatenate([e['attack'] for e in episodes])):.2f}, "
        f"jump {np.mean(np.concatenate([e['jump'] for e in episodes])):.2f} of ticks"
    )
    for k in HORIZONS:
        parts = [goals(e["pos"], k) for e in episodes if len(e["pos"]) > k]
        fwd = np.concatenate([p[0] for p in parts])
        right = np.concatenate([p[1] for p in parts])
        turn = np.concatenate([p[2] for p in parts])
        dist = np.hypot(fwd, right)
        bearing = np.degrees(np.arctan2(right, fwd))
        moved = dist >= 1.0
        sector = {
            "ahead": np.abs(bearing) <= 45,
            "right": (bearing > 45) & (bearing <= 135),
            "left": (bearing < -45) & (bearing >= -135),
            "behind": np.abs(bearing) > 135,
        }
        shares = ", ".join(f"{name} {np.mean(s[moved]):.2f}" for name, s in sector.items())
        print(
            f"k={k:3d} ticks: median distance {np.median(dist):.1f} blocks, "
            f"under 1 block {1 - moved.mean():.2f}; of the rest: {shares}; "
            f"median |turn| {np.median(np.abs(turn)):.0f} deg"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
