"""Does a degree of camera action move the simulator's view as much as the data's degrees?

The policy learns camera moves in the recorded data's degrees and sends them
to the simulator as the same numbers. In the recorded data, one degree of yaw
shifts the background by about 2.65 px at 640 px wide (phase correlation;
features/system2-graph/status.md), against the 4.49 px a 70° vertical field
of view predicts at the image centre (focal length 257 px). If the simulator
gives about 4.49, the data's "degrees" are not the simulator's, and every
learned turn is the wrong size online.

This sends known camera actions in the sheep task's world (its seed, biome
and resolution, as the evaluation builds it) and measures the frame-to-frame
shift: yaw 1, 2, 5 and 10 degrees per tick, and pitch 2 and 5, each 4 times
in both directions. It reports the median pixels per degree. A frame where a
mob moved more than the camera is an outlier, and the median ignores it.

Run inside a virtual display (``modal_s2.camera_scale``):

    xvfb-run -a python -m mcgnn.evaluation.camera_scale out.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

YAWS = (1.0, 2.0, 5.0, 10.0)
PITCHES = (2.0, 5.0)
REPEATS = 4
SETTLE_TICKS = 100  # no-op ticks after reset, so the world has loaded around the player
DATA_PX_PER_DEG = 2.65  # recorded data, yaw, 640 px wide
FOV_PX_PER_DEG = 4.49  # 70° vertical field of view at the image centre


# The world area of a 640x360 frame: without the hotbar and chat text (bottom), the held
# item (right) and the tutorial box (top right). The static, high-contrast HUD otherwise
# dominates the correlation and pins the shift at 0 (first run, 2026-10-12).
WORLD = (slice(40, 280), slice(20, 460))


def shift_px(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> tuple[float, float]:
    """``(dx, dy)`` pixels the world moved from frame ``a`` to frame ``b`` (phase correlation).

    Positive dx: the content moved right (the camera turned left). Only the
    ``WORLD`` crop is compared.
    """
    ga = a[WORLD].astype(np.float32).mean(-1)
    gb = b[WORLD].astype(np.float32).mean(-1)
    ga -= ga.mean()
    gb -= gb.mean()
    window = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1]))  # no edge peak at 0
    ga, gb = ga * window, gb * window
    r = np.fft.fft2(gb) * np.conj(np.fft.fft2(ga))
    r /= np.abs(r) + 1e-9
    c = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(int(c.argmax()), c.shape)
    h, w = c.shape
    return float(dx - w if dx > w // 2 else dx), float(dy - h if dy > h // 2 else dy)


def measure() -> dict[str, Any]:
    """Run the actions in the simulator and summarise the pixels per degree."""
    from PIL import Image

    from mcgnn.evaluation.tasks import TASKS
    from mcgnn.evaluation.worker import _make_sim

    sim = _make_sim(TASKS["kill_entity:sheep"])
    obs, _ = sim.reset()
    for _ in range(SETTLE_TICKS):
        obs, *_ = sim.step(sim.noop_action())
    frames_dir = Path(sys.argv[1]).with_suffix("")  # frames for checking by eye
    frames_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(obs["image"]).save(frames_dir / "settled.png")
    contrast = float(obs["image"].astype(np.float32).std())

    def turn(pitch: float, yaw: float) -> tuple[float, float]:
        nonlocal obs
        before = obs["image"]
        action = sim.noop_action()
        action["camera"] = np.array([pitch, yaw], dtype=np.float64)
        obs, *_ = sim.step(action)
        return shift_px(before, obs["image"])

    rows: list[dict[str, float]] = []
    bursts: list[dict[str, float]] = []  # cumulative shift over each burst of REPEATS
    for yaw in YAWS:
        for sign in (1.0, -1.0):
            start = obs["image"]
            for _ in range(REPEATS):
                dx, dy = turn(0.0, sign * yaw)
                rows.append({"axis": 1, "deg": sign * yaw, "dx": dx, "dy": dy})
            # One no-op, in case a frame lags its action by a tick.
            obs, *_ = sim.step(sim.noop_action())
            bdx, _ = shift_px(start, obs["image"])
            bursts.append({"deg": sign * yaw * REPEATS, "dx": bdx})
            if yaw == 10.0:
                Image.fromarray(obs["image"]).save(
                    frames_dir / f"after_yaw_{sign * yaw:+.0f}x4.png"
                )
    for pitch in PITCHES:
        for sign in (1.0, -1.0):
            for _ in range(REPEATS):
                dx, dy = turn(sign * pitch, 0.0)
                rows.append({"axis": 0, "deg": sign * pitch, "dx": dx, "dy": dy})
    sim.close()

    def per_degree(axis: int) -> dict[str, Any]:
        mine = [r for r in rows if r["axis"] == axis]
        moved = np.array([r["dx"] if axis == 1 else r["dy"] for r in mine])
        deg = np.array([r["deg"] for r in mine])
        ratio = -moved / deg  # turning right (+yaw) moves the content left (-dx)
        by_size = {
            str(abs(d)): round(float(np.median(ratio[np.abs(deg) == abs(d)])), 2)
            for d in sorted({abs(x) for x in deg})
        }
        return {"median_px_per_deg": round(float(np.median(ratio)), 2), "by_degrees": by_size}

    yaw, pitch = per_degree(1), per_degree(0)
    burst_ratio = [-b["dx"] / b["deg"] for b in bursts if abs(b["deg"]) <= 20]
    return {
        "contrast_std": round(contrast, 1),
        "bursts": bursts,
        "burst_px_per_deg_yaw": round(float(np.median(burst_ratio)), 2) if burst_ratio else None,
        "yaw": yaw,
        "pitch": pitch,
        "data_px_per_deg_yaw": DATA_PX_PER_DEG,
        "fov_px_per_deg": FOV_PX_PER_DEG,
        "sim_over_data_yaw": round(yaw["median_px_per_deg"] / DATA_PX_PER_DEG, 2),
        "rows": rows,
    }


def main() -> None:
    """Script entry point: measure and write the JSON to ``sys.argv[1]``."""
    result = measure()
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=2)
    print("CAMERA_SCALE", json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
