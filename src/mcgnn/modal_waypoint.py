"""Modal functions for the waypoint follower (``mcgnn.waypoint``).

    modal run src/mcgnn/modal_waypoint.py::rollouts --episodes 16 --ticks 1200

``rollouts`` records VPT's own play, one container per episode
(``vpt_rollout``), into ``waypoint/rollouts-v1/`` on the Volume. An episode
whose file is already there is not played again (never pay twice). Each
container has a hard stop (``timeout``) and no retries.

Cost (estimated 2026-11-05 from the simulator check's 0.13 s per VPT step on 4
CPUs): about 4–6 minutes per 1,200-tick episode on 4 CPUs and 8 GB, about
$0.02–0.03 each; 16 episodes about $0.3–0.5.
"""

from __future__ import annotations

import json
import time
from typing import Any

import modal

from mcgnn import costs, modal_app
from mcgnn.modal_app import VOLUME_MOUNT, Resources

app = modal.App("mcgnn-waypoint", image=modal_app.image)
app.include(modal_app.app)

ROLLOUT_RES = Resources(cpu=4.0, memory_mb=8 * 1024)
ROLLOUTS_DIR = "waypoint/rollouts-v1"


@app.function(
    image=modal_app.sim_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=ROLLOUT_RES.cpu,
    memory=ROLLOUT_RES.memory_mb,
    timeout=20 * 60,
    retries=0,
    scaledown_window=2,
)
def vpt_rollout(seed: int, ticks: int) -> dict[str, Any]:
    """One episode of VPT's own play (``waypoint.rollouts``), saved to the Volume."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import mcgnn

    started = time.time()
    out = modal_app.VOLUME_ROOT / ROLLOUTS_DIR
    if (out / f"seed{seed}.npz").exists():
        return {"seed": seed, "skipped": "already recorded"}
    package_parent = str(Path(mcgnn.__file__).resolve().parent.parent)
    command = [
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24",
        sys.executable, "-u", "-m", "mcgnn.waypoint.rollouts", str(out), str(seed), str(ticks),
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": package_parent}
    done = subprocess.run(command, timeout=18 * 60, env=env, capture_output=True, text=True)
    if done.returncode != 0:  # show why, not only that it failed
        raise RuntimeError(f"rollout {seed} failed:\n{done.stderr[-3000:]}\n{done.stdout[-2000:]}")
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    summary["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, None, ROLLOUT_RES.cpu, ROLLOUT_RES.memory_mb / 1024
    )
    modal_app.volume.commit()
    return summary


@app.local_entrypoint()
def rollouts(episodes: int = 16, ticks: int = 1200, first_seed: int = 0) -> None:
    """Record ``episodes`` episodes in parallel and print each summary and the total cost."""
    seeds = list(range(first_seed, first_seed + episodes))
    total = 0.0
    for summary in vpt_rollout.map(seeds, [ticks] * len(seeds)):
        total += float(summary.get("cost_usd_est", 0.0))
        print(json.dumps(summary), flush=True)
    print(f"TOTAL_COST_USD_EST {total:.3f}")
