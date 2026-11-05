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
def vpt_rollout(
    seed: int, ticks: int, weights: str = "rl-from-foundation-2x", turns: bool = False
) -> dict[str, Any]:
    """One episode of VPT's own play (``waypoint.rollouts``), saved to the Volume.

    The decided checkpoint goes to ``waypoint/rollouts-v1/``; another checkpoint
    to ``waypoint/rollouts-<weights>/``; with scripted turns, ``-turns`` is added.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    import mcgnn

    started = time.time()
    folder = ROLLOUTS_DIR if weights == "rl-from-foundation-2x" else f"waypoint/rollouts-{weights}"
    folder += "-turns" if turns else ""
    out = modal_app.VOLUME_ROOT / folder
    if (out / f"seed{seed}.npz").exists():
        return {"seed": seed, "skipped": "already recorded"}
    package_parent = str(Path(mcgnn.__file__).resolve().parent.parent)
    command = [
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24",
        sys.executable, "-u", "-m", "mcgnn.waypoint.rollouts", str(out), str(seed), str(ticks),
        "/tmp/vpt", weights, "turns" if turns else "no-turns",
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
def rollouts(
    episodes: int = 16,
    ticks: int = 1200,
    first_seed: int = 0,
    weights: str = "rl-from-foundation-2x",
    turns: bool = False,
) -> None:
    """Record ``episodes`` episodes in parallel and print each summary and the total cost."""
    seeds = list(range(first_seed, first_seed + episodes))
    total = 0.0
    n = len(seeds)
    for summary in vpt_rollout.map(seeds, [ticks] * n, [weights] * n, [turns] * n):
        total += float(summary.get("cost_usd_est", 0.0))
        print(json.dumps(summary), flush=True)
    print(f"TOTAL_COST_USD_EST {total:.3f}")


FOLLOWER_RES = Resources(cpu=8.0, memory_mb=32 * 1024, gpu="L4")
FOLLOWER_DIR = "waypoint/follower-v1"


@app.function(
    image=modal_app.sim_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=FOLLOWER_RES.gpu,
    cpu=FOLLOWER_RES.cpu,
    memory=FOLLOWER_RES.memory_mb,
    timeout=45 * 60,
    retries=0,
    scaledown_window=2,
)
def train_follower(
    steps: int = 1500,
    tag: str = "",
    data: str = ROLLOUTS_DIR,
    weights: str = "rl-from-foundation-2x",
) -> dict[str, Any]:
    """Fit the waypoint follower and run its offline gate (``waypoint.train_follower``).

    Reads ``data`` (a rollouts folder on the Volume); writes ``waypoint/follower-v1<tag>/``
    (``result.json``, ``follower.pt``). Estimated (2026-11-05, unmeasured): an L4
    for 15–25 minutes at 1,500 steps, about $0.3–0.5.
    """
    from pathlib import Path

    from mcgnn.waypoint.train_follower import FollowerConfig, run

    started = time.time()
    out = modal_app.VOLUME_ROOT / (FOLLOWER_DIR + tag)
    cfg = FollowerConfig(steps=steps, weights=weights)
    result = run(modal_app.VOLUME_ROOT / data, out, Path("/tmp/vpt"), cfg)
    result["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, FOLLOWER_RES.gpu, FOLLOWER_RES.cpu, FOLLOWER_RES.memory_mb / 1024
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    modal_app.volume.commit()
    return result


@app.local_entrypoint()
def follower(
    steps: int = 1500,
    tag: str = "",
    data: str = ROLLOUTS_DIR,
    weights: str = "rl-from-foundation-2x",
) -> None:
    """Train the follower once and print its result."""
    print(json.dumps(train_follower.remote(steps, tag, data, weights), indent=2))


LATENTS_RES = Resources(cpu=8.0, memory_mb=32 * 1024, gpu="L4")
LATENTS_DIR = "waypoint/latents-v1"
LATENT_FOLDERS = (
    "rollouts-v1",
    "rollouts-foundation-model-2x",
    "rollouts-foundation-model-2x-turns",
)


@app.function(
    image=modal_app.sim_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=LATENTS_RES.gpu,
    cpu=LATENTS_RES.cpu,
    memory=LATENTS_RES.memory_mb,
    timeout=30 * 60,
    retries=0,
    scaledown_window=2,
)
def vpt_latents(weights: str = "foundation-model-2x") -> dict[str, Any]:
    """VPT's hidden states over every recorded episode (``waypoint.latents``).

    Writes ``waypoint/latents-v1/<data set>/seed<seed>.npz``; an episode already
    there is skipped. Estimated (2026-11-05): an L4 for 3–8 minutes, about $0.05–0.15.
    """
    from pathlib import Path

    from mcgnn.waypoint.latents import run

    started = time.time()
    root = modal_app.VOLUME_ROOT / "waypoint"
    result = run(root, list(LATENT_FOLDERS), modal_app.VOLUME_ROOT / LATENTS_DIR,
                 Path("/tmp/vpt"), weights)  # fmt: skip
    result["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, LATENTS_RES.gpu, LATENTS_RES.cpu, LATENTS_RES.memory_mb / 1024
    )
    modal_app.volume.commit()
    return result


@app.local_entrypoint()
def latents(weights: str = "foundation-model-2x") -> None:
    """Compute the latents once and print the counts and cost."""
    print(json.dumps(vpt_latents.remote(weights), indent=2))
