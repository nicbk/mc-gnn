"""Pilot of pipeline v2 on one L4: extract one small shard, then train briefly on it.

Measures what the full gate run's cost estimate needs: extraction seconds per
clip and per step, training seconds per window, GPU utilisation, peak memory
and Volume write time. It runs the production code paths (the shard worker
script and ``mcgnn.stages.train.run``) with DINOv3 and ``n_shards=64``, shard 0
(about 90 clips), against the gate's prepared split.

Ran once on 2026-10-12 (results in features/feasibility-gate/status.md), against
the pre-pack extract interface; kept as the record of how they were measured.

Same image, Volume and Hugging Face secret as ``mcgnn.modal_app``; kept out of
the production app. Hard stop 15 min (about $0.45 at most). Writes
``/vol/pilot/<RUN>/pilot.json``; once that exists, a relaunch returns it
instead of paying again. Launch, from the repository root:

    modal run --detach scripts/modal_pilot.py
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from mcgnn import costs
from mcgnn.modal_app import SHARD_RES, VOLUME_MOUNT, hf_secret, image, volume
from mcgnn.resource_monitor import Monitor

app = modal.App("mcgnn-pilot", image=image)
PREPARE_KEY = "64a7f8ab751bbc3450a098cb6183693c4ec346a907920b42309b087ef584cfec"
RUN = "v2-dinov3-shard0of64"
WORK = Path(VOLUME_MOUNT) / "pilot" / RUN
TRAIN_EPOCHS = 6  # about 2 optimiser steps each on ~80 training clips
TIMEOUT_S = 15 * 60


def _rates(
    extract_summary: dict[str, Any], train_summary: dict[str, Any], history: list[dict[str, Any]]
) -> dict[str, float]:
    """Per-unit rates for the cost model.

    Epoch 0 includes one-off start-up costs, so the steady-state training rates
    use the later epochs.
    """
    later = history[1:]
    n_train, n_val = int(train_summary["n_train"]), max(int(train_summary["n_val"]), 1)
    encode = float(extract_summary["encode_seconds"])
    rates = {
        "extract_seconds_per_clip": encode / extract_summary["n_clips"],
        "extract_seconds_per_step": encode / extract_summary["n_steps"],
        "train_seconds_per_window": sum(h["train_seconds"] for h in later) / (len(later) * n_train),
        "val_seconds_per_clip": sum(h["val_seconds"] for h in later) / (len(later) * n_val),
        "epoch0_train_seconds": float(history[0]["train_seconds"]),
    }
    return {k: round(v, 5) for k, v in rates.items()}


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=TIMEOUT_S,
    retries=0,
    scaledown_window=2,
    gpu=SHARD_RES.gpu,
    cpu=SHARD_RES.cpu,
    memory=SHARD_RES.memory_mb,
)
def pilot() -> dict[str, Any]:
    """Extract the shard, train on it, and return (and store) the measurements."""
    import os
    import sys

    import torch

    import mcgnn
    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.configs.train import TrainConfig
    from mcgnn.modal_app import _environment
    from mcgnn.stages import train as train_stage

    result_path = WORK / "pilot.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    # Modal restarts a killed container even with retries=0; a second attempt
    # stops here instead of paying again (delete WORK to rerun on purpose).
    attempts = WORK / "attempts.json"
    if attempts.exists():
        raise RuntimeError(f"an earlier attempt did not finish ({attempts.read_text()}); see logs")
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    attempts.write_text(json.dumps({"started": started}))
    volume.commit()

    cfg = FeatureConfig(encoder="dinov3_vitl", n_shards=64)
    extract_dir, train_dir = WORK / "extract", WORK / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    args_path, summary_path = WORK / "args.json", WORK / "extract_summary.json"
    args_path.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "volume_root": VOLUME_MOUNT,
                "prepare_dir": f"{VOLUME_MOUNT}/results/{PREPARE_KEY}",
                "result_dir": str(extract_dir),
                "shard": 0,
                "device": "cuda",
                "decode_workers": int(SHARD_RES.cpu) - 2,
                "summary_path": str(summary_path),
            }
        )
    )
    env = {**os.environ, "PYTHONPATH": str(Path(mcgnn.__file__).resolve().parent.parent)}
    command = [sys.executable, "-u", "-X", "faulthandler", "-m", "mcgnn.stages.extract",
               str(args_path)]  # fmt: skip

    with Monitor() as monitor:
        monitor.phase = "extract"
        t0 = time.time()
        returncode = subprocess.run(command, check=False, env=env).returncode
        extract_wall = time.time() - t0
        if returncode != 0:
            volume.commit()
            raise RuntimeError(f"extract exited with {returncode}; see the logs")
        monitor.phase = "commit"
        t0 = time.time()
        volume.commit()
        commit_seconds = time.time() - t0
        monitor.phase = "train"
        t0 = time.time()
        train_summary = train_stage.run(
            TrainConfig(epochs=TRAIN_EPOCHS), extract_dir, train_dir, torch.device("cuda")
        )
        train_wall = time.time() - t0
        monitor.phase = "done"
    extract_summary = json.loads(summary_path.read_text())
    history = json.loads((train_dir / "metrics.json").read_text())["history"]

    rates = _rates(extract_summary, train_summary, history)
    seconds = time.time() - started
    result = {
        "run": RUN,
        "extract_config": asdict(cfg),
        "prepare_key": PREPARE_KEY,
        "train_epochs": TRAIN_EPOCHS,
        "extract": extract_summary,
        "extract_wall_seconds": round(extract_wall, 1),
        "volume_commit_seconds": round(commit_seconds, 1),
        "train": train_summary,
        "train_wall_seconds": round(train_wall, 1),
        "history": history,
        "rates": rates,
        "monitor": monitor.stats(),
        "environment": _environment(),
        "resources": asdict(SHARD_RES),
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, SHARD_RES.gpu, SHARD_RES.cpu, SHARD_RES.memory_mb / 1024
        ),
    }
    result_path.write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    """Run the pilot and print its result."""
    print(json.dumps(pilot.remote(), indent=2))
