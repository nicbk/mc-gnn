"""Modal jobs of the relational crafting experiment (features/relational-crafting/index.md).

- ``encode``: crops → DINO vectors (below);
- ``train``: every (arm, seed) at once, one GPU each (``train_run``), from the
  table on the Volume (``/vol/crafting/table``, uploaded with ``modal volume put``);
- ``evaluate``: every trained run in the simulator, one CPU container per run
  and recipe group (``eval_run``).

Results are kept on the Volume under ``/vol/crafting``, keyed by arm and
seed; asking again for a finished run returns its stored record (a changed
input needs a new key: ``RUN_TAG``).

``encode_crops``: the de-duplicated slot crops (``crafting.features.build``) →
DINOv3 vectors, on one GPU per chunk. About 300k crops: too slow for the
laptop's CPU, a few minutes on a GPU. Run with
``modal run src/mcgnn/modal_crafting.py::encode --table outputs/crafting/table``;
it writes ``vectors.npy`` beside ``crops.npy`` and prints the cost.

Every call has a hard timeout; containers scale down two seconds after their
last call.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

from mcgnn import costs, modal_app

app = modal.App("mcgnn-crafting", image=modal_app.image)
volume = modal_app.volume
ROOT = Path(modal_app.VOLUME_MOUNT) / "crafting"
# v1 exact-slot metric; v2 raw DINO (slot leak); v3 codebook merged iron+gold;
# v4 output slot coded like its material (results in features/relational-crafting); 2026-11-07
RUN_TAG = "v5"
TRAIN_GPUS = ["L4", "A10G"]
GPU = "A10G"
CHUNK = 40_000  # crops per call (40k × 768 B = 31 MB in, 82 MB out as float16)


@app.function(gpu=GPU, cpu=4, memory=16_384, timeout=20 * 60, retries=0, scaledown_window=2,
              secrets=[modal_app.hf_secret])  # fmt: skip
def encode_crops(chunk: bytes) -> tuple[bytes, float]:
    """``np.save`` bytes of ``(N, 16, 16, 3)`` uint8 -> ``np.save`` bytes of ``(N, 1024)`` f16."""
    import numpy as np
    import torch

    from mcgnn.crafting.features import CropEncoder

    t0 = time.time()
    crops = np.load(io.BytesIO(chunk))
    vectors = CropEncoder("cuda", torch.bfloat16)(crops, batch=1024).astype(np.float16)
    buf = io.BytesIO()
    np.save(buf, vectors)
    return buf.getvalue(), time.time() - t0


@app.local_entrypoint()
def encode(table: str) -> None:
    """Local entrypoint.

    encode ``table/crops.npy`` on GPU containers and write ``vectors.npy`` and ``vectors.json``
    (with a cost bound) next to it.
    """
    import numpy as np

    out = Path(table)
    crops = np.load(out / "crops.npy")
    chunks = []
    for i in range(0, len(crops), CHUNK):
        buf = io.BytesIO()
        np.save(buf, crops[i : i + CHUNK])
        chunks.append(buf.getvalue())
    t0 = time.time()
    results = list(encode_crops.map(chunks))
    vectors = np.concatenate([np.load(io.BytesIO(r[0])) for r in results])
    if vectors.shape != (len(crops), 1024):
        raise ValueError(f"got {vectors.shape} for {len(crops)} crops")
    np.save(out / "vectors.npy", vectors)
    gpu_seconds = sum(r[1] for r in results)
    # Billed time also covers each container's start (model load): bound it by the wall time
    # of the whole map times the number of containers.
    bound = (time.time() - t0) * len(chunks)
    record = {"crops": len(crops), "chunks": len(chunks), "gpu": GPU,
              "compute_seconds": round(gpu_seconds, 1), "billed_seconds_bound": round(bound, 1),
              "cost_bound_usd": round(bound * (costs.GPU_RATE_PER_S["A10"] + 4 *
                                               costs.CPU_CORE_RATE_PER_S + 16 *
                                               costs.MEMORY_GIB_RATE_PER_S), 3)}  # fmt: skip
    (out / "vectors.json").write_text(json.dumps(record))
    print(json.dumps(record))


@app.function(gpu=TRAIN_GPUS, cpu=4, memory=24_576, timeout=90 * 60, retries=0, scaledown_window=2,
              volumes={modal_app.VOLUME_MOUNT: volume})  # fmt: skip
def train_run(arm: str, seed: int, code_version: str) -> dict:
    """Train one (arm, seed) on the Volume's table; cached by ``RUN_TAG``, arm and seed."""
    import torch

    from mcgnn.crafting import agent, train
    from mcgnn.crafting.graph import Thresholds

    out = ROOT / "runs" / RUN_TAG / f"{arm}_s{seed}"
    if (out / "policy.json").exists():
        return json.loads((out / "policy.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    table = ROOT / "table"
    t = train.load(table)
    t0 = time.time()
    policy, record = train.run(t, arm, seed, Thresholds.load(table), "cuda")
    record |= {"code_version": code_version, "gpu": torch.cuda.get_device_name(0),
               "wall_seconds": round(time.time() - t0)}  # fmt: skip
    agent.save(policy.cpu(), arm, record, out / "policy.pt")
    volume.commit()
    return record


@app.local_entrypoint()
def train(arms: str = "all", seeds: str = "0,1,2") -> None:
    """Local entrypoint.

    train every (arm, seed) of ``arms`` x ``seeds`` (comma-separated) on its own GPU container and
    print each run's record.
    """
    import subprocess

    from mcgnn.crafting.arms import ARMS

    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    chosen = ARMS if arms == "all" else tuple(arms.split(","))
    jobs = [(a, int(s), code) for a in chosen for s in seeds.split(",")]
    for record in train_run.starmap(jobs):
        print(json.dumps({k: record[k] for k in ("arm", "seed", "val_move_acc", "seconds", "gpu")}))


EVAL_TIMEOUT_S = 3 * 3600


@app.function(image=modal_app.sim_image, cpu=4, memory=12_288, timeout=EVAL_TIMEOUT_S, retries=0,
              scaledown_window=2, volumes={modal_app.VOLUME_MOUNT: volume},
              secrets=[modal_app.hf_secret])  # DINOv3 is gated  # fmt: skip
def eval_run(run: str, group: str, recipes: list[str], trials: int) -> dict:
    """Evaluate a trained run (``"oracle"`` for the oracle) on ``recipes``; resumes from Volume."""
    import os
    import subprocess
    import sys

    import mcgnn

    out = ROOT / "eval" / RUN_TAG / run / group
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = "oracle" if run == "oracle" else str(ROOT / "runs" / RUN_TAG / run / "policy.pt")
    args = {"checkpoint": checkpoint, "table": str(ROOT / "table"), "recipes": recipes,
            "trials": trials, "out": str(out), "threads": 4, "label": run,
            "videos_per_recipe": 3 if group == "held" else 1}  # fmt: skip
    (out / "args.json").write_text(json.dumps(args))
    command = ["timeout", str(EVAL_TIMEOUT_S - 300), "xvfb-run", "-a", "-s",
               "-screen 0 1024x768x24", sys.executable, "-u", "-m",
               "mcgnn.crafting.run_eval", str(out / "args.json")]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(Path(mcgnn.__file__).resolve().parent.parent)}
    t0 = time.time()
    proc = subprocess.Popen(command, env=env)
    while True:
        try:
            code = proc.wait(timeout=120)
            break
        except subprocess.TimeoutExpired:
            volume.commit()  # keep finished trials if the container dies
    volume.commit()
    from mcgnn.crafting.run_eval import read_trials

    rows = read_trials(out / "trials.jsonl") if (
        out / "trials.jsonl").exists() else []  # fmt: skip
    seconds = time.time() - t0
    cost = seconds * (4 * costs.CPU_CORE_RATE_PER_S + 12 * costs.MEMORY_GIB_RATE_PER_S)
    return {"run": run, "group": group, "returncode": code, "trials": len(rows),
            "successes": sum(bool(r.get("success")) for r in rows),
            "setup_errors": sum("error" in r for r in rows), "seconds": round(seconds),
            "cost_usd": round(cost, 3)}  # fmt: skip


@app.local_entrypoint()
def evaluate(runs: str, seen_trials: int = 2, held_trials: int = 20, chunks: int = 1) -> None:
    """Each run on the held-out recipes, and on the seen ones split over ``chunks`` containers.

    Chunks shorten the wall time; the cost is about the same (each container
    also pays one Minecraft launch per recipe it holds).
    """
    from mcgnn.crafting.recipes import HELD_OUT, all_recipes

    seen = [r for r in all_recipes() if r not in HELD_OUT]
    groups = [("held", list(HELD_OUT), held_trials)]
    groups += [(f"seen{c}", seen[c::chunks], seen_trials) for c in range(chunks)]
    jobs = [(run, g, recipes, n) for run in runs.split(",") for g, recipes, n in groups]
    total = 0.0
    for r in eval_run.starmap(jobs):
        total += r["cost_usd"]
        print(json.dumps(r))
    print(json.dumps({"total_cost_usd": round(total, 3)}))
