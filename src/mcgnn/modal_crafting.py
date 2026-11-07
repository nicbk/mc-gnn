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
RUN_TAG = "v6"  # v5: one fold, 3 seeds, no augmentation (results-v5.md)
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


FLOOR_ARM = "gps_plain"  # arm 1, the no-position floor: one seed per fold (C15)
SEEDS, FOLDS = (0, 1, 2, 3, 4), (0, 1, 2)


def v6_runs() -> list[tuple[str, int, int]]:
    """Every ``(arm, fold, seed)`` of C15's plan: 5 seeds per arm and fold, arm 1 one."""
    from mcgnn.crafting.arms import ARMS

    return [(arm, f, s) for arm in ARMS for f in FOLDS
            for s in (SEEDS[:1] if arm == FLOOR_ARM else SEEDS)]  # fmt: skip


def run_name(arm: str, fold: int, seed: int) -> str:
    """A run's name on the Volume, e.g. ``gps_gine_f1_s3``."""
    return f"{arm}_f{fold}_s{seed}"


@app.function(gpu=TRAIN_GPUS, cpu=4, memory=24_576, timeout=90 * 60, retries=0, scaledown_window=2,
              volumes={modal_app.VOLUME_MOUNT: volume})  # fmt: skip
def train_run(arm: str, fold: int, seed: int, code_version: str) -> dict:
    """Train one (arm, fold, seed) on the Volume's table; cached by ``RUN_TAG`` and the run name."""
    import torch

    from mcgnn.crafting import agent, train
    from mcgnn.crafting.graph import Thresholds

    out = ROOT / "runs" / RUN_TAG / run_name(arm, fold, seed)
    if (out / "policy.json").exists():
        return json.loads((out / "policy.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    table = ROOT / "table"
    t = train.load(table, fold=fold)
    t0 = time.time()
    policy, record = train.run(t, arm, seed, Thresholds.load(table), "cuda")
    record |= {"fold": fold, "code_version": code_version, "gpu": torch.cuda.get_device_name(0),
               "wall_seconds": round(time.time() - t0)}  # fmt: skip
    agent.save(policy.cpu(), arm, record, out / "policy.pt")
    volume.commit()
    return record


@app.local_entrypoint()
def train() -> None:
    """Train every run of C15's plan (``v6_runs``), each on its own GPU container."""
    import subprocess

    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for record in train_run.starmap([(a, f, s, code) for a, f, s in v6_runs()]):
        keys = ("arm", "fold", "seed", "val_move_acc", "seconds", "gpu")
        print(json.dumps({k: record[k] for k in keys}))


def segments(fold: int, seed: int) -> list[dict]:
    """One run's evaluation segments (C14, C15).

    The fold's held-out recipes and half the seen ones (alternating by seed), each normal
    (empty grid) and shifted (a shifted first item).
    """
    from mcgnn.crafting.recipes import all_recipes, held_out, transforms

    held = list(held_out(fold))
    seen = [r for r in all_recipes() if r not in held][seed % 2 :: 2]
    movable = lambda rs: [r for r in rs if len(transforms(r)) > 1]  # noqa: E731
    return [
        {"group": "held", "recipes": held, "trials": 5, "condition": "normal", "videos": 2},
        {"group": "seen", "recipes": seen, "trials": 1, "condition": "normal", "videos": 0},
        {"group": "held_shift", "recipes": movable(held), "trials": 4, "condition": "shifted",
         "videos": 1},
        {"group": "seen_shift", "recipes": movable(seen), "trials": 1, "condition": "shifted",
         "videos": 0},
    ]  # fmt: skip


EVAL_TIMEOUT_S = 3 * 3600


@app.function(image=modal_app.sim_image, cpu=4, memory=12_288, timeout=EVAL_TIMEOUT_S, retries=0,
              scaledown_window=2, volumes={modal_app.VOLUME_MOUNT: volume},
              secrets=[modal_app.hf_secret])  # DINOv3 is gated  # fmt: skip
def eval_run(run: str, segs: list[dict]) -> dict:
    """Evaluate a trained run (``oracle_f<fold>`` for the oracle) on ``segs``; resumes from Volume.

    One container and one simulator for all of a run's segments (``run_eval``).
    """
    import os
    import subprocess
    import sys

    import mcgnn

    out = ROOT / "eval" / RUN_TAG / run
    out.mkdir(parents=True, exist_ok=True)
    oracle = run.startswith("oracle")
    checkpoint = "oracle" if oracle else str(ROOT / "runs" / RUN_TAG / run / "policy.pt")
    args = {"checkpoint": checkpoint, "table": str(ROOT / "table"), "out": str(out),
            "threads": 4, "label": run, "segments": segs}  # fmt: skip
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

    summary = {"run": run, "returncode": code}
    for seg in segs:
        path = out / seg["group"] / "trials.jsonl"
        rows = read_trials(path) if path.exists() else []
        summary[seg["group"]] = f"{sum(bool(r.get('success')) for r in rows)}/{len(rows)}"
        summary["setup_errors"] = summary.get("setup_errors", 0) + sum("error" in r for r in rows)
    seconds = time.time() - t0
    summary["seconds"] = round(seconds)
    summary["cost_usd"] = round(
        seconds * (4 * costs.CPU_CORE_RATE_PER_S + 12 * costs.MEMORY_GIB_RATE_PER_S), 3
    )
    return summary


@app.local_entrypoint()
def evaluate() -> None:
    """Evaluate every run of C15's plan and the oracle on each fold (both halves of the seen)."""
    jobs = [(run_name(a, f, s), segments(f, s)) for a, f, s in v6_runs()]
    for f in FOLDS:
        both = segments(f, 0)
        for seg, other in zip(both, segments(f, 1), strict=True):
            seg["recipes"] = sorted(set(seg["recipes"]) | set(other["recipes"]))
        jobs.append((f"oracle_f{f}", both))
    total = 0.0
    for r in eval_run.starmap(jobs):
        total += r["cost_usd"]
        print(json.dumps(r))
    print(json.dumps({"total_cost_usd": round(total, 3)}))
