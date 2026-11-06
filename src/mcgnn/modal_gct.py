"""Modal entry points of the graph-contrastive experiment (features/graph-contrastive-training/).

A separate app file that includes the base app (``mcgnn.modal_app``) and reuses
its window, pack and camera-label stages unchanged; every result is cached on
the Volume by key, so a rerun returns the stored record.

    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... modal run --detach src/mcgnn/modal_gct.py::data
    ... modal run --detach src/mcgnn/modal_gct.py::gct_stage_a --grid <key> --labels <key>

Functions are prefixed ``gct_`` (except ``data``, whose name is free): Modal registers
functions by name, and the base app already has ``train`` and ``evaluate``.

Stages:

- ``data``: 60 s windows (``gct.data_config.WINDOWS``) → gate → pack → grid
  extraction (CLS + 9×16 pooled patches, ``stages.grid_extract``) → camera
  labels. Estimated about $5-7 (2026-11-05), from the 2026-10-14 window run
  (300 windows of 30 s: cutting $0.07, extraction $0.51 for 44,905 steps).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from mcgnn import costs, modal_app, runs
from mcgnn.configs.grid_extract import GridFeatureConfig  # noqa: TC001
from mcgnn.modal_app import COORD_RES, SHARD_RES, VOLUME_MOUNT

app = modal.App("mcgnn-gct", image=modal_app.image)
app.include(modal_app.app)
volume = modal_app.volume


def grid_key(cfg: GridFeatureConfig, pack_key: str) -> str:
    """The grid extraction's cache key: its config, its code and the grid code, and its pack."""
    code = "+".join(
        runs.stage_code_hash(m) for m in ("mcgnn.stages.grid_extract", "mcgnn.features.grid")
    )
    return runs.cache_key("grid_extract", cfg, code, pack_key)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[modal_app.hf_secret],
    timeout=40 * 60,  # expected ~12 min per shard (56k steps; the 2026-10-14 rate)
    retries=0,
    scaledown_window=2,
    gpu=SHARD_RES.gpu,
    cpu=SHARD_RES.cpu,
    memory=SHARD_RES.memory_mb,
)
def grid_extract_shard(cfg: GridFeatureConfig, pack_key: str, shard: int) -> dict[str, Any]:
    """One GPU container's share of the grid extraction (packs shard, shard + n_shards, ...)."""
    import mcgnn

    pack_record = runs.read_record(modal_app._result_dir(pack_key))
    if pack_record is None:
        raise FileNotFoundError(f"no completed pack record for {pack_key}")
    out = modal_app._result_dir(grid_key(cfg, pack_key))
    marker_dir = out / "shards" / f"attempts-{shard:03d}"
    marker_dir.mkdir(parents=True, exist_ok=True)
    started, attempts = modal_app._begin_attempt(marker_dir)
    args_path, summary_path = marker_dir / "args.json", marker_dir / "summary.json"
    args_path.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "pack_dir": str(modal_app._result_dir(pack_key)),
                "n_packs": int(pack_record["config"]["n_packs"]),
                "result_dir": str(out),
                "shard": shard,
                "device": "cuda",
                "decode_workers": int(SHARD_RES.cpu) - 2,
                "summary_path": str(summary_path),
            }
        )
    )
    env = {**os.environ, "PYTHONPATH": str(Path(mcgnn.__file__).resolve().parent.parent)}
    command = [sys.executable, "-u", "-m", "mcgnn.stages.grid_extract", str(args_path)]
    returncode = subprocess.run(command, check=False, env=env).returncode
    volume.commit()
    if returncode != 0:
        raise RuntimeError(f"grid shard {shard} exited with {returncode}; see the logs")
    seconds = time.time() - started
    return {
        **json.loads(summary_path.read_text()),
        "attempts": attempts,
        "seconds_all_attempts": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, SHARD_RES.gpu, SHARD_RES.cpu, SHARD_RES.memory_mb / 1024
        ),
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 60,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def grid_extract(cfg: GridFeatureConfig, pack_key: str) -> dict[str, Any]:
    """The grid extraction on ``cfg.n_shards`` GPU containers at once; cached by key."""
    key = grid_key(cfg, pack_key)
    out = modal_app._result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = modal_app._begin_attempt(out)
    shards = list(grid_extract_shard.starmap([(cfg, pack_key, k) for k in range(cfg.n_shards)]))
    volume.reload()
    summary = {
        "encoder": cfg.encoder,
        "n_clips": sum(s["n_clips"] for s in shards),
        "n_steps": sum(s["n_steps"] for s in shards),
        "skipped_mismatched": [c for s in shards for c in s.get("skipped_mismatched", [])],
        "max_shard_seconds": max(s["seconds_all_attempts"] for s in shards),
        "shards": shards,
    }
    return modal_app._finish(
        key,
        "grid_extract",
        cfg,
        pack_key,
        started,
        summary,
        COORD_RES,
        attempts,
        extra_cost=sum(s["cost_usd_est"] for s in shards),
    )


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,  # windows (expected ~2 h) + pack, extraction and labels (~30 min)
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def data() -> dict[str, Any]:
    """The whole data path (module docstring); stops after cutting if the window gate fails."""
    from mcgnn.gct.data_config import FEATURES, PACK, WINDOWS
    from mcgnn.stages.windows import gate

    cut = modal_app.windows.remote(WINDOWS)
    failures = gate(cut["summary"], WINDOWS)
    if failures:
        return {"windows": cut, "gate_failures": failures, "stopped": "before packing"}
    packed = modal_app.pack.remote(PACK, cut["key"])
    grid = grid_extract.remote(FEATURES, packed["key"])
    labels = modal_app.camera_labels.remote(grid["key"])
    stages = [cut, packed, grid, labels]
    return {
        "keys": {
            "windows": cut["key"],
            "pack": packed["key"],
            "grid": grid["key"],
            "labels": labels["key"],
        },
        "summaries": {s["stage"]: s["summary"] for s in stages if "summary" in s},
        "total_cost_usd_est": round(sum(s["cost_usd_est"] for s in stages), 4),
    }


# --- Stage A: dataset → graph mining → 6 trainings → 6 evaluations -----------------------

GPU_RES = modal_app.Resources(cpu=8.0, memory_mb=49152, gpu="L4")
# Modal had no L4 capacity on 2026-11-05 (functions waited to be scheduled): every GPU
# function here takes the first of these that is free, and is priced at the one it got.
GPU_FALLBACK = ["L4", "A10G", "L40S"]


def _priced(res: modal_app.Resources) -> modal_app.Resources:
    """``res`` with the GPU this container actually got (for the run record's cost)."""
    import dataclasses

    import torch

    name = torch.cuda.get_device_name(0)
    known = {"L40S": "L40S", "A100": "A100-80GB", "A10": "A10", "L4": "L4"}
    gpu = next((v for k, v in known.items() if k in name), res.gpu)
    return dataclasses.replace(res, gpu=gpu)


# Training holds the 145 × 256 int8 tokens of every step in memory (about 17 GB). Stage A'
# trains 12 whole episodes per update: out of memory on a 22 GB L4/A10 (2026-11-06), so
# 48 GB or more.
TRAIN_RES = modal_app.Resources(cpu=4.0, memory_mb=32768, gpu="L40S")
TRAIN_GPUS = ["L40S", "A100-80GB"]
# HDBSCAN for the graph stage only; the training image stays the base image, so the
# evaluation's library check against the training record passes.
mining_image = modal_app.base_image.pip_install("hdbscan==0.8.44").add_local_python_source(
    "mcgnn", ignore=modal_app.package_ignore
)
SEEDS = (0, 1, 2)


def _keyed(stage: str, config: Any, module: str, upstream: str) -> tuple[str, Path]:
    key = runs.cache_key(stage, config, runs.stage_code_hash(module), upstream)
    return key, modal_app._result_dir(key)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[modal_app.hf_secret],
    timeout=60 * 60,  # expected ~10-20 min: reading ~67 GB of tokens and projecting them
    retries=0,
    gpu=GPU_FALLBACK,
    cpu=GPU_RES.cpu,
    memory=GPU_RES.memory_mb,
)
def gct_dataset(grid: str, labels: str) -> dict[str, Any]:
    """The experiment's dataset (``gct.dataset.prepare``), cached by key."""
    from mcgnn.gct.dataset import prepare

    key, out = _keyed("gct_dataset", {"labels": labels}, "mcgnn.gct.dataset", grid)
    if (existing := runs.read_record(out)) is not None:
        return existing
    started, attempts = modal_app._begin_attempt(out)
    summary = prepare(modal_app._result_dir(grid), modal_app._result_dir(labels), out, "cuda")
    return modal_app._finish(
        key, "gct_dataset", {"labels": labels}, grid, started, summary, _priced(GPU_RES), attempts
    )


@app.function(
    image=mining_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=2 * 3600,  # expected ~40-60 min (trajectory encoder ~20, HDBSCAN ~15, embedding ~10)
    retries=0,
    gpu=GPU_FALLBACK,
    cpu=GPU_RES.cpu,
    memory=GPU_RES.memory_mb,
)
def gct_mine(dataset_key: str) -> dict[str, Any]:
    """Trajectory embeddings, the graph, the node embedding and the mined pairs (``gct.mining``)."""
    from mcgnn.gct import mining
    from mcgnn.gct.dataset import Dataset

    key, out = _keyed("gct_mine", {}, "mcgnn.gct.mining", dataset_key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    started, attempts = modal_app._begin_attempt(out)
    data = Dataset(modal_app._result_dir(dataset_key), tokens="none")
    summary = mining.run(data, out, "cuda", log=lambda m: print(m, flush=True))
    return modal_app._finish(
        key, "gct_mine", {}, dataset_key, started, summary, _priced(GPU_RES), attempts
    )


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=3 * 3600,  # stage A': set from the timing run
    retries=0,
    gpu=TRAIN_GPUS,
    cpu=TRAIN_RES.cpu,
    memory=TRAIN_RES.memory_mb,
)
def gct_train(
    dataset_key: str, mine_key: str, arm: str, seed: int, steps: int = 0
) -> dict[str, Any]:
    """One arm, one seed (``gct.train``); writes ``policy.pt`` for the evaluation.

    ``steps``: 0 for ``gct.train.STEPS``; fewer only for the evaluation's smoke test.
    """
    import numpy as np
    import torch

    from mcgnn.gct import train as stage
    from mcgnn.gct.dataset import Dataset

    steps = steps or stage.STEPS
    # The uniform arm reads no pairs, so its key leaves the mining out: a re-mine never retrains it.
    config = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "mine": mine_key if arm == "graph" else None,
    }
    key, out = _keyed("gct_train", config, "mcgnn.gct.train", dataset_key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    started, attempts = modal_app._begin_attempt(out)
    root = modal_app._result_dir(dataset_key)
    data = Dataset(root, tokens="memory")
    pairs = np.load(modal_app._result_dir(mine_key) / "pairs.npy") if arm == "graph" else None
    policy, summary = stage.run(
        data, arm, pairs, seed, "cuda", steps=steps, log=lambda m: print(m, flush=True)
    )
    pca = np.load(root / "pca.npz")
    torch.save(
        {
            "kind": "gct_memory",
            "config": asdict(policy.cfg),
            "policy": policy.state_dict(),
            "pca": {"mean": pca["mean"], "basis": pca["basis"]},
            "goals": {"events": [str(e) for e in data.goal_events], "vectors": data.goal_vectors},
        },
        out / "policy.pt",
    )
    summary |= {"encoder": "dinov3_vitl", "ticks_per_step": 4}
    return modal_app._finish(
        key, "gct_train", config, dataset_key, started, summary, _priced(TRAIN_RES), attempts
    )


def _evaluate() -> Any:
    """The base app's evaluation (on its L4; ``with_options`` takes one GPU type, not a list)."""
    return modal_app.evaluate


def eval_config() -> Any:
    """The evaluation of every stage-A policy: the three tasks (U46), 30 trials each, own worlds."""
    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.gct.evaluate_main import TASKS_EVALUATED

    return EvalConfig(tasks=TASKS_EVALUATED, trials=30, vary_worlds=True, videos_per_task=6)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=12 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_stage_a(grid: str, labels: str, evaluate: bool = True) -> dict[str, Any]:
    """Dataset → mining → both arms × ``SEEDS`` (in parallel) → their evaluations (in parallel).

    Every step is cached, so a rerun after a failure redoes only what failed.
    """
    data = gct_dataset.remote(grid, labels)
    mined = gct_mine.remote(data["key"])
    jobs = [
        (data["key"], mined["key"], arm, seed) for arm in ("uniform", "graph") for seed in SEEDS
    ]
    trained = list(gct_train.starmap(jobs))
    out: dict[str, Any] = {
        "dataset": data["key"],
        "mine": mined["key"],
        "mine_summary": mined["summary"],
        "trained": {f"{j[2]}-{j[3]}": t["key"] for j, t in zip(jobs, trained, strict=False)},
        "cost_usd_est": round(
            data["cost_usd_est"] + mined["cost_usd_est"] + sum(t["cost_usd_est"] for t in trained),
            4,
        ),
    }
    if evaluate:
        cfg = eval_config()
        evals = list(
            _evaluate().starmap(
                [(cfg, t["key"]) for t in trained],
                kwargs={"script": "mcgnn.gct.evaluate_main"},
            )
        )
        out["evaluated"] = {name: e["key"] for name, e in zip(out["trained"], evals, strict=False)}
        out["cost_usd_est"] = round(out["cost_usd_est"] + sum(e["cost_usd_est"] for e in evals), 4)
    return out


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_graph_arm(dataset_key: str) -> dict[str, Any]:
    """Mine (cached), check the pairs (``gct.pairs.gate``), then the graph arm (``gct_arm``)."""
    mined = gct_mine.remote(dataset_key)
    return {
        "mine": mined["key"],
        "pairs": mined["summary"]["pairs"],
        "graph": mined["summary"]["graph"],
        "walk_reach": mined["summary"]["walk_reach"],
        **gct_arm.local(dataset_key, "graph", mined["key"]),
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_arm(
    dataset_key: str, arm: str, mine_key: str = "", eval_gpu: str = "A10G"
) -> dict[str, Any]:
    """One arm: its ``SEEDS`` trainings in parallel, then their evaluations in parallel.

    ``mine_key`` only for the graph arm. ``eval_gpu``: the evaluations' GPU type, the
    same for every policy compared (Modal had no L4s on 2026-11-06). Cached step by step.
    """
    if arm == "graph":
        from mcgnn.gct.pairs import gate

        volume.reload()  # the mining record was written by another container
        mined = runs.read_record(modal_app._result_dir(mine_key))
        failures = gate(mined["summary"]["pairs"]) if mined else ["no completed mining record"]
        if failures:
            return {
                "arm": arm,
                "stopped": "the mined pairs failed their check",
                "failures": failures,
            }
    trained = list(gct_train.starmap([(dataset_key, mine_key, arm, s) for s in SEEDS]))
    cfg = eval_config()
    evals = list(
        modal_app.evaluate.with_options(gpu=eval_gpu).starmap(
            [(cfg, t["key"]) for t in trained], kwargs={"script": "mcgnn.gct.evaluate_main"}
        )
    )
    return {
        "arm": arm,
        "trained": [t["key"] for t in trained],
        "evaluated": [e["key"] for e in evals],
        "success": [e["summary"].get("tasks") for e in evals],
        "cost_usd_est": round(sum(r["cost_usd_est"] for r in trained + evals), 4),
    }


@app.function(
    image=mining_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    gpu=GPU_FALLBACK,
    cpu=GPU_RES.cpu,
    memory=GPU_RES.memory_mb,
)
def gct_shakeout(episodes: int = 200, train_steps: int = 100) -> dict[str, Any]:
    """The GPU path on synthetic data (``gct.synthetic``): mining, then both arms; times each.

    Not cached and writes nothing to the Volume. Expected ~10 min on an L4 (~$0.15).
    """
    import tempfile

    import numpy as np

    from mcgnn.gct import mining
    from mcgnn.gct import train as stage
    from mcgnn.gct.synthetic import make_dataset

    started = time.time()
    root = Path(tempfile.mkdtemp())
    data = make_dataset(root / "data", episodes=episodes, steps=300)
    t0 = time.time()
    summary = mining.run(
        data,
        root / "mine",
        "cuda",
        trajectory_epochs=1,
        embedding_steps=100,
        log=lambda m: print(m, flush=True),
    )
    mining_seconds = time.time() - t0
    pairs = np.load(root / "mine" / "pairs.npy")
    timings = {}
    for arm in stage.ARMS:
        t0 = time.time()
        _, s = stage.run(
            data,
            arm,
            pairs if arm == "graph" else None,
            0,
            "cuda",
            steps=train_steps,
            log=lambda m: print(m, flush=True),
        )
        timings[arm] = {"seconds_per_update": (time.time() - t0) / train_steps, "curve": s["curve"]}
    seconds = time.time() - started
    return {
        "mining_seconds": round(mining_seconds, 1),
        "mining": summary,
        "train": timings,
        "cost_usd_est": costs.estimate_cost(
            seconds, _priced(GPU_RES).gpu, GPU_RES.cpu, GPU_RES.memory_mb / 1024
        ),
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_smoke(grid: str, labels: str) -> dict[str, Any]:
    """The live path in the real simulator, before the 6 full runs.

    Dataset and mining (cached, so ``stage_a`` reuses them), then a 50-update
    policy played for one trial of each task.
    """
    from dataclasses import replace

    data = gct_dataset.remote(grid, labels)
    mined = gct_mine.remote(data["key"])
    trained = gct_train.remote(data["key"], mined["key"], "graph", 0, 50)
    cfg = replace(eval_config(), trials=1, videos_per_task=1)
    evaluated = _evaluate().remote(cfg, trained["key"], script="mcgnn.gct.evaluate_main")
    return {"dataset": data, "mine": mined, "train": trained["summary"], "evaluate": evaluated}


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=30 * 60, retries=0, cpu=4.0, memory=8192)
def gct_frames(items: list[dict[str, Any]], width: int = 320) -> list[bytes]:
    """JPEG bytes of window frames, one per item, for contact sheets of clusters.

    Each item names a ``clip_id`` (e.g. ``7xx-w60-012345``) and a decision
    ``step``; the frame is the one starting that step, as the extraction encoded it.

    Used by ``scripts/gct_look_clusters.py``; about $0.01.
    """
    import io

    import av

    out = []
    for item in items:
        split, _, index = item["clip_id"].rpartition("-")
        episode = int(index)
        path = (
            modal_app.VOLUME_ROOT
            / "gamewam"
            / "vpt_event"
            / split
            / "videos"
            / f"chunk-{episode // 1000:03d}"
            / "observation.images"
            / f"episode_{episode:06d}.mp4"
        )
        target = 4 * int(item["step"])
        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i == target:
                    image = frame.to_image()
                    break
        image = image.resize((width, width * image.height // image.width))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        out.append(buffer.getvalue())
    return out


@app.local_entrypoint()
def look_sheets(exemplars: str, out_dir: str) -> None:
    """Contact sheets (one PNG per setting) of the clusters in ``exemplars`` (a JSON list).

    ``modal run src/mcgnn/modal_gct.py::look_sheets --exemplars <json> --out-dir <dir>``;
    each row of a sheet is one cluster, labelled with its index and its frames' events.
    """
    import io

    from PIL import Image, ImageDraw

    items = json.loads(Path(exemplars).read_text())
    images = [Image.open(io.BytesIO(b)) for b in gct_frames.remote(items)]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for setting in sorted({i["setting"] for i in items}):
        rows: dict[int, list[int]] = {}
        for k, item in enumerate(items):
            if item["setting"] == setting:
                rows.setdefault(item["cluster"], []).append(k)
        w, h = images[0].size
        label = 150
        sheet = Image.new("RGB", (label + 8 * w, len(rows) * (h + 14)), "white")
        draw = ImageDraw.Draw(sheet)
        for r, (cluster, ks) in enumerate(sorted(rows.items())):
            y = r * (h + 14)
            draw.text((4, y + 4), f"cluster {cluster}", fill="black")
            for c, k in enumerate(ks):
                sheet.paste(images[k], (label + c * w, y))
                event = items[k]["event"].split(":")[1][:22]
                draw.text((label + c * w + 2, y + h), event, fill="black")
        sheet.save(out / f"looks-{setting}.png")
        print(out / f"looks-{setting}.png")


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=2 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_smoke_eval(train_key: str) -> dict[str, Any]:
    """One trial of each task for an already trained policy: the live path in the simulator."""
    from dataclasses import replace

    cfg = replace(eval_config(), trials=1, videos_per_task=1)
    return _evaluate().remote(cfg, train_key, script="mcgnn.gct.evaluate_main")


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=4 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gct_evaluate(train_keys: str, gpu: str = "A10G") -> dict[str, Any]:
    """Evaluate trained policies (comma-separated train keys) in parallel on ``gpu``.

    2026-11-06: Modal had no L4s for the evaluations, so both arms are evaluated
    on A10s (the same GPU type for every policy, so the encoder's numerics match).
    The evaluation's own record prices an L4 (``modal_app.EVAL_RES``); the A10's
    true cost is in this function's return value.
    """
    keys = [k.strip() for k in train_keys.split(",") if k.strip()]
    evaluate = modal_app.evaluate.with_options(gpu=gpu)
    cfg = eval_config()
    evals = list(
        evaluate.starmap([(cfg, k) for k in keys], kwargs={"script": "mcgnn.gct.evaluate_main"})
    )
    res = modal_app.EVAL_RES
    gpu_key = "A10" if gpu.upper().startswith("A10") else gpu
    true_cost = [
        costs.estimate_cost(e["seconds"], gpu_key, res.cpu, res.memory_mb / 1024) for e in evals
    ]
    return {
        "gpu": gpu,
        "evaluated": dict(zip(keys, [e["key"] for e in evals], strict=True)),
        "summaries": dict(zip(keys, [e["summary"] for e in evals], strict=True)),
        "cost_usd": round(sum(true_cost), 4),
    }
