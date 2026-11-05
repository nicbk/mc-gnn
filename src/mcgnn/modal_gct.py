"""Modal entry points of the graph-contrastive experiment (features/graph-contrastive-training/).

A separate app file that includes the base app (``mcgnn.modal_app``) and reuses
its window, pack and camera-label stages unchanged; every result is cached on
the Volume by key, so a rerun returns the stored record.

    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... modal run --detach src/mcgnn/modal_gct.py::data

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
from mcgnn.configs.grid_extract import GridFeatureConfig  # noqa: TC001 (Modal pickles it)
from mcgnn.modal_app import COORD_RES, SHARD_RES, VOLUME_MOUNT

app = modal.App("mcgnn-gct", image=modal_app.image)
app.include(modal_app.app)
volume = modal_app.volume


def grid_key(cfg: GridFeatureConfig, pack_key: str) -> str:
    """The grid extraction's cache key: its config, its code and the grid code, and its pack."""
    code = "+".join(runs.stage_code_hash(m) for m in ("mcgnn.stages.grid_extract",
                                                       "mcgnn.features.grid"))  # fmt: skip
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
    args_path.write_text(json.dumps({
        "config": asdict(cfg), "pack_dir": str(modal_app._result_dir(pack_key)),
        "n_packs": int(pack_record["config"]["n_packs"]), "result_dir": str(out),
        "shard": shard, "device": "cuda", "decode_workers": int(SHARD_RES.cpu) - 2,
        "summary_path": str(summary_path),
    }))  # fmt: skip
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
        key, "grid_extract", cfg, pack_key, started, summary, COORD_RES, attempts,
        extra_cost=sum(s["cost_usd_est"] for s in shards),
    )  # fmt: skip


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
        "keys": {"windows": cut["key"], "pack": packed["key"], "grid": grid["key"],
                 "labels": labels["key"]},
        "summaries": {s["stage"]: s["summary"] for s in stages if "summary" in s},
        "total_cost_usd_est": round(sum(s["cost_usd_est"] for s in stages), 4),
    }  # fmt: skip
