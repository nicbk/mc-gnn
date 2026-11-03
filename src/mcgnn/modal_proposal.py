"""Launch the proposal's experiments on Modal: train them, then evaluate each (``mcgnn.proposal``).

Four commands, one per action: extract the CLS token (once), build the graph
tables (once; optional, as training builds any that are missing, but one after
another), train, evaluate.
The workspace a command bills is the one whose
keys are in ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET`` when it is run
(research/compute-infrastructure/modal-from-cloud-session.md); which
workspace runs what is in features/proposal-experiments/index.md, "Budget".

    # Once, before any training: DINOv3's CLS token over the cached training data:
    uv run modal run --detach src/mcgnn/modal_proposal.py::cls

    # Once, alongside it: every experiment's graph table, all at once:
    uv run modal run --detach src/mcgnn/modal_proposal.py::tables

    # Train experiments (comma-separated), each on its own H100, all at once:
    uv run modal run --detach src/mcgnn/modal_proposal.py::train --experiments 1,2,5

    # Evaluate one trained experiment (its key must be in proposal.TRAINED):
    uv run modal run --detach src/mcgnn/modal_proposal.py::evaluate --experiment 5

    # Or, from a machine that may go away (a cloud session), on the deployed app:
    uv run modal deploy src/mcgnn/modal_proposal.py
    uv run python scripts/spawn_evaluations.py 2 5

Both run on the local machine and call E5's Modal functions, which do the
work and are cached by key (``modal_e5.e5_train``, ``modal_e5.e5_evaluate``):
asking again for a finished run returns its stored result. Nothing here
chooses settings: the arms are ``proposal.EXPERIMENTS`` and the evaluation
is ``proposal.EVALUATION``.
"""

from __future__ import annotations

import json
from typing import Any

import modal

from mcgnn import modal_app, modal_e5, proposal

app = modal.App("mcgnn-proposal")
app.include(modal_e5.app)


@app.local_entrypoint()
def train(experiments: str) -> None:
    """Train the named experiments (``"1,2,5"``); prints each run's key when it finishes."""
    chosen = proposal.names(experiments)
    specs = [proposal.experiment(n).spec for n in chosen]
    for name, spec in zip(chosen, specs, strict=True):
        print("TRAINING", name, spec, flush=True)
    result = modal_e5.e5_train.remote(",".join(specs), seed=proposal.SEED, parallel=True)
    for name, spec in zip(chosen, specs, strict=True):
        print("TRAINED", name, json.dumps(result[spec]), flush=True)


@app.function(
    image=modal_app.image,
    volumes={modal_app.VOLUME_MOUNT: modal_app.volume},
    timeout=2 * 3600,  # each table's own stop is 90 min (modal_e5.e5_graphs); they run at once
    retries=0,
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
)
def build_tables(needed: list[tuple[str, bool]]) -> dict[str, str]:
    """Each ``(view, structure)`` table (``modal_e5._view_graphs``), all at once; their keys.

    ``_view_graphs`` builds a missing table and returns a listed or built one
    as it is, so ``e5_train`` later finds every table here already built.
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(needed)) as pool:
        keys = list(pool.map(lambda pair: modal_e5._view_graphs(*pair), needed))
    return {f"{view}{'+structure' if structure else ''}": key
            for (view, structure), key in zip(needed, keys, strict=True)}  # fmt: skip


@app.local_entrypoint()
def tables(experiments: str = ",".join(proposal.EXPERIMENTS)) -> None:
    """Build the graph tables the named experiments read (default: all), all at once."""
    chosen = [proposal.experiment(n) for n in proposal.names(experiments)]
    needed = sorted({(e.view, modal_e5.reads_structure(e.arm)) for e in chosen})
    for name, key in build_tables.remote(needed).items():
        print("TABLE", name, key, flush=True)


@app.local_entrypoint()
def evaluate(experiment: str) -> None:
    """Evaluate one trained experiment with ``proposal.EVALUATION``; prints its successes."""
    if experiment not in proposal.TRAINED:
        raise KeyError(f"experiment {experiment!r} has no training key in proposal.TRAINED yet")
    chosen = proposal.experiment(experiment)
    layers = modal_e5.E5_GRAPH_LAYERS[chosen.arm]
    result = modal_e5.e5_evaluate.remote(
        arm=f"{chosen.spec}@{layers}", train_key=proposal.TRAINED[experiment],
        **proposal.EVALUATION,
    )  # fmt: skip
    summary = result.get("summary", result)
    print("EVALUATED", experiment, json.dumps({
        "key": result.get("key"), "cost_usd_est": result.get("cost_usd_est"),
        "per_task": summary.get("per_task"),
    }), flush=True)  # fmt: skip


# ---- DINOv3's CLS token over the cached training data (stages.cls_extract) ----------------
# The CLS of every cached decision step, one GPU container per extraction shard, on the GPU
# the extraction itself used (EXTRACTION_GPUS: the same numerics; its re-encoded patches are
# checked against the cache). Cached by key; a finished shard is skipped on a rerun.
CLS_SHARD_TIMEOUT_S = 30 * 60  # the extraction's shards took about 5-10 min each
# The GPU type each extraction ran on. bfloat16 numerics differ between GPU types: on
# 2026-11-03 the A100 re-encoded the A100 extractions' patches exactly (share 1.0, largest
# difference 0) and the gate clips' patches on 76% of values only, because those were
# encoded on an L4 (their shards' recorded costs match the L4's rate, not the A100's; the
# L4 was SHARD_RES's GPU until 2026-10-12). The records do not name the GPU.
EXTRACTION_GPUS = {
    "b9ddf4c6d365d39bfbd39852c1702ccd946817b5ab9785dd828a3916ddbcb51a": "L4",  # gate clips
    "812311e6c4655f610ab0ba761cf4d381d79033cdc546763ba69392ae27e37f48": "A100-80GB",  # kills
    "5f1cae0fb75f1c017ed71d7aef21de556565d2a0a718f988d9cbbf330511e1ac": "A100-80GB",  # windows
}


def cls_sources() -> list[tuple[Any, str, str]]:
    """``(FeatureConfig, pack key, extract key)`` of every extraction the proposal trains on.

    In ``modal_e5._e5_extracts`` order: the gate's clips, the kill supplement,
    the 30 s windows.
    """
    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.modal_s2 import data_keys, window_data_keys

    base, windows = data_keys(), window_data_keys()
    configs = [
        FeatureConfig(encoder="dinov3_vitl"),
        FeatureConfig(encoder="dinov3_vitl", n_shards=4),
    ]
    out = list(zip(configs, base["packs"], base["extracts"], strict=True))
    out.append((modal_app.WINDOW_FEATURES, windows["packs"][0], windows["extracts"][0]))
    return out


@app.function(
    image=modal_app.image,
    volumes={modal_app.VOLUME_MOUNT: modal_app.volume},
    secrets=[modal_app.hf_secret],
    timeout=CLS_SHARD_TIMEOUT_S,
    retries=0,
    scaledown_window=2,
    gpu=modal_app.SHARD_RES.gpu,
    cpu=modal_app.SHARD_RES.cpu,
    memory=modal_app.SHARD_RES.memory_mb,
)
def cls_shard(cfg: Any, pack_key: str, extract_key: str, shard: int) -> dict[str, Any]:
    """One extraction shard's CLS tokens (``stages.cls_extract.run_shard``), run as a script."""
    import os
    import subprocess
    import sys
    import time
    from dataclasses import asdict
    from pathlib import Path

    import mcgnn
    from mcgnn import costs, runs

    started = time.time()
    pack_record = runs.read_record(modal_app._result_dir(pack_key))
    if pack_record is None:
        raise FileNotFoundError(f"no completed pack record for {pack_key}")
    out = modal_app._result_dir(modal_app.cls_key(extract_key))
    work = out / "shards" / f"attempts-{shard:03d}"
    work.mkdir(parents=True, exist_ok=True)
    args_path, summary_path = work / "args.json", work / "summary.json"
    args_path.write_text(json.dumps({
        "config": asdict(cfg), "pack_dir": str(modal_app._result_dir(pack_key)),
        "n_packs": int(pack_record["config"]["n_packs"]),
        "extract_dir": str(modal_app._result_dir(extract_key)), "result_dir": str(out),
        "shard": shard, "device": "cuda", "decode_workers": int(modal_app.SHARD_RES.cpu) - 2,
        "summary_path": str(summary_path),
    }))  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(Path(mcgnn.__file__).resolve().parent.parent)}
    command = [sys.executable, "-u", "-m", "mcgnn.stages.cls_extract", str(args_path)]
    returncode = subprocess.run(command, check=False, env=env).returncode
    modal_app.volume.commit()
    if returncode != 0:
        raise RuntimeError(f"CLS shard {shard} exited with {returncode}; see the logs")
    res = modal_app.SHARD_RES
    seconds = time.time() - started
    return {
        **json.loads(summary_path.read_text()),
        "cost_usd_est": costs.estimate_cost(seconds, res.gpu, res.cpu, res.memory_mb / 1024),
    }


@app.function(
    image=modal_app.image,
    volumes={modal_app.VOLUME_MOUNT: modal_app.volume},
    timeout=2 * 3600,
    retries=0,
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
)
def extract_cls(cfg: Any, pack_key: str, extract_key: str) -> dict[str, Any]:
    """The CLS result of one extraction: its shards in parallel, then the record (last)."""
    from mcgnn import runs

    key = modal_app.cls_key(extract_key)
    out = modal_app._result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = modal_app._begin_attempt(out)
    on_its_gpu = cls_shard.with_options(gpu=EXTRACTION_GPUS[extract_key])  # the same numerics
    shards = list(
        on_its_gpu.starmap([(cfg, pack_key, extract_key, k) for k in range(cfg.n_shards)])
    )
    modal_app.volume.reload()
    summary = {
        "n_steps": sum(s["n_steps"] for s in shards),
        "n_clips": sum(s["n_clips"] for s in shards),
        "patch_values_equal_share_min": min(s["patch_values_equal_share"] for s in shards),
        "shards": shards,
    }
    return modal_app._finish(
        key, "cls", {"extract": extract_key, "encoder": cfg.encoder}, extract_key, started,
        summary, modal_app.COORD_RES, attempts, sum(s["cost_usd_est"] for s in shards),
    )  # fmt: skip


@app.local_entrypoint()
def cls() -> None:
    """The CLS results of every extraction the proposal trains on (each cached by key).

    uv run modal run --detach src/mcgnn/modal_proposal.py::cls
    """
    calls = [
        (extract, extract_cls.spawn(cfg, pack, extract)) for cfg, pack, extract in cls_sources()
    ]
    for extract, call in calls:
        result = call.get()
        summary = result.get("summary", {})
        print("CLS", extract[:16], json.dumps({
            "key": result.get("key"), "n_steps": summary.get("n_steps"),
            "patch_values_equal_share_min": summary.get("patch_values_equal_share_min"),
            "cost_usd_est": result.get("cost_usd_est"),
        }), flush=True)  # fmt: skip
