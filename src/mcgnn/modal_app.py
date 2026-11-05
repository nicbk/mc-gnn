"""Modal functions for the pipeline, launched detached so the laptop can sleep.

Usage, from the repository root:

    uv run modal run --detach src/mcgnn/modal_app.py::gate_offline

``--detach`` keeps the app running after the local client exits, disconnects
or sleeps (Modal's documented guarantee for ephemeral apps), and the result is
written to the Volume, so nothing depends on the laptop staying awake.
Every stage writes ``results/<key>/record.json`` last on the ``mcgnn-data``
Volume; a stage whose record already exists is skipped, so re-running a
launch never pays twice (research/experiment-tracking/run-records-and-caching.md).
Each function has a timeout as its hard stop and ``retries=0``, because each
retry would get a fresh timeout and multiply the cost.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import modal

from mcgnn import costs, run_environment, runs
from mcgnn.configs.evaluate import EvalConfig
from mcgnn.configs.extract import FeatureConfig
from mcgnn.configs.pack import PackConfig
from mcgnn.configs.prepare import PrepareConfig
from mcgnn.configs.supplement import SupplementConfig
from mcgnn.configs.train import TrainConfig
from mcgnn.configs.windows import WindowConfig

APP_NAME = "mcgnn"
VOLUME_MOUNT = "/vol"
VOLUME_ROOT = Path(VOLUME_MOUNT)
volume = modal.Volume.from_name("mcgnn-data", create_if_missing=True)
# HF_TOKEN, for gated models (DINOv3) and higher Hub rate limits. Created with
# `modal secret create huggingface HF_TOKEN=...` from the token in .env.
hf_secret = modal.Secret.from_name("huggingface")

# Installed with pip, outside the uv lock: MineStudio pins a yanked opencv release
# that uv will not lock. psutil is imported by MineStudio 1.1.6 but undeclared.
SIM_PACKAGES = ("minestudio==1.1.6", "psutil")


def package_ignore(path: Path) -> bool:
    """Which files of the ``mcgnn`` package Modal leaves out of a container (True: left out).

    ``Image.add_local_python_source`` ships only ``.py`` files by default:
    its ``ignore`` defaults to ``NON_PYTHON_FILES``, i.e. everything but
    ``**/*.py`` (modal 1.6.1, ``modal/_image.py`` and
    ``modal/file_pattern_matcher.py``). Package data files then exist
    locally and in tests but not in the container. This also ships every
    file under an ``assets/`` directory (e.g. ``mcgnn/data/vpt_windows/assets``).

    Args:
        path: a file's path relative to the package directory, as Modal passes it.
    """
    if "__pycache__" in path.parts or path.suffix == ".pyc":
        return True
    return not (path.suffix == ".py" or "assets" in path.parts[:-1])


base_image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.10")
    .apt_install(
        "openjdk-8-jdk",
        "xvfb",
        "xauth",
        "libgl1",
        "libgl1-mesa-dri",
        "libglu1-mesa",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
        "ffmpeg",
        "git",
        "ca-certificates",
    )
    .pip_install("torch")
    .pip_install_from_pyproject("pyproject.toml", optional_dependencies=["train"])
    # MineStudio's dependencies then move torch to 2.8.0 and numpy to 1.26.4
    # (seen in the 2026-10-11 build); every run record lists the versions used.
    .pip_install(*SIM_PACKAGES)
    # Last: every package at the version the user's workspace built in October 2026
    # (locks/image.txt). A no-op there; a workspace building afresh gets the same versions,
    # which an evaluation checks against its training run (run_environment.MATCHED_PACKAGES).
    .pip_install_from_requirements("locks/image.txt")
)
image = base_image.add_local_python_source("mcgnn", ignore=package_ignore)
# Evaluation also needs MineStudio's game engine. Downloading it at build time
# puts it in the image once, instead of in every evaluation container.
MINESTUDIO_DIR = "/opt/minestudio"
sim_image = (
    base_image.env({"MINESTUDIO_DIR": MINESTUDIO_DIR})
    .run_commands(
        "python -c 'from minestudio.simulator.entry import check_engine; "
        "check_engine(skip_confirmation=True)'"
    )
    .add_local_python_source("mcgnn", ignore=package_ignore)
)

app = modal.App(APP_NAME, image=image)


@dataclass(frozen=True)
class Resources:
    """What a function requests from Modal; also the basis of its cost estimate."""

    cpu: float
    memory_mb: int
    gpu: str | None = None
    nonpreemptible: bool = False


CPU_RES = Resources(cpu=4.0, memory_mb=8192)
# Evaluation: up to eight Minecraft JVMs (~1.5-2 cores and ~4 GB each while
# running) plus the encoder and policy. Scaled from the 2026-10-11 check of
# four instances on 8 cores (107 steps/s combined). Doubling the simulators
# halves the time the GPU is billed for, so a run costs less overall.
EVAL_RES = Resources(cpu=16.0, memory_mb=49152, gpu="L4")
# Explicit, so a container without a working GPU fails loudly instead of
# training on the CPU. Tests set it to "cpu" to run the wrapper locally.
TRAIN_DEVICE = "cuda"
# One extract shard: decoding on a process pool, the encoder on the GPU. On an
# L4 (2026-10-12 run), 8 decode workers kept the GPU at a 93-100% median; the
# A100 (chosen 2026-10-12, without a benchmark) is assumed about 3x faster, so
# it gets 14 decode workers (cpu - 2). Memory holds the shard's packs, labels
# and decode workers (12.5 GiB peak on the L4 run).
SHARD_RES = Resources(cpu=16.0, memory_mb=32768, gpu="A100-80GB")
# One pack: reading small files is I/O-bound (16 threads waiting on the Volume).
PACK_RES = Resources(cpu=1.0, memory_mb=2048)
# Training holds every int8 token in host memory (576 tokens x 1024 x 1 byte
# per step): about 80 GB for the gate's 5,683 clips and 83 GB for the 5,851
# supplement kill clips, plus headroom.
TRAIN_RES = Resources(cpu=8.0, memory_mb=200 * 1024, gpu="A100-80GB")
# Coordinators only wait for the functions they call. They are non-preemptible
# (3x CPU and memory price, about $0.06 per hour here): on 2026-10-12 a
# preempted coordinator was restarted on the same input, and the restart
# cancelled the two training runs it had started.
COORD_RES = Resources(cpu=0.25, memory_mb=1024, nonpreemptible=True)
# Shared with the Colab runner (mcgnn.colab), so both write the same environment fields.
RECORDED_PACKAGES = run_environment.RECORDED_PACKAGES
_package_version = run_environment.package_version
_environment = run_environment.environment


def _result_dir(key: str) -> Path:
    return VOLUME_ROOT / "results" / key


def _begin_attempt(out: Path) -> tuple[float, int]:
    """Start (or resume) a stage: return its first start time and attempt number.

    Modal restarts a container that is killed (for example out of memory) and
    reruns the stage, even with ``retries=0``. Every attempt is billed, so the
    first start time is kept on the Volume and the record's duration and cost
    cover all attempts, not only the last one. Committed at once, because a
    killed container's uncommitted writes are lost.
    """
    import json

    path = out / "work" / "attempts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    state = json.loads(path.read_text()) if path.exists() else {"first_started": now, "starts": []}
    state["starts"].append(now)
    path.write_text(json.dumps(state))
    volume.commit()
    return float(state["first_started"]), len(state["starts"])


def _finish(
    key: str,
    stage: str,
    config: Any,
    upstream: str | None,
    started: float,
    summary: dict[str, Any],
    res: Resources,
    attempts: int = 1,
    extra_cost: float = 0.0,
) -> dict[str, Any]:
    """Write the run record last (the completion marker) and commit the Volume.

    ``extra_cost`` adds work billed elsewhere (e.g. extract's shard containers).
    """
    seconds = time.time() - started
    record = {
        "status": "complete",
        "stage": stage,
        "key": key,
        "upstream": upstream,
        "config": config if isinstance(config, dict) else asdict(config),
        "code_tree": runs.code_tree_hash(),
        "git_commit": runs.git_commit(),
        "environment": _environment(),
        "seconds": round(seconds, 1),  # from the first attempt's start
        "attempts": attempts,
        "cost_usd_est": round(
            costs.estimate_cost(seconds, res.gpu, res.cpu, res.memory_mb / 1024, res.nonpreemptible)
            + extra_cost,
            4,
        ),
        "resources": asdict(res),
        "summary": summary,
    }
    stored = runs.write_record(_result_dir(key), record)
    volume.commit()
    return stored


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=3600,
    retries=0,
    cpu=CPU_RES.cpu,
    memory=CPU_RES.memory_mb,
)
def prepare(cfg: PrepareConfig) -> dict[str, Any]:
    """Stage 1 (CPU): select, split and download clips."""
    from mcgnn.stages import prepare as stage

    key = runs.cache_key("prepare", cfg, runs.stage_code_hash("mcgnn.stages.prepare"))
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    summary = stage.run(cfg, VOLUME_ROOT, out)
    return _finish(key, "prepare", cfg, None, started, summary, CPU_RES, attempts)


def _prepare_key() -> str:
    """The key of the gate's prepared split (``PrepareConfig()``), from the current code."""
    return runs.cache_key("prepare", PrepareConfig(), runs.stage_code_hash("mcgnn.stages.prepare"))


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=3600,
    retries=0,
    cpu=CPU_RES.cpu,
    memory=CPU_RES.memory_mb,
)
def supplement(cfg: SupplementConfig) -> dict[str, Any]:
    """Stage 1b (CPU): add more clips to the gate's selection (``mcgnn.stages.supplement``).

    Its result has the prepare stage's ``clips.json``, so ``pack`` takes its
    key in place of a prepare key.
    """
    from mcgnn.stages import supplement as stage

    key = runs.cache_key("supplement", cfg, runs.stage_code_hash("mcgnn.stages.supplement"))
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    summary = stage.run(cfg, VOLUME_ROOT, out, commit=volume.commit)
    return _finish(key, "supplement", cfg, None, started, summary, CPU_RES, attempts)


def windows_key(cfg: WindowConfig) -> str:
    """The window stage's cache key: its config, its code, and the cutter's data files."""
    from mcgnn.data.vpt_windows import assets_digest

    code = f"{runs.stage_code_hash('mcgnn.stages.windows')}+assets:{assets_digest()}"
    return runs.cache_key("windows", cfg, code)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=3 * 3600,  # expected 0.4-2.2 h (mcgnn.stages.windows); resumable after a stop
    retries=0,
    cpu=CPU_RES.cpu,
    memory=CPU_RES.memory_mb,
)
def windows(cfg: WindowConfig) -> dict[str, Any]:
    """Stage 1c (CPU): cut 30 s windows from the raw VPT segments (``mcgnn.stages.windows``).

    Its result has the prepare stage's ``clips.json``, so ``pack`` takes its
    key in place of a prepare key. Cost: about $0.15-0.55, at most about
    $0.76 (the timeout).
    """
    from mcgnn.stages import windows as stage

    key = windows_key(cfg)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    summary = stage.run(cfg, VOLUME_ROOT, out, commit=volume.commit)
    return _finish(key, "windows", cfg, None, started, summary, CPU_RES, attempts)


def _labels_key(extract_key: str) -> str:
    return runs.cache_key("labels", {}, runs.stage_code_hash("mcgnn.stages.labels"), extract_key)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    cpu=CPU_RES.cpu,
    memory=CPU_RES.memory_mb,
)
def camera_labels(extract_key: str) -> dict[str, Any]:
    """Stage 2b (CPU): continuous camera labels for an extract result (``mcgnn.stages.labels``)."""
    from mcgnn.stages import labels as stage

    key = _labels_key(extract_key)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    extract_record = runs.read_record(_result_dir(extract_key))
    if extract_record is None:
        raise FileNotFoundError(f"no completed extract record for {extract_key}")
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    pack_dir = _result_dir(str(extract_record["upstream"]))
    summary = stage.run(_result_dir(extract_key), pack_dir, out)
    return _finish(key, "labels", {}, extract_key, started, summary, CPU_RES, attempts)


def _pack_key(cfg: PackConfig, prepare_key: str) -> str:
    return runs.cache_key("pack", cfg, runs.stage_code_hash("mcgnn.stages.pack"), prepare_key)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=20 * 60,
    retries=0,
    scaledown_window=2,
    cpu=PACK_RES.cpu,
    memory=PACK_RES.memory_mb,
)
def pack_part(cfg: PackConfig, prepare_key: str, part: int) -> dict[str, Any]:
    """One CPU container's share of stage 2a: pack ``part`` of the prepared clips."""
    from mcgnn.stages import pack as stage

    out = _result_dir(_pack_key(cfg, prepare_key))
    marker_dir = out / "packs" / f"attempts-{part:03d}"
    marker_dir.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(marker_dir)
    summary = stage.run_pack(cfg, VOLUME_ROOT, _result_dir(prepare_key), out, part)
    volume.commit()
    seconds = time.time() - started
    return {
        **summary,
        "attempts": attempts,
        "seconds_all_attempts": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, PACK_RES.gpu, PACK_RES.cpu, PACK_RES.memory_mb / 1024
        ),
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def pack(cfg: PackConfig, prepare_key: str) -> dict[str, Any]:
    """Stage 2a: pack the prepared clips' raw files on ``cfg.n_packs`` CPU containers at once.

    This function only coordinates. The record's cost is the sum of the parts'
    costs plus its own.
    """
    key = _pack_key(cfg, prepare_key)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    if runs.read_record(_result_dir(prepare_key)) is None:
        raise FileNotFoundError(f"no completed prepare record for {prepare_key}")
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    parts = list(pack_part.starmap([(cfg, prepare_key, k) for k in range(cfg.n_packs)]))
    volume.reload()
    summary = {
        "n_clips": sum(p["n_clips"] for p in parts),
        "bytes": sum(p.get("bytes", 0) for p in parts),
        "max_part_seconds": max(p["seconds_all_attempts"] for p in parts),
        "parts": parts,
    }
    part_cost = sum(p["cost_usd_est"] for p in parts)
    return _finish(
        key, "pack", cfg, prepare_key, started, summary, COORD_RES, attempts, extra_cost=part_cost
    )


def _extract_key(cfg: FeatureConfig, pack_key: str) -> str:
    return runs.cache_key("extract", cfg, runs.stage_code_hash("mcgnn.stages.extract"), pack_key)


def cls_key(extract_key: str) -> str:
    """The key of the CLS result aligned to ``extract_key`` (``mcgnn.stages.cls_extract``).

    The extract key already covers its config and inputs; the CLS stage's own
    code is the rest.
    """
    return runs.cache_key(
        "cls", {"extract": extract_key}, runs.stage_code_hash("mcgnn.stages.cls_extract"),
        extract_key,
    )  # fmt: skip


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=20 * 60,  # expected ~5 min per shard (2026-10-12 pilot rates)
    retries=0,
    scaledown_window=2,
    gpu=SHARD_RES.gpu,
    cpu=SHARD_RES.cpu,
    memory=SHARD_RES.memory_mb,
)
def extract_shard(cfg: FeatureConfig, pack_key: str, shard: int) -> dict[str, Any]:
    """One GPU container's share of stage 2: packs ``shard``, ``shard + n_shards``, ….

    A finished shard (its labels file exists) is skipped, so a rerun redoes only
    unfinished shards. Its duration and cost cover every attempt. The summary
    includes per-phase GPU use and memory (``mcgnn.resource_monitor``).
    """
    import json
    import os
    import subprocess
    import sys

    import mcgnn
    from mcgnn.resource_monitor import Monitor

    pack_record = runs.read_record(_result_dir(pack_key))
    if pack_record is None:
        raise FileNotFoundError(f"no completed pack record for {pack_key}")
    out = _result_dir(_extract_key(cfg, pack_key))
    marker_dir = out / "shards" / f"attempts-{shard:03d}"
    marker_dir.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(marker_dir)
    # Run as a script, as the evaluation does: its spawned decode workers then
    # re-import mcgnn.stages.extract as their __main__, not Modal's entrypoint.
    args_path = marker_dir / "args.json"
    summary_path = marker_dir / "summary.json"
    args_path.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "pack_dir": str(_result_dir(pack_key)),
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
    command = [
        sys.executable,
        "-u",
        "-X",
        "faulthandler",
        "-m",
        "mcgnn.stages.extract",
        str(args_path),
    ]
    with Monitor() as monitor:
        monitor.phase = "extract"
        returncode = subprocess.run(command, check=False, env=env).returncode
        monitor.phase = "commit"
        commit_started = time.time()
        volume.commit()
        commit_seconds = time.time() - commit_started
    print(f"extract shard {shard} resources: {json.dumps(monitor.stats())}", flush=True)
    if returncode != 0:
        raise RuntimeError(f"extract shard {shard} exited with {returncode}; see the logs")
    summary = json.loads(summary_path.read_text())
    seconds = time.time() - started
    return {
        **summary,
        "commit_seconds": round(commit_seconds, 1),
        "resources_used": monitor.stats(),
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
def extract(cfg: FeatureConfig, pack_key: str) -> dict[str, Any]:
    """Stage 2: encode the prepared clips on ``cfg.n_shards`` GPU containers at once.

    This CPU function only coordinates. The record's cost is the sum of the
    shards' costs plus its own.
    """
    key = _extract_key(cfg, pack_key)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    shards = list(extract_shard.starmap([(cfg, pack_key, k) for k in range(cfg.n_shards)]))
    volume.reload()
    summary = {
        "encoder": cfg.encoder,
        "n_clips": sum(s["n_clips"] for s in shards),
        "n_steps": sum(s["n_steps"] for s in shards),
        "skipped_mismatched": [c for s in shards for c in s.get("skipped_mismatched", [])],
        "max_shard_seconds": max(s["seconds_all_attempts"] for s in shards),
        "shards": shards,
    }
    shard_cost = sum(s["cost_usd_est"] for s in shards)  # what was actually paid
    return _finish(
        key,
        "extract",
        cfg,
        pack_key,
        started,
        summary,
        COORD_RES,
        attempts,
        extra_cost=shard_cost,
    )


def train_key(
    cfg: TrainConfig,
    extract_keys: tuple[str, ...],
    targets_keys: tuple[str, ...] = (),
    graphs_key: str = "",
    cls_keys: tuple[str, ...] = (),
) -> str:
    """The cache key of ``train(cfg, extract_keys, targets_keys, graphs_key, cls_keys=...)``."""
    upstream = _train_upstream(extract_keys, targets_keys, graphs_key, cls_keys)
    return runs.cache_key("train", cfg, runs.stage_code_hash("mcgnn.stages.train"), upstream)


def _train_upstream(
    extract_keys: tuple[str, ...],
    targets_keys: tuple[str, ...],
    graphs_key: str = "",
    cls_keys: tuple[str, ...] = (),
) -> str:
    """The training run's upstream, as recorded: extract keys, targets, CLS, then graphs.

    The targets keys, the CLS results (the proposal's runs) and the graph table
    (E5) are added only when given, so earlier keys are unchanged. The graph
    table stays last: ``modal_e5.trained_graphs_key`` reads it from there.
    """
    if targets_keys and len(targets_keys) != len(extract_keys):
        raise ValueError("give one targets key per extract key")
    if cls_keys and len(cls_keys) != len(extract_keys):
        raise ValueError("give one CLS key per extract key")
    upstream = "+".join(extract_keys)
    if targets_keys:
        upstream += "|targets:" + "+".join(targets_keys)
    if cls_keys:
        upstream += "|cls:" + "+".join(cls_keys)
    if graphs_key:
        upstream += "|graphs:" + graphs_key
    return upstream


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=3600,
    retries=0,
    scaledown_window=2,
    gpu=TRAIN_RES.gpu,
    cpu=TRAIN_RES.cpu,
    memory=TRAIN_RES.memory_mb,
)
def train(
    cfg: TrainConfig,
    extract_keys: tuple[str, ...],
    targets_keys: tuple[str, ...] = (),
    graphs_key: str = "",
    res: Resources = TRAIN_RES,
    cls_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Stage 3 (GPU): train the behavioural-cloning policy on one or more extract results.

    Each extract result needs its camera labels (``camera_labels``). The
    extract keys chain back to the selected clips, so the key covers every
    input. The summary names the encoder, which every result must share.
    ``targets_keys``, one per extract result in the same order, gives the
    grounded targets the fusion arms read (features/system2-graph); they are
    part of the key only when given, so earlier keys are unchanged.
    ``graphs_key``: E5's arms: the graph table and text vectors Qwen's graphs
    are read from (``modal_e5.e5_graphs``, under ``e5/graphs/<key>``).
    ``res``: the resources the caller requested with ``with_options`` (for
    the cost estimate; the defaults are this function's own).
    ``cls_keys``: with ``cfg.cls_token``, one CLS result per extract result,
    in the same order (``modal_proposal.extract_cls``).
    """
    import torch

    from mcgnn.stages import train as stage

    upstream = _train_upstream(extract_keys, targets_keys, graphs_key, cls_keys)
    key = train_key(cfg, extract_keys, targets_keys, graphs_key, cls_keys)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    records = [runs.read_record(_result_dir(k)) for k in extract_keys]
    if any(r is None for r in records):
        raise FileNotFoundError(f"missing extract records among {extract_keys}")
    if any(runs.read_record(_result_dir(_labels_key(k))) is None for k in extract_keys):
        raise FileNotFoundError(f"missing camera labels among {extract_keys}")
    encoders = {(r["config"]["encoder"], r["config"]["ticks_per_step"]) for r in records if r}
    if len(encoders) != 1:
        raise ValueError(f"extract results disagree on encoder or ticks: {encoders}")
    ((encoder, ticks),) = encoders
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    sources: list[tuple[Path, ...]] = [
        (_result_dir(k), _result_dir(_labels_key(k))) for k in extract_keys
    ]
    for t, k in zip(targets_keys, extract_keys, strict=False):
        targets_record = runs.read_record(_result_dir(t))
        if targets_record is None:
            raise FileNotFoundError(f"missing targets result {t}")
        if targets_record["upstream"] != k:
            raise ValueError(f"targets result {t} is for {targets_record['upstream']}, not {k}")
    if targets_keys:
        sources = [(*src, _result_dir(t)) for src, t in zip(sources, targets_keys, strict=True)]
    # Committed every epoch: a preempted run restarts on the same input and
    # resumes from work/state.pt instead of from scratch.
    graphs = None
    if graphs_key:
        table = VOLUME_ROOT / "e5" / "graphs" / graphs_key
        graphs = (table / "graphs.npz", table / "texts.npy")
    cls_dirs = None
    if cls_keys:
        for k, extract in zip(cls_keys, extract_keys, strict=True):
            cls_record = runs.read_record(_result_dir(k))
            if cls_record is None or cls_record.get("upstream") != extract:
                raise FileNotFoundError(f"no completed CLS result {k} for extract {extract}")
        cls_dirs = [_result_dir(k) for k in cls_keys]
    summary = stage.run(
        cfg, sources, out, torch.device(TRAIN_DEVICE), commit=volume.commit, graphs=graphs,
        cls_dirs=cls_dirs,
    )  # fmt: skip
    summary = {**summary, "encoder": encoder, "ticks_per_step": ticks, "extract_keys": extract_keys}
    return _finish(key, "train", cfg, upstream, started, summary, res, attempts)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gate_offline(encoders: str = "vjepa2_vitl,dinov3_vitl") -> dict[str, Any]:
    """Feasibility gate, offline half: prepare and pack once, then extract and train per encoder.

    ``encoders`` is comma-separated (e.g. ``--encoders vjepa2_vitl``), because
    the Modal CLI only parses scalar parameters. Runs remotely, so it continues
    while the laptop sleeps. Writes a summary of every stage's record to
    ``results/gate_offline_latest.json``.
    """
    import json

    prep = prepare.remote(PrepareConfig())
    packed = pack.remote(PackConfig(), prep["key"])
    feature_cfgs = [FeatureConfig(encoder=e) for e in encoders.split(",")]
    extracts = list(extract.starmap([(c, packed["key"]) for c in feature_cfgs]))
    labels = list(camera_labels.map([x["key"] for x in extracts]))
    trains = list(train.starmap([(TrainConfig(), (x["key"],)) for x in extracts]))
    stages = [prep, packed, *extracts, *labels, *trains]
    summary = {
        "prepare": prep,
        "pack": packed,
        "extract": extracts,
        "train": trains,
        "total_cost_usd_est": round(sum(r["cost_usd_est"] for r in stages), 4),
    }
    volume.reload()
    (VOLUME_ROOT / "results").mkdir(exist_ok=True)
    (VOLUME_ROOT / "results" / "gate_offline_latest.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


EVAL_TIMEOUT_S = 90 * 60  # expected ~32 min; caps the worst case at ~$2.15 per policy
EVAL_COMMIT_EVERY_S = 120


def _simulator_fingerprint() -> dict[str, str | None]:
    """MineStudio's version and a hash of its game-engine jar (in the sim image)."""
    return run_environment.simulator_fingerprint(MINESTUDIO_DIR)


@app.function(
    image=sim_image,
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    timeout=EVAL_TIMEOUT_S,
    retries=0,
    scaledown_window=2,
    gpu=EVAL_RES.gpu,
    cpu=EVAL_RES.cpu,
    memory=EVAL_RES.memory_mb,
)
def evaluate(
    cfg: EvalConfig,
    train_key: str,
    system2_function_id: str = "",
    system2_settings: dict[str, Any] | None = None,
    graphs_key: str = "",
    timeout_s: int = EVAL_TIMEOUT_S,
    script: str = "mcgnn.stages.evaluate",
) -> dict[str, Any]:
    """Stage 4 (GPU + simulators): online success rates of a trained policy.

    The evaluation runs as a separate script under ``xvfb-run`` (a virtual
    display for Minecraft), wrapped in ``timeout`` because ``xvfb-run`` can
    hang when its child crashes. Its output streams to the Modal logs.

    E5 (``cfg.system2_prompt`` "graph", launched by ``modal_e5.e5_evaluate``):
    Qwen answers in its own container, the function ``system2_function_id``
    of the running app; ``system2_settings`` (model, revision, decoding, graph
    code) and ``graphs_key`` (the training text vectors) are part of the key,
    the function's ID is not. ``timeout_s``: the run's limit (the caller sets
    the same on this function), since Qwen's answers lengthen an episode.
    ``script``: the module run as the evaluation script; ``mcgnn.gct.evaluate_main``
    runs this same stage for the graph-contrastive memory policy. Its code hash
    (which covers the stage it imports) is the key's code part.
    """
    import json
    import os
    import subprocess
    import sys

    import mcgnn

    # The simulator is an input too: its version and game engine decide what
    # the policy sees and how actions act, so both are part of the key.
    from mcgnn.stages.evaluate import key_inputs, uses_qwen

    # A policy that reads no Qwen node (stages.evaluate.NO_QWEN, experiment 1) runs without it.
    qwen = uses_qwen(system2_settings)
    if cfg.system2_prompt == "graph" and qwen and not system2_function_id:
        raise ValueError("Qwen's graphs need the System 2 function")
    inputs = key_inputs(cfg, _simulator_fingerprint(), system2_settings, graphs_key)
    key = runs.cache_key("evaluate", inputs, runs.stage_code_hash(script), train_key)
    out = _result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = _begin_attempt(out)
    train_record = runs.read_record(_result_dir(train_key))
    if train_record is None:
        raise FileNotFoundError(f"no completed train record for {train_key}")
    # Before any game or Qwen starts: the policy runs on the libraries it was trained on.
    mismatch = run_environment.mismatched_packages(
        train_record.get("environment", {}).get("packages", {}), _environment()["packages"]
    )
    if mismatch:
        raise RuntimeError(
            f"this image's libraries differ from the training run's {mismatch} "
            "({package: (trained, here)}); pin them in modal_app's image first"
        )
    trained = train_record["summary"]
    if "encoder" not in trained:  # trained before the summary named its encoder
        extract_record = runs.read_record(_result_dir(str(train_record["upstream"])))
        if extract_record is None:
            raise FileNotFoundError(f"no completed extract record for {train_record['upstream']}")
        trained = {**trained, **extract_record["config"]}
    args = {
        "config": asdict(cfg),
        "policy_path": str(_result_dir(train_key) / "policy.pt"),
        "encoder": trained["encoder"],
        "ticks_per_step": trained["ticks_per_step"],
        "result_dir": str(out),
        "device": "cuda",
        "hf_dir": str(VOLUME_ROOT / "hf-cache"),  # System 2 weights cached by the E2 probe
        "system2_function_id": system2_function_id,
        "graphs_dir": str(VOLUME_ROOT / "e5" / "graphs" / graphs_key) if graphs_key else "",
        # Always keep the trials an earlier attempt finished (stages.evaluate, ``resume``): the
        # directory is keyed by every input, so they are this evaluation's, and a finished one
        # returns its record above without running. Restarted attempts once began at trial 0
        # and overwrote them (2026-11-03): first with no resume at all, then with
        # ``attempts > 1``, when an attempt's start had not reached the Volume.
        "resume": True,
    }
    args_path = out / "args.json"
    args_path.write_text(json.dumps(args, indent=2))
    command = [
        "timeout", str(timeout_s - 600),
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24",
        sys.executable, "-u", "-X", "faulthandler", "-m", script, str(args_path),
    ]  # fmt: skip
    # The package is importable here because Modal put its source on sys.path;
    # pass that location on explicitly instead of relying on the working dir.
    package_parent = str(Path(mcgnn.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": package_parent}
    # Commit while it runs: a killed container loses uncommitted writes, and
    # results.jsonl and the videos are only useful if they survive one
    # (Volume I/O rules, research/experiment-tracking/run-records-and-caching.md).
    proc = subprocess.Popen(command, env=env)
    while True:
        try:
            returncode = proc.wait(timeout=EVAL_COMMIT_EVERY_S)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()  # keep the videos and partial output even if the script failed
    if returncode != 0:
        raise RuntimeError(f"evaluation script exited with {returncode}; see the logs")
    summary = json.loads((out / "summary.json").read_text())
    summary["encoder"] = args["encoder"]
    extra_cost = 0.0
    if system2_settings is not None:
        summary |= {"system2": system2_settings, "graphs": graphs_key}
    if qwen:  # Qwen's container is billed beside this one
        busy = float(summary.get("system2_container_seconds") or 0.0)
        res = system2_settings["resources"]
        extra_cost = costs.estimate_cost(
            busy + res["idle_seconds"], res["gpu"], res["cpu"], res["memory_mb"] / 1024
        )
        summary["system2_cost_usd_est"] = round(extra_cost, 4)
    return _finish(
        key, "evaluate", cfg, train_key, started, summary, EVAL_RES, attempts, extra_cost
    )


def _gate_train_key(encoder: str) -> str:
    """The train-stage key ``gate_offline`` produces for ``encoder``, from the current code.

    Recomputed exactly as the stages compute their keys, so nothing depends on
    which summary file was written last. If stage code has changed since the
    policy was trained, the key differs and the record is not found.
    """
    pack_key = _pack_key(PackConfig(), _prepare_key())
    extract_key = _extract_key(FeatureConfig(encoder=encoder), pack_key)
    return runs.cache_key(
        "train", TrainConfig(), runs.stage_code_hash("mcgnn.stages.train"), extract_key
    )


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def gate_online(
    encoders: str = "vjepa2_vitl,dinov3_vitl", trials: int = 30, workers: int = 8
) -> dict[str, Any]:
    """Feasibility gate, online half: evaluate the policies ``gate_offline`` trained.

    ``encoders`` is comma-separated. The default is the full protocol (30 trials
    per task). A quick sanity check, with every trial running at once and on
    video, is ``--trials 3 --workers 6``. Writes
    ``results/gate_online_latest.json``.
    """
    import json

    train_keys = [_gate_train_key(e) for e in encoders.split(",")]
    missing = [
        e for e, k in zip(encoders.split(","), train_keys, strict=True)
        if runs.read_record(_result_dir(k)) is None
    ]  # fmt: skip
    if missing:
        raise FileNotFoundError(f"no trained gate policy for {missing}; run gate_offline first")
    cfg = EvalConfig(trials=trials, workers=workers, videos_per_task=min(trials, 6))
    evals = list(evaluate.starmap([(cfg, k) for k in train_keys]))
    summary = {
        "evaluate": evals,
        "total_cost_usd_est": round(sum(r["cost_usd_est"] for r in evals), 4),
    }
    volume.reload()
    (VOLUME_ROOT / "results" / "gate_online_latest.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


# The gate's DINOv3 extraction (2026-10-12, L4). The round below reuses it; if
# the extract code (or anything it imports) changes, the recomputed key
# differs and the round stops instead of silently re-extracting.
GATE_DINOV3_EXTRACT_KEY = "b9ddf4c6d365d39bfbd39852c1702ccd946817b5ab9785dd828a3916ddbcb51a"
# Fixed-length training sized for about 10 min on an A100 (assumed about 3x
# an L4): 5 epochs of the combined ~10,300 training clips, about 800 steps,
# against 1,185 in the gate's 15-epoch run whose validation loss bottomed at
# about 800. Warmup shortened to match.
HEADS_TRAIN = {"epochs": 5, "warmup_steps": 100}
HEADS_EVAL = {"trials": 3, "workers": 6, "videos_per_task": 3}


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def camera_heads_round() -> dict[str, Any]:
    """Round 2026-10-12: more kill clips, then factorised and flow camera heads.

    1. Add the remaining GameWAM kill clips (``supplement``), pack and extract
       them with DINOv3; camera labels for them and for the gate's extraction.
    2. Train two policies on both extract results, in parallel: the
       factorised head and the flow head.
    3. Quick online checks, in parallel: factorised at camera temperature
       0.5; flow at 0.5; flow at 1.0. Buttons stay at 1.0.

    Writes ``results/camera_heads_round_latest.json``.
    """
    import json

    base_extract = _extract_key(
        FeatureConfig(encoder="dinov3_vitl"), _pack_key(PackConfig(), _prepare_key())
    )
    if base_extract != GATE_DINOV3_EXTRACT_KEY:
        raise RuntimeError(
            f"the gate's DINOv3 extract key is now {base_extract}: the extract code changed, "
            "so its cached features would not be reused"
        )
    base_labels = camera_labels.spawn(base_extract)
    added = supplement.remote(SupplementConfig())
    added_pack = pack.remote(PackConfig(), added["key"])
    # 4 shards, not 8: each shard pays about 2.5 min of fixed cost (start, model
    # load, a ~100 s Volume commit), and 4 A100s still encode ~35k frames each in
    # a few minutes.
    added_extract = extract.remote(
        FeatureConfig(encoder="dinov3_vitl", n_shards=4), added_pack["key"]
    )
    labels = [base_labels.get(), camera_labels.remote(added_extract["key"])]
    keys = (base_extract, added_extract["key"])
    configs = [TrainConfig(camera_head=h, **HEADS_TRAIN) for h in ("factorised", "flow")]
    trains = list(train.starmap([(c, keys) for c in configs]))
    arms = [
        ("factorised, camera temperature 0.5", trains[0]["key"], 0.5),
        ("flow, noise scale 0.5", trains[1]["key"], 0.5),
        ("flow, noise scale 1.0", trains[1]["key"], 1.0),
    ]
    evals = list(
        evaluate.starmap([(EvalConfig(camera_temperature=t, **HEADS_EVAL), k) for _, k, t in arms])
    )
    stages = [added, added_pack, added_extract, *labels, *trains, *evals]
    summary = {
        "supplement": added,
        "pack": added_pack,
        "extract": added_extract,
        "labels": labels,
        "train": trains,
        "evaluate": [{"arm": name, **e} for (name, _, _), e in zip(arms, evals, strict=True)],
        "total_cost_usd_est": round(sum(r["cost_usd_est"] for r in stages), 4),
    }
    volume.reload()
    (VOLUME_ROOT / "results" / "camera_heads_round_latest.json").write_text(
        json.dumps(summary, indent=2)
    )
    volume.commit()
    return summary


# The windows' pack and DINOv3 extraction (agent's choice, awaiting review).
# About 300 windows of up to 600 frames: about 45,000 decision steps, a third
# of the kill supplement's 140,000 (4 A100 shards, $1.34, 2026-10-12). Each
# shard pays about 150 s of fixed cost (start, model load, Volume commit),
# so 2 shards: about $0.5 for extraction (estimate in status.md, 2026-10-14).
# 16 packs of about 19 windows (about 120 MB each); n_shards must divide n_packs.
WINDOW_PACK = PackConfig(n_packs=16)
WINDOW_FEATURES = FeatureConfig(encoder="dinov3_vitl", n_shards=2)


@app.function(
    volumes={VOLUME_MOUNT: volume},
    timeout=5 * 3600,  # windows (3 h) + pack, extract and labels
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def window_data() -> dict[str, Any]:
    """Cut the 30 s windows (``WindowConfig()``), then pack them, extract DINOv3 and labels.

    One launch for the windows' whole data path, each stage cached by key.
    Packing and extraction (GPUs) start only if the windows pass the checks
    fixed in ``mcgnn.stages.windows.gate``; otherwise this stops after the
    cutting and returns why. Estimated total about $0.8-1.5
    (``mcgnn.stages.windows`` and ``WINDOW_FEATURES``).

        uv run modal run --detach src/mcgnn/modal_app.py::window_data
    """
    from mcgnn.stages.windows import gate

    cfg = WindowConfig()
    cut = windows.remote(cfg)
    failures = gate(cut["summary"], cfg)
    if failures:
        return {"windows": cut, "gate_failures": failures, "stopped": "before packing"}
    packed = pack.remote(WINDOW_PACK, cut["key"])
    extracted = extract.remote(WINDOW_FEATURES, packed["key"])
    labels = camera_labels.remote(extracted["key"])
    stages = [cut, packed, extracted, labels]
    return {
        "windows": cut,
        "pack": packed,
        "extract": extracted,
        "labels": labels,
        "total_cost_usd_est": round(sum(r["cost_usd_est"] for r in stages), 4),
    }
