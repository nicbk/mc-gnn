"""Modal functions and entry points of features/system2-graph (experiments E0–E4).

A separate app file, so ``modal_app.py`` does not keep growing (AGENTS.md,
"Manage complexity through folder structure"). It includes the base app, so
its entry points call the existing stages (``train``, ``evaluate``) directly:

    uv run modal run --detach src/mcgnn/modal_s2.py::system2_e0
    uv run modal run --detach src/mcgnn/modal_s2.py::system2_e1

Every stage keeps the base app's rules: cached by key, a record written last,
a timeout as the hard stop, ``retries=0``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any

import modal

from mcgnn import costs, modal_app, runs
from mcgnn.configs.extract import FeatureConfig
from mcgnn.configs.pack import PackConfig
from mcgnn.configs.supplement import SupplementConfig
from mcgnn.configs.targets import TargetConfig
from mcgnn.configs.train import TrainConfig
from mcgnn.configs.windows import WindowConfig
from mcgnn.modal_app import (
    COORD_RES,
    GATE_DINOV3_EXTRACT_KEY,
    HEADS_TRAIN,
    VOLUME_MOUNT,
    Resources,
)

app = modal.App("mcgnn-s2", image=modal_app.image)
app.include(modal_app.app)

# One targets shard: reads one extract shard's tokens (10–21 GB, memory-mapped)
# and its packs, and tracks on the CPU.
TARGETS_RES = Resources(cpu=4.0, memory_mb=24 * 1024)


def _vol() -> Any:
    return modal_app.volume  # looked up at call time, so tests can stub it


def data_keys() -> dict[str, Any]:
    """Keys of the cached DINOv3 extractions this unit trains on, from the current code.

    The gate's extraction and the kill supplement (camera-heads round,
    2026-10-12), recomputed exactly as their stages compute them, plus the
    targets key of each under ``TargetConfig()``.
    """
    base_pack = modal_app._pack_key(PackConfig(), modal_app._prepare_key())
    base_extract = modal_app._extract_key(FeatureConfig(encoder="dinov3_vitl"), base_pack)
    supplement_key = runs.cache_key(
        "supplement", SupplementConfig(), runs.stage_code_hash("mcgnn.stages.supplement")
    )
    added_pack = modal_app._pack_key(PackConfig(), supplement_key)
    added_extract = modal_app._extract_key(
        FeatureConfig(encoder="dinov3_vitl", n_shards=4), added_pack
    )
    extracts = (base_extract, added_extract)
    return {
        "extracts": extracts,
        "packs": (base_pack, added_pack),
        "targets": tuple(_targets_key(TargetConfig(), k) for k in extracts),
    }


def window_data_keys(cfg: WindowConfig | None = None) -> dict[str, Any]:
    """Keys of the 30 s windows' data (``modal_app.window_data``), from the current code.

    Shaped like ``data_keys`` (tuples, one entry here), so a caller can add
    the windows' packs and extractions to the base data's; labels are
    ``modal_app._labels_key`` of each extraction. ``windows`` is the window
    stage's key (its ``clips.json`` and ``windows.jsonl``).
    """
    windows_key = modal_app.windows_key(cfg or WindowConfig())
    pack_key = modal_app._pack_key(modal_app.WINDOW_PACK, windows_key)
    extract_key = modal_app._extract_key(modal_app.WINDOW_FEATURES, pack_key)
    return {"windows": windows_key, "packs": (pack_key,), "extracts": (extract_key,)}


def _targets_key(cfg: TargetConfig, extract_key: str) -> str:
    return runs.cache_key("targets", cfg, runs.stage_code_hash("mcgnn.stages.targets"), extract_key)


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=30 * 60,
    retries=0,
    scaledown_window=2,
    cpu=TARGETS_RES.cpu,
    memory=TARGETS_RES.memory_mb,
)
def targets_shard(cfg: TargetConfig, extract_key: str, shard: int) -> dict[str, Any]:
    """One CPU container's share of the targets stage: extract shard ``shard``."""
    from mcgnn.stages import targets as stage

    extract_record = runs.read_record(modal_app._result_dir(extract_key))
    if extract_record is None:
        raise FileNotFoundError(f"no completed extract record for {extract_key}")
    pack_key = str(extract_record["upstream"])
    pack_record = runs.read_record(modal_app._result_dir(pack_key))
    if pack_record is None:
        raise FileNotFoundError(f"no completed pack record for {pack_key}")
    out = modal_app._result_dir(_targets_key(cfg, extract_key))
    marker = out / "shards" / f"attempts-{shard:03d}"
    marker.mkdir(parents=True, exist_ok=True)
    started, attempts = modal_app._begin_attempt(marker)
    summary = stage.run_shard(
        cfg,
        modal_app._result_dir(extract_key),
        modal_app._result_dir(pack_key),
        int(pack_record["config"]["n_packs"]),
        int(extract_record["config"]["n_shards"]),
        shard,
        int(extract_record["config"]["ticks_per_step"]),
        out,
    )
    _vol().commit()
    seconds = time.time() - started
    return {
        **summary,
        "attempts": attempts,
        "seconds_all_attempts": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, TARGETS_RES.gpu, TARGETS_RES.cpu, TARGETS_RES.memory_mb / 1024
        ),
    }


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=45 * 60,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def targets(cfg: TargetConfig, extract_key: str) -> dict[str, Any]:
    """Stage 2c: hindsight targets for an extract result, one CPU container per shard."""
    from mcgnn.stages import targets as stage

    key = _targets_key(cfg, extract_key)
    out = modal_app._result_dir(key)
    if (existing := runs.read_record(out)) is not None:
        return existing
    extract_record = runs.read_record(modal_app._result_dir(extract_key))
    if extract_record is None:
        raise FileNotFoundError(f"no completed extract record for {extract_key}")
    out.mkdir(parents=True, exist_ok=True)
    started, attempts = modal_app._begin_attempt(out)
    n_shards = int(extract_record["config"]["n_shards"])
    shards = list(targets_shard.starmap([(cfg, extract_key, k) for k in range(n_shards)]))
    _vol().reload()
    summary = {**stage.combine(shards), "shards": shards}
    return modal_app._finish(
        key,
        "targets",
        cfg,
        extract_key,
        started,
        summary,
        COORD_RES,
        attempts,
        extra_cost=sum(s["cost_usd_est"] for s in shards),
    )


def _write_latest(name: str, summary: dict[str, Any]) -> None:
    _vol().reload()
    (modal_app.VOLUME_ROOT / "results").mkdir(exist_ok=True)
    (modal_app.VOLUME_ROOT / "results" / f"{name}_latest.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    _vol().commit()


def _check_base_extract(keys: dict[str, Any]) -> None:
    if keys["extracts"][0] != GATE_DINOV3_EXTRACT_KEY:
        raise RuntimeError(
            f"the gate's DINOv3 extract key is now {keys['extracts'][0]}: the extract code "
            "changed, so its cached features would not be reused"
        )
    for k in keys["extracts"]:
        if runs.read_record(modal_app._result_dir(k)) is None:
            raise FileNotFoundError(f"extract result {k} is not on the Volume")


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=60 * 60,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def system2_e0() -> dict[str, Any]:
    """E0: hindsight targets for both cached extractions (all shards in parallel)."""
    keys = data_keys()
    _check_base_extract(keys)
    made = list(targets.starmap([(TargetConfig(), k) for k in keys["extracts"]]))
    summary = {
        "targets": made,
        "total_cost_usd_est": round(sum(r["cost_usd_est"] for r in made), 4),
    }
    _write_latest("system2_e0", summary)
    return summary


# E1 arms (features/system2-graph/acceptance.md). The quarter-data arms train
# for 4x the epochs, so every arm takes about the same ~800 optimiser steps.
E1_ARMS: tuple[tuple[str, float], ...] = (
    ("b0", 1.0),
    ("feature", 1.0),
    ("graph", 1.0),
    ("graph_full", 1.0),
    ("graph_random", 1.0),
    ("b0", 0.25),
    ("feature", 0.25),
    ("graph", 0.25),
)

# E3 (online): the target-conditioned arm compared with B0, and the task it is run on.
E3_ARM = "graph_full"
E3_TASK = "kill_entity:sheep"


def e1_config(fusion: str, fraction: float, seed: int = 0) -> TrainConfig:
    """The training config of one E1 arm."""
    epochs = round(HEADS_TRAIN["epochs"] / fraction)
    return TrainConfig(
        **{**HEADS_TRAIN, "epochs": epochs},
        camera_head="joint",
        fusion=fusion,
        train_fraction=fraction,
        seed=seed,
    )


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def system2_e1(only: str = "") -> dict[str, Any]:
    """E1: every arm trained at once, one A100 each; ``only`` = comma-separated arm names.

    Arm names are ``<fusion>@<fraction>``, e.g. ``graph@1.0``. Writes
    ``results/system2_e1_latest.json`` with each arm's held-out metrics on
    the two target events.
    """
    keys = data_keys()
    _check_base_extract(keys)
    from mcgnn.stages.targets import gate_problems

    cap = TargetConfig().tracker.max_patches
    for t in keys["targets"]:
        record = runs.read_record(modal_app._result_dir(t))
        if record is None:
            raise FileNotFoundError(f"targets result {t} missing: run system2_e0 first")
        if problems := gate_problems(record["summary"], cap):  # never train on bad targets
            raise RuntimeError(f"targets {t[:12]} fail the sanity gates: {problems}")
    arms = [a for a in E1_ARMS if not only or f"{a[0]}@{a[1]}" in only.split(",")]
    configs = [e1_config(f, p) for f, p in arms]
    trains = list(
        modal_app.train.starmap([(c, keys["extracts"], keys["targets"]) for c in configs])
    )
    summary = {
        "arms": [
            {
                "arm": f"{f}@{p}",
                "key": t["key"],
                "cost_usd_est": t["cost_usd_est"],
                "best_val_loss": t["summary"]["best_val_loss"],
                "per_target_event_val": t["summary"]["per_target_event_val"],
                "config": asdict(c),
            }
            for (f, p), c, t in zip(arms, configs, trains, strict=True)
        ],
        "total_cost_usd_est": round(sum(t["cost_usd_est"] for t in trains), 4),
    }
    _write_latest("system2_e1", summary)
    return summary


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=4 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def system2_e3(
    trials: int = 3,
    narrow_rounds: int = 0,
    system2: str = "Qwen/Qwen3.5-4B",
    workers: int = 6,
) -> dict[str, Any]:
    """E3: online, on the sheep task, B0 against ``E3_ARM`` with Qwen as System 2.

    Both policies are E1's full-data checkpoints; their keys are recomputed
    from the current code (``e1_config``), never typed in. A checkpoint whose
    training finished but whose record is missing (E1 was stopped during the
    final summary) is completed first: ``train`` resumes after its last epoch
    and only writes the summary and record.

    One evaluation per arm, at once (one L4 each), with the evaluation's
    default temperatures, so the arms differ only in the policy and its
    targets. B0 runs without a pointer (its targets are blanked anyway). The
    other arm's pointer is told to find "a sheep" (``GroundedPointer``) with
    ``narrow_rounds`` rounds of Iterative Narrowing. ``trials=3`` is the quick
    check; 30 is the protocol. Closed-loop measures only: success and ticks
    to the kill, plus videos.
    """
    from mcgnn.configs.evaluate import EvalConfig

    keys = data_keys()
    extracts, targets = tuple(keys["extracts"]), tuple(keys["targets"])
    arms = {name: e1_config(name, 1.0) for name in ("b0", E3_ARM)}
    train_keys = {n: modal_app.train_key(c, extracts, targets) for n, c in arms.items()}
    for name, cfg in arms.items():
        if runs.read_record(modal_app._result_dir(train_keys[name])) is None:
            work = modal_app._result_dir(train_keys[name]) / "work" / "state.pt"
            if not work.exists():  # never start a fresh training run from here
                raise FileNotFoundError(f"{name} ({train_keys[name][:12]}) was never trained")
            print(f"completing the {name} record (resume after the last epoch)", flush=True)
            modal_app.train.remote(cfg, extracts, targets)

    videos = min(trials, 6)
    common = {"tasks": (E3_TASK,), "trials": trials, "workers": workers, "videos_per_task": videos}
    evals_cfg = {
        "b0": EvalConfig(**common),
        E3_ARM: EvalConfig(**common, system2=system2, system2_narrow_rounds=narrow_rounds),
    }
    evals = list(modal_app.evaluate.starmap([(evals_cfg[n], train_keys[n]) for n in arms]))
    summary = {
        "arms": [
            {"arm": n, "train_key": train_keys[n], "config": asdict(evals_cfg[n]), **e}
            for n, e in zip(arms, evals, strict=True)
        ],
        "total_cost_usd_est": round(sum(e["cost_usd_est"] for e in evals), 4),
    }
    _write_latest(f"system2_e3_t{trials}", summary)
    return summary


# -- Simulator camera scale (features/system2-graph/status.md) -------------------------------------
CAMERA_SCALE_RES = Resources(cpu=4.0, memory_mb=8 * 1024)


@app.function(
    image=modal_app.sim_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=CAMERA_SCALE_RES.cpu,
    memory=CAMERA_SCALE_RES.memory_mb,
    timeout=15 * 60,
    retries=0,
    scaledown_window=2,
)
def camera_scale() -> dict[str, Any]:
    """Pixels per degree of camera action in the simulator (``mcgnn.evaluation.camera_scale``).

    Runs the measurement under ``xvfb-run`` (Minecraft needs a display), as the
    evaluation does, and stores the result on the Volume.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    import mcgnn

    started = time.time()
    out = modal_app.VOLUME_ROOT / "checks" / "camera-scale" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    package_parent = str(Path(mcgnn.__file__).resolve().parent.parent)
    command = [
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24",
        sys.executable, "-u", "-m", "mcgnn.evaluation.camera_scale", str(out),
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": package_parent}
    subprocess.run(command, check=True, timeout=12 * 60, env=env)
    result = json.loads(out.read_text())
    seconds = time.time() - started
    result["cost_usd_est"] = costs.estimate_cost(
        seconds, None, CAMERA_SCALE_RES.cpu, CAMERA_SCALE_RES.memory_mb / 1024
    )
    out.write_text(json.dumps(result, indent=2))
    modal_app.volume.commit()
    return {k: v for k, v in result.items() if k != "rows"}


# -- Simulator info and VPT check (features/vpt-graph-finetune/route-probe.md) --------------------
SIM_INFO_RES = Resources(cpu=4.0, memory_mb=12 * 1024)


@app.function(
    image=modal_app.sim_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    secrets=[modal_app.hf_secret],
    cpu=SIM_INFO_RES.cpu,
    memory=SIM_INFO_RES.memory_mb,
    timeout=20 * 60,
    retries=0,
    scaledown_window=2,
)
def sim_info_check() -> dict[str, Any]:
    """Info keys, terrain commands and VPT-2x in the simulator (``evaluation.sim_info_check``).

    Runs the check under ``xvfb-run``, as ``camera_scale`` does, and stores the
    result (and three frames) on the Volume under ``checks/sim-info/``.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    import mcgnn

    started = time.time()
    out = modal_app.VOLUME_ROOT / "checks" / "sim-info" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    package_parent = str(Path(mcgnn.__file__).resolve().parent.parent)
    command = [
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24",
        sys.executable, "-u", "-m", "mcgnn.evaluation.sim_info_check", str(out),
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": package_parent}
    subprocess.run(command, check=True, timeout=17 * 60, env=env)
    result = json.loads(out.read_text())
    result["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, None, SIM_INFO_RES.cpu, SIM_INFO_RES.memory_mb / 1024
    )
    out.write_text(json.dumps(result, indent=2))
    modal_app.volume.commit()
    return result


# -- E4-min (features/system2-graph/e4-design.md) -----------------------------------------------
E4_SYSTEM2 = "Qwen/Qwen3.5-9B"
E4_EPOCHS = 12  # T3; the gate's original recipe peaked at epochs 12-13
E4_TRAIN_GPU = "H100"  # T3: the same function on a faster GPU (Function.with_options)
E4_ARMS = ("R", "T+tracker", "T+qwen")  # R: graph_full; T: graph_full + instruction node
# Also available: "T+none", T with every instruction blank (isolates the instructions).
G2_FILE = (
    "g2.json"  # the steering gate's verdict, beside the T checkpoint (scripts/steering_check.py)
)


def g2_file(guidance: float) -> str:
    """The G2 verdict's file name at a classifier-free guidance scale (``G2_FILE`` at 1)."""
    return G2_FILE if guidance == 1.0 else f"g2-w{guidance:g}.json"


# Gate G2's held-out windows: the SAM calibration run's held-out players' sheep clips
# (features/system2-graph/status.md, 2026-10-12).
G2_TOKENS = "checks/target-check/f59324c35e7ede1b/tokens-val.npz"
G2_RES = Resources(cpu=4.0, memory_mb=16 * 1024, gpu="L4")


def e4_config() -> TrainConfig:
    """T: E1's full-data graph_full recipe plus the instruction node.

    - T2 (2026-10-12): the instruction also reaches the action heads directly,
      and the vocabulary has no "a lot" phrases (T1 steered too weakly, G2).
    - T3 (2026-10-12, current): a second slot for "Attack." / "Walk forward.",
      and ``E4_EPOCHS`` epochs instead of 5 (T2's loss was still falling; the
      user asked for what works, so this is two changes against T2 at once).
    """
    from dataclasses import replace

    return replace(
        e1_config("graph_full", 1.0),
        instructions=True,
        instruction_skip=True,
        action_instructions=True,
        epochs=E4_EPOCHS,
    )


def find_trained(
    cfg: TrainConfig, extracts: tuple[str, ...], targets: tuple[str, ...]
) -> str | None:
    """The key of a completed training run of ``cfg`` on these inputs, or None.

    First the key the current code computes. Failing that (the code changed
    since, e.g. E1's checkpoints after E4-min's edits), a completed train
    record with the same upstream and config: fields the record lacks must
    be at their defaults. The checkpoint's architecture is unchanged by
    those edits (new options default off).
    """
    key = modal_app.train_key(cfg, extracts, targets)
    if runs.read_record(modal_app._result_dir(key)) is not None:
        return key
    from concurrent.futures import ThreadPoolExecutor

    upstream = modal_app._train_upstream(extracts, targets)
    want, default = asdict(cfg), asdict(TrainConfig())
    root = modal_app.VOLUME_ROOT / "results"
    dirs = [d for d in root.iterdir() if d.is_dir()]
    with ThreadPoolExecutor(16) as pool:  # small-file reads in parallel (Volume I/O rules)
        records = list(pool.map(lambda d: runs.read_record(d), dirs))
    for d, r in zip(dirs, records, strict=True):
        if r is None or r.get("stage") != "train" or r.get("upstream") != upstream:
            continue
        have = r["config"]
        same = all(
            runs._normalise(have.get(k, default[k])) == runs._normalise(v) for k, v in want.items()
        )
        if same:
            return d.name
    return None


def e4_eval_configs(
    trials: int, workers: int = 6, max_steps: int | None = None, guidance: float = 1.0
) -> dict[str, Any]:
    """The arms' evaluation configs: identical but for the instruction source.

    Every arm uses the same System 2 call (the ``Watcher``) for its targets,
    so R against T+tracker isolates the instruction node, T+tracker against
    T+qwen the instruction's source, and T+none against T+qwen the
    instructions themselves (same checkpoint, every instruction blank).
    ``max_steps``: the tick budget (None = the published cap); ``guidance``:
    classifier-free guidance for the T arms (``mcgnn.guidance``).
    """
    from mcgnn.configs.evaluate import EvalConfig

    common = {
        "tasks": (E3_TASK,), "trials": trials, "workers": workers,
        "videos_per_task": min(trials, 6), "system2": E4_SYSTEM2, "system2_prompt": "watch",
        "max_steps_override": max_steps,
    }  # fmt: skip
    return {
        "R": EvalConfig(**common),
        "T+tracker": EvalConfig(
            **common, instruction_source="tracker", instruction_guidance=guidance
        ),
        "T+qwen": EvalConfig(**common, instruction_source="qwen", instruction_guidance=guidance),
        "T+none": EvalConfig(**common, instruction_source="none"),  # blank: guidance moot
    }


def _instruction_counts(result_key: str) -> dict[str, int]:
    """How often each instruction was given in an evaluation (its ``instructions.jsonl``)."""
    from mcgnn.instructions import PHRASES

    _vol().reload()  # the evaluation container wrote it; this container's view may be stale
    path = modal_app._result_dir(result_key) / "instructions.jsonl"
    counts: dict[str, int] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            for _step, ids, _note in json.loads(line)["ticks"]:
                for idx in ids if isinstance(ids, list) else [ids]:  # one or two slots
                    name = PHRASES[idx] or "<none>"
                    counts[name] = counts.get(name, 0) + 1
    return counts


def _watch_stats(result_key: str) -> dict[str, Any]:
    """What System 2 answered over an evaluation (its ``steps.jsonl``), for the live watch.

    ``valid``: share of watch answers that parsed; ``seen``: share that saw
    the target; ``box_height_median``: Qwen's box height in pixels when seen
    (a sheep at the hit is about 150 px, ``mcgnn.instructions``);
    ``searching``: share of ticks with a sweep under way.
    """
    import statistics

    _vol().reload()  # the evaluation container wrote it; this container's view may be stale
    path = modal_app._result_dir(result_key) / "steps.jsonl"
    answers = []
    if path.exists():
        for line in path.read_text().splitlines():
            answers += [r["qwen"] for r in json.loads(line)["steps"] if "qwen" in r]
    if not answers:
        return {"ticks": 0}
    heights = [a["box"][3] - a["box"][1] for a in answers if a.get("box")]
    n = len(answers)
    return {
        "ticks": n,
        "valid": round(sum(a.get("valid", True) for a in answers) / n, 3),
        "seen": round(sum(a["point"] is not None for a in answers) / n, 3),
        "box_height_median": round(statistics.median(heights), 1) if heights else None,
        "searching": round(sum(a.get("search_side") is not None for a in answers) / n, 3),
    }


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=G2_RES.gpu,
    cpu=G2_RES.cpu,
    memory=G2_RES.memory_mb,
    timeout=15 * 60,
    retries=0,
    scaledown_window=2,
)
def system2_e4_g2(guidances: str = "1") -> list[dict[str, Any]]:
    """Gate G2 on a GPU (``mcgnn.evaluation.steering``), at each comma-separated guidance scale.

    Stores each verdict beside T (``g2_file``), where ``system2_e4`` looks for
    the scale it is launched with.
    """
    from mcgnn.evaluation.steering import run

    keys = data_keys()
    t_key = find_trained(e4_config(), tuple(keys["extracts"]), tuple(keys["targets"]))
    if t_key is None:
        raise FileNotFoundError("T has not been trained: run system2_e4 --stage train first")
    verdicts = []
    for guidance in (float(w) for w in guidances.split(",")):
        started = time.time()
        verdict = run(
            modal_app._result_dir(t_key) / "policy.pt",
            modal_app.VOLUME_ROOT / G2_TOKENS,
            "cuda",
            guidance,
        )
        seconds = time.time() - started
        verdict |= {
            "t_key": t_key,
            "seconds": round(seconds, 1),
            "cost_usd_est": costs.estimate_cost(
                seconds, G2_RES.gpu, G2_RES.cpu, G2_RES.memory_mb / 1024
            ),
        }
        path = modal_app._result_dir(t_key) / g2_file(guidance)
        path.write_text(json.dumps(verdict, indent=2))
        modal_app.volume.commit()
        print("G2", json.dumps({k: v for k, v in verdict.items() if k != "policy"}), flush=True)
        verdicts.append(verdict)
    return verdicts


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=3 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def system2_e4(
    stage: str,
    trials: int = 3,
    g2_override: str = "",
    arms: str = ",".join(E4_ARMS),
    max_steps: int = 0,
    guidance: float = 1.0,
) -> dict[str, Any]:
    """E4-min in gated stages: ``train``, then ``sanity`` (3 trials), then ``full`` (30).

    - ``train``: T on the E1 data (targets gated as in E1); R is E1's graph_full,
      found by its record.
    - ``sanity``: refuses unless gate G2's passing verdict is stored beside T
      (``results/<T>/g2.json``, written by ``scripts/steering_check.py``). Runs
      ``trials`` sheep trials per arm and prints a SANITY line per arm:
      errors, successes, System 2 calls, the instructions given.
    - ``full``: the same arms at ``trials`` (30), only after a sanity run of
      the same arms, tick budget and guidance finished with no errors.

    ``arms``: comma-separated names of ``e4_eval_configs``. ``max_steps``: the
    tick budget (0 = the published cap; success within the published cap is
    reported either way). ``guidance``: classifier-free guidance for the T
    arms; G2 must have been run at that scale (``system2_e4_g2``).

    ``g2_override``: a user's decision to go online although G2 failed, with
    its reason; stored in the summary so the bypass stays visible.
    """
    from mcgnn.stages.targets import gate_problems

    keys = data_keys()
    extracts, targets = tuple(keys["extracts"]), tuple(keys["targets"])
    cap = TargetConfig().tracker.max_patches
    for t in targets:
        record = runs.read_record(modal_app._result_dir(t))
        if record is None or gate_problems(record["summary"], cap):
            raise RuntimeError(f"targets {t[:12]} missing or failing the sanity gates")
    r_key = find_trained(e1_config("graph_full", 1.0), extracts, targets)
    if r_key is None:
        raise FileNotFoundError("R (E1's graph_full) has no completed training record")
    t_cfg = e4_config()
    if stage == "train":
        trained = modal_app.train.with_options(gpu=E4_TRAIN_GPU).remote(t_cfg, extracts, targets)
        res = modal_app.TRAIN_RES
        # The record's own estimate assumes TRAIN_RES's A100; this is the H100's.
        cost = costs.estimate_cost(trained["seconds"], E4_TRAIN_GPU, res.cpu, res.memory_mb / 1024)
        summary = {"R": r_key, "T": trained["key"], "T_summary": trained["summary"],
                   "gpu": E4_TRAIN_GPU, "cost_usd_est": cost}  # fmt: skip
        brief = {k: v for k, v in summary.items() if k != "T_summary"}
        print("TRAINED", json.dumps(brief), flush=True)
        _write_latest("system2_e4_train", summary)
        return summary
    t_key = find_trained(t_cfg, extracts, targets)
    if t_key is None:
        raise FileNotFoundError("T has not been trained: run stage 'train' first")
    g2_name = g2_file(guidance)
    g2_path = modal_app._result_dir(t_key) / g2_name
    g2 = json.loads(g2_path.read_text()) if g2_path.exists() else None
    if g2 is None or (not g2["pass"]["all"] and not g2_override):
        raise RuntimeError(f"gate G2 has not passed for T ({t_key[:12]}): see {g2_name}")
    if stage not in ("sanity", "full"):
        raise ValueError(f"unknown stage {stage!r}")
    chosen = tuple(a.strip() for a in arms.split(","))
    cfgs = e4_eval_configs(trials, max_steps=max_steps or None, guidance=guidance)
    unknown = [a for a in chosen if a not in cfgs]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; known: {sorted(cfgs)}")
    setup = {"arms_run": list(chosen), "max_steps": max_steps or None, "guidance": guidance}
    if stage == "full":
        latest = modal_app.VOLUME_ROOT / "results" / "system2_e4_sanity_latest.json"
        sanity = json.loads(latest.read_text()) if latest.exists() else None
        if (
            sanity is None
            or any(a.get("error") or a["errored"] for a in sanity["arms"])
            or {k: sanity.get(k) for k in setup} != setup
        ):
            raise RuntimeError(
                f"no clean sanity run of these arms and settings ({setup}): run 'sanity' first"
            )
    train_of = {"R": r_key, "T+tracker": t_key, "T+qwen": t_key, "T+none": t_key}
    calls = [(cfgs[a], train_of[a]) for a in chosen]
    results = list(modal_app.evaluate.starmap(calls, return_exceptions=True))
    label = "SANITY" if stage == "sanity" else "RESULT"
    arms_out = []
    for arm, res in zip(chosen, results, strict=True):
        if isinstance(res, BaseException):
            arms_out.append({"arm": arm, "error": repr(res)[:300], "errored": None})
            print(label, arm, "ERROR", repr(res)[:300], flush=True)
            continue
        task = res["summary"]["per_task"][E3_TASK]
        row = {
            "arm": arm, "train_key": train_of[arm], "eval_key": res["key"],
            "successes": task["successes"], "trials": task["trials_scored"],
            "errored": task["trials_errored"], "wilson_95": task["wilson_95"],
            "successes_within_published": task.get("successes_within_published"),
            "system2_calls": res["summary"]["system2_calls"],
            "instructions": _instruction_counts(res["key"]),
            "watch": _watch_stats(res["key"]),
            "cost_usd_est": res["cost_usd_est"],
        }  # fmt: skip
        arms_out.append(row)
        print(label, json.dumps(row), flush=True)
    cost = round(sum(a.get("cost_usd_est") or 0 for a in arms_out), 4)
    summary = {
        "stage": stage, "trials": trials, "arms": arms_out, "total_cost_usd_est": cost,
        "g2_pass": g2["pass"]["all"], "g2_override": g2_override or None, **setup,
    }  # fmt: skip
    _write_latest(f"system2_e4_{stage}", summary)
    return summary


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    timeout=4 * 3600,
    retries=0,
    cpu=COORD_RES.cpu,
    memory=COORD_RES.memory_mb,
    nonpreemptible=COORD_RES.nonpreemptible,
)
def system2_e0_e1() -> dict[str, Any]:
    """E0 then E1 in one launch: the targets, then every E1 arm trained on them."""
    e0 = system2_e0.remote()
    for t in e0["targets"]:  # for the live watch: coverage and slopes before E1 starts
        brief = {k: v for k, v in t["summary"].items() if k != "shards"}
        print("TARGETS", t["key"][:12], json.dumps(brief), flush=True)
    e1 = system2_e1.remote()
    return {
        "e0": e0,
        "e1": e1,
        "total_cost_usd_est": e0["total_cost_usd_est"] + e1["total_cost_usd_est"],
    }
