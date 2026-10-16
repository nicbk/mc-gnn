r"""One E5 evaluation on a Colab GPU runtime, end to end: ``e5_evaluate``'s Colab twin.

Runs in the simulator environment, after ``mcgnn.colab.install``:

    /content/mcgnn-colab/venv-sim/bin/python -m mcgnn.colab.run \
        --arm qwen_dense:phrases@4 --tasks kill_entity:sheep,kill_entity:zombie \
        --trials 30 --max-steps 600 --history-ticks 0

The arguments are ``modal_e5.e5_evaluate``'s and build the same ``EvalConfig``
(``e5_eval_config``), so a Colab run and a Modal run of the same arm play the
same trials in the same worlds with the same seeds. Steps:

1. **Key.** ``stages.evaluate.key_inputs``, as Modal's ``evaluate``, with
   Qwen's settings naming where it ran (``RUNNER``, the GPU and its share)
   and ``"runner": "colab"``: a Colab result never passes for a Modal one.
   A finished result (its ``record.json`` on Drive) is returned, not rerun.
2. **Inputs** (``fetch``): the trained policy, the graph table, Qwen.
3. **Qwen** (``system2_server``) starts in the vLLM environment and loads
   before the evaluation, so vLLM takes its share of a GPU still empty.
4. **The evaluation script** (``python -m mcgnn.stages.evaluate``) runs
   under ``timeout`` and ``xvfb-run``, as on Modal, with ``resume``: trials a
   cut-short session finished are kept.
5. **Results** are copied to Drive every ``SYNC_EVERY_S`` seconds and at the
   end; the record (Modal's fields; ``environment`` also lists Qwen's
   environment) is written last, as the completion marker.

Billing is Colab compute units, which the runtime reports; the record gives
the time and the GPU, not a dollar estimate. The hard stop is ``--minutes``
(the evaluation is killed and Qwen with it); end the runtime afterwards (the
notebook's last cell) so it stops drawing units.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mcgnn import run_environment, runs
from mcgnn.colab import fetch
from mcgnn.colab.install import JAVA_HOME, repo_root
from mcgnn.colab.paths import DEFAULT_DRIVE, DEFAULT_LOCAL, ColabPaths

RUNNER = "colab"
SYNC_EVERY_S = 120  # as Modal's EVAL_COMMIT_EVERY_S
QWEN_LOAD_TIMEOUT_S = 30 * 60  # download is done by then; loading takes a few minutes
# GPU memory kept for the simulator side (encoder, text embedder, policy, CUDA context);
# Qwen3.5-9B in bfloat16 needs about 18 GB for weights plus its KV cache.
SIM_SIDE_GB = 14.0
MIN_GPU_GB = 34.0  # below this Qwen and the simulator side do not both fit (an L4 or T4)


def default_workers() -> int:
    """Simulators for this machine: Modal gives each about 2 cores (8 on 16), here vCPUs / 3."""
    return max(1, ((os.cpu_count() or 4) - 2) // 3)


def gpu() -> tuple[str, float]:
    """The GPU's name and memory in GB; fails if there is none (no silent CPU run)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no GPU: choose a GPU runtime (Runtime > Change runtime type)")
    props = torch.cuda.get_device_properties(0)
    return props.name, props.total_memory / 1e9


def qwen_share(total_gb: float) -> float:
    """The share of the GPU vLLM may take: all but ``SIM_SIDE_GB``, at most 0.85."""
    if total_gb < MIN_GPU_GB:
        raise RuntimeError(
            f"{total_gb:.0f} GB of GPU memory; Qwen and the policy need "
            f"{MIN_GPU_GB:.0f} GB (an A100 or H100 runtime)"
        )
    return round(min(0.85, (total_gb - SIM_SIDE_GB) / total_gb), 2)


def sync(source: Path, target: Path) -> int:
    """Copy files new or changed in ``source`` into ``target`` (same layout); returns how many."""
    copied = 0
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        dest = target / path.relative_to(source)
        stat = path.stat()
        if (
            dest.exists()
            and dest.stat().st_size == stat.st_size
            and (dest.stat().st_mtime >= stat.st_mtime)
        ):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied += 1
    return copied


def begin_attempt(work: Path) -> tuple[float, int]:
    """The first attempt's start and this attempt's number (``modal_app._begin_attempt``)."""
    path = work / "work" / "attempts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    state = json.loads(path.read_text()) if path.exists() else {"first_started": now, "starts": []}
    state["starts"].append(now)
    path.write_text(json.dumps(state))
    return float(state["first_started"]), len(state["starts"])


def venv_packages(python: Path, names: tuple[str, ...]) -> dict[str, str | None]:
    """Versions of ``names`` installed in another environment (Qwen's), for the record."""
    code = (
        "import json, importlib.metadata as m\n"
        "def v(n):\n    try: return m.version(n)\n    except m.PackageNotFoundError: return None\n"
        f"print(json.dumps({{n: v(n) for n in {list(names)!r}}}))"
    )
    out = subprocess.run([str(python), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def start_qwen(paths: ColabPaths, weights: Path, decoding: str, share: float, work: Path) -> Any:
    """Start ``system2_server`` and wait until it has loaded; returns (process, address, key)."""
    authkey = work / "work" / "system2.key"
    ready = work / "work" / "system2.ready"
    authkey.write_bytes(secrets.token_bytes(32))
    ready.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(repo_root() / "src")}
    log = (work / "system2.log").open("a")
    proc = subprocess.Popen(
        [
            str(paths.python(paths.vllm_venv)),
            "-u",
            "-m",
            "mcgnn.colab.system2_server",
            "--weights",
            str(weights),
            "--decoding",
            decoding,
            "--authkey-file",
            str(authkey),
            "--ready-file",
            str(ready),
            "--gpu-share",
            str(share),
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    deadline = time.time() + QWEN_LOAD_TIMEOUT_S
    while not ready.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"Qwen's server exited ({proc.returncode}); see {work}/system2.log")
        if time.time() > deadline:
            proc.kill()
            raise TimeoutError(f"Qwen did not load in {QWEN_LOAD_TIMEOUT_S} s")
        time.sleep(5)
    print("QWEN READY at", ready.read_text(), flush=True)
    return proc, ready.read_text(), authkey


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """One evaluation (module docstring); returns its record."""
    from mcgnn.modal_e5 import (
        E5_TRAINED,
        SYSTEM2_DECODING,
        SYSTEM2_MODEL,
        e5_eval_config,
        e5_graphs_key,
        system2_settings,
    )
    from mcgnn.stages.evaluate import key_inputs

    paths = ColabPaths(local=args.local, drive=args.drive)
    cfg = e5_eval_config(
        args.tasks,
        args.trials,
        args.workers or default_workers(),
        args.videos,
        args.max_steps,
        not args.same_world,
        args.history_ticks,
        args.indices,
    )
    train_key = args.train_key or E5_TRAINED[args.arm]
    graphs_key = e5_graphs_key(args.arm)
    gpu_name, gpu_gb = gpu()
    share = args.gpu_share or qwen_share(gpu_gb)
    settings = system2_settings({"runner": RUNNER, "gpu": gpu_name, "gpu_share": share})
    simulator = run_environment.simulator_fingerprint(paths.minestudio)
    if simulator["engine_jar_sha256"] is None:
        raise FileNotFoundError(f"no game engine under {paths.minestudio}: run mcgnn.colab.install")
    inputs = key_inputs(cfg, simulator, settings, graphs_key) | {"runner": RUNNER}
    key = runs.cache_key(
        "evaluate", inputs, runs.stage_code_hash("mcgnn.stages.evaluate"), train_key
    )
    final, work = paths.results / key, paths.work / key
    if (existing := runs.read_record(final)) is not None:
        print("CACHED", key, flush=True)
        return existing
    print("KEY", key, flush=True)
    if final.exists():  # an earlier session's partial run: continue from its trials
        print("RESUMING from Drive:", sync(final, work), "files", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    started, attempts = begin_attempt(work)

    policy, trained = fetch.trained_policy(paths, train_key)
    graphs_dir = fetch.graph_table(paths, graphs_key)
    weights = fetch.qwen_weights(paths, SYSTEM2_MODEL)
    qwen, address, authkey = start_qwen(paths, weights, SYSTEM2_DECODING, share, work)
    try:
        call = {
            "config": asdict(cfg),
            "policy_path": str(policy),
            "encoder": trained["encoder"],
            "ticks_per_step": trained["ticks_per_step"],
            "result_dir": str(work),
            "device": "cuda",
            "hf_dir": str(paths.hf_cache),
            "system2_address": address,
            "system2_authkey": str(authkey),
            "graphs_dir": str(graphs_dir),
            "resume": True,
        }
        (work / "args.json").write_text(json.dumps(call, indent=2))
        returncode = run_script(paths, work, args.minutes * 60 - (time.time() - started))
    finally:
        qwen.terminate()
        try:
            qwen.wait(timeout=60)
        except subprocess.TimeoutExpired:
            qwen.kill()
        sync(work, final)
    if returncode != 0:
        raise RuntimeError(f"evaluation script exited with {returncode}; see {final}/eval.log")
    return finish(
        paths, key, cfg, train_key, started, attempts, settings, graphs_key, gpu_name, final, work
    )


def run_script(paths: ColabPaths, work: Path, seconds: float) -> int:
    """The evaluation script under ``timeout`` and ``xvfb-run`` (Modal's command); its exit code.

    Its output streams to the notebook and ``eval.log``; the working copy is
    copied to Drive every ``SYNC_EVERY_S``.
    """
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root() / "src"),
        "MINESTUDIO_DIR": str(paths.minestudio),
        "JAVA_HOME": JAVA_HOME,
        "PATH": f"{JAVA_HOME}/bin:{os.environ.get('PATH', '')}",
        "HF_HOME": str(paths.hf_home),
    }
    command = [
        "timeout",
        str(max(60, int(seconds))),
        "xvfb-run",
        "-a",
        "-s",
        "-screen 0 1024x768x24",
        str(paths.python(paths.sim_venv)),
        "-u",
        "-X",
        "faulthandler",
        "-m",
        "mcgnn.stages.evaluate",
        str(work / "args.json"),
    ]
    final = paths.results / work.name
    with (work / "eval.log").open("a") as log:
        proc = subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        assert proc.stdout is not None
        last_sync = time.time()
        for line in proc.stdout:  # the trial lines stream to the notebook as on Modal's logs
            sys.stdout.write(line)
            log.write(line)
            if time.time() - last_sync > SYNC_EVERY_S:
                log.flush()
                sync(work, final)
                last_sync = time.time()
        return proc.wait()


def finish(
    paths: ColabPaths,
    key: str,
    cfg: Any,
    train_key: str,
    started: float,
    attempts: int,
    settings: dict[str, Any],
    graphs_key: str,
    gpu_name: str,
    final: Path,
    work: Path,
) -> dict[str, Any]:
    """Write the record on Drive last (``modal_app._finish``'s fields); returns it."""
    summary = json.loads((work / "summary.json").read_text())
    summary |= {"system2": settings, "graphs": graphs_key}
    env = run_environment.environment()
    env["system2_packages"] = venv_packages(
        paths.python(paths.vllm_venv), ("vllm", "torch", "transformers")
    )
    record = {
        "status": "complete",
        "stage": "evaluate",
        "key": key,
        "upstream": train_key,
        "config": asdict(cfg),
        "code_tree": runs.code_tree_hash(),
        "git_commit": runs.git_commit(),
        "environment": env,
        "seconds": round(time.time() - started, 1),
        "attempts": attempts,
        "cost_usd_est": 0.0,  # billed as Colab compute units, which the runtime reports
        "billing": "Colab compute units",
        "resources": {
            "runner": RUNNER,
            "gpu": gpu_name,
            "cpu_count": os.cpu_count(),
            "workers": cfg.workers,
        },
        "summary": summary,
    }
    sync(work, final)
    stored = runs.write_record(final, record)
    rates = {t: f"{v['successes']}/{v['trials_scored']}" for t, v in summary["per_task"].items()}
    print("EVALUATED", key, json.dumps({"successes": rates}), flush=True)
    return stored


def parser() -> argparse.ArgumentParser:
    """``e5_evaluate``'s arguments, and where the Colab runner keeps things."""
    from mcgnn.modal_e5 import E5_EVAL_TASKS

    p = argparse.ArgumentParser(description="One E5 evaluation on this Colab runtime.")
    p.add_argument("--arm", required=True, help="an E5_TRAINED name, e.g. qwen_dense:phrases@4")
    p.add_argument("--train-key", default="", help="a policy not yet in E5_TRAINED")
    p.add_argument("--tasks", default=",".join(E5_EVAL_TASKS))
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--workers", type=int, default=0, help="simulators (0: default_workers())")
    p.add_argument("--videos", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=0, help="0: each task's published cap")
    p.add_argument("--same-world", action="store_true", help="all trials in one world")
    p.add_argument("--history-ticks", type=int, default=3)
    p.add_argument("--indices", default="", help="comma-separated trial indices to run alone")
    p.add_argument("--minutes", type=int, default=180, help="hard stop for the whole run")
    p.add_argument("--gpu-share", type=float, default=0.0, help="vLLM's share (0: qwen_share)")
    p.add_argument("--local", type=Path, default=DEFAULT_LOCAL)
    p.add_argument("--drive", type=Path, default=DEFAULT_DRIVE)
    return p


def main() -> None:
    """Command line (module docstring)."""
    evaluate(parser().parse_args())


if __name__ == "__main__":
    main()
