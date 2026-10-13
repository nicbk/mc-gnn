"""Stage 4: online evaluation of a trained policy in the Minecraft simulator.

Runs ``EvalConfig.trials`` trials of each task across ``EvalConfig.workers``
simulator processes, while this (coordinating) process holds the encoder and
policy on the GPU and answers each worker's decision steps in batches.
Writes into the stage's result directory:

- ``results.json``: per task, the success rate with its 95% Wilson interval,
  and every trial's outcome;
- ``videos/<task>-<trial>.mp4``: the first ``videos_per_task`` trials of
  each task;
- with System 2 instructions, ``instructions.jsonl`` (what System 2 said,
  per tick) and ``steps.jsonl`` (``Agent``'s per-step log: target, Qwen's
  answer, instruction, action; for ``scripts/overlay_video.py``).

With a tick budget longer than a task's published cap
(``EvalConfig.max_steps_override``), each task also reports its successes
within the published cap, counted from the same trials.

Must run under a virtual display (``xvfb-run``); ``mcgnn.modal_app`` starts
it as ``python -m mcgnn.stages.evaluate <args.json>`` so that the worker
processes are spawned from an ordinary script (see ``main``).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, replace
from multiprocessing.connection import wait
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mcgnn.configs.evaluate import EvalConfig
from mcgnn.evaluation import worker
from mcgnn.evaluation.agent import Agent
from mcgnn.evaluation.stats import wilson_interval
from mcgnn.evaluation.tasks import TASKS

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    import numpy as np
    import numpy.typing as npt


def trial_seed(eval_seed: int, event_key: str, index: int) -> int:
    """Seed of one trial: the same for every policy, and for any task list.

    Hashed from the task's name (not its position in ``EvalConfig.tasks``), so
    a task's trials are identical whether it is evaluated alone or in the
    full suite. Below 2**32, the limit of ``np.random.seed``.
    """
    digest = hashlib.sha256(f"{eval_seed}:{event_key}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _trials(cfg: EvalConfig, video_dir: Path) -> list[worker.Trial]:
    """Every trial to run, interleaving tasks so a cut-short run covers all of them."""
    trials: list[worker.Trial] = []
    for index in range(cfg.trials):
        for event_key in cfg.tasks:
            name = event_key.replace(":", "-")
            video = video_dir / f"{name}-{index:02d}.mp4" if index < cfg.videos_per_task else None
            trials.append(
                worker.Trial(
                    event_key=event_key,
                    index=index,
                    seed=trial_seed(cfg.seed, event_key, index),
                    max_steps=cfg.max_steps_override or TASKS[event_key].max_steps,
                    video_path=str(video) if video else None,
                )
            )
    return trials


def _crashed(trial: worker.Trial, error: str) -> worker.TrialResult:
    """Result for a trial whose worker process died."""
    return worker.TrialResult(
        event_key=trial.event_key,
        index=trial.index,
        success=False,
        steps=0,
        seconds=0.0,
        start_inventory="",
        video_path=None,
        error=error,
    )


def run(
    cfg: EvalConfig,
    policy_path: Path,
    encoder_name: str,
    ticks_per_step: int,
    result_dir: Path,
    device: torch.device,
    hf_dir: str | None = None,
) -> dict[str, Any]:
    """Evaluate the policy at ``policy_path``; return the summary for the run record.

    ``hf_dir`` holds cached model snapshots (System 2 weights), if any.
    """
    unknown = [t for t in cfg.tasks if t not in TASKS]
    if unknown:
        raise KeyError(f"no task spec for {unknown}; known: {sorted(TASKS)}")
    video_dir = result_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    # Each Minecraft launch starts a MineStudio thread that drains the game's
    # stdout into <logdir>/logs/. It creates that directory without exist_ok,
    # so when two workers launch at once one thread dies, and that game blocks
    # once its stdout pipe fills. Creating the directory first, before any
    # worker exists, removes the race; workers inherit the variable.
    log_dir = result_dir / "minecraft"
    (log_dir / "logs").mkdir(parents=True, exist_ok=True)
    os.environ["MALMO_MINECRAFT_OUTPUT_LOGDIR"] = str(log_dir)
    pointer = None
    if cfg.system2 is not None:
        from mcgnn.system2 import (
            PINNED_REVISIONS,
            GroundedPointer,
            Pointer,
            Watcher,
            snapshot_dir,
        )

        revision = PINNED_REVISIONS[cfg.system2]
        cached = snapshot_dir(hf_dir, cfg.system2, revision) if hf_dir else None
        if cached is not None and not (Path(cached) / ".complete").exists():
            cached = None  # not cached on the Volume yet: load from the Hub
        pointer = Pointer(cfg.system2, revision, device.type, weights_dir=cached)
        if cfg.system2_prompt == "ground":
            pointer = GroundedPointer(pointer, cfg.system2_narrow_rounds)
        elif cfg.system2_prompt == "watch":
            pointer = Watcher(pointer)
        elif cfg.system2_prompt != "plan":
            raise ValueError(f"unknown system2_prompt {cfg.system2_prompt!r}")
    agent = Agent(
        policy_path,
        encoder_name,
        device,
        cfg.temperature,
        cfg.camera_temperature,
        pointer=pointer,
        period_steps=cfg.system2_period_steps,
        instruction_source=cfg.instruction_source,
        guidance=cfg.instruction_guidance,
    )
    instruction_logs = (result_dir / "instructions.jsonl").open("a")
    step_logs = (result_dir / "steps.jsonl").open("a")

    pending = _trials(cfg, video_dir)
    queue = list(pending)
    results: list[worker.TrialResult] = []
    retried: set[tuple[str, int]] = set()
    stream = (result_dir / "results.jsonl").open("w")  # each finished trial, as it lands
    ctx = mp.get_context("spawn")  # each worker starts clean: no CUDA or JVM state copied
    conns: dict[int, Connection] = {}
    procs: dict[int, mp.process.BaseProcess] = {}
    running: dict[int, worker.Trial] = {}
    last_heard: dict[int, float] = {}

    def spawn(slot: int) -> None:
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker.serve, args=(child, ticks_per_step), daemon=True)
        proc.start()
        conns[slot], procs[slot] = parent, proc

    def assign(slot: int) -> None:
        if not queue:
            return
        trial = queue.pop(0)
        agent.start(slot, trial.event_key, sampling_seed=trial.seed)
        conns[slot].send(trial)
        running[slot] = trial
        last_heard[slot] = time.time()

    def finish(slot: int, result: worker.TrialResult) -> None:
        key = (result.event_key, result.index)
        state = agent.slots.get(slot)
        if state is not None and state.instruction_log:  # E4-min: what System 2 said, per tick
            record = {"event_key": result.event_key, "index": result.index,
                      "error": bool(result.error), "ticks": state.instruction_log}  # fmt: skip
            instruction_logs.write(json.dumps(record) + "\n")
            instruction_logs.flush()
            record = {"event_key": result.event_key, "index": result.index,
                      "error": bool(result.error), "steps": state.step_log}  # fmt: skip
            step_logs.write(json.dumps(record) + "\n")
            step_logs.flush()
        if result.error and key not in retried:  # one retry of a crashed trial
            retried.add(key)
            queue.insert(0, running[slot])
            print("RETRY", key, result.error.strip().splitlines()[-1], flush=True)
        else:
            results.append(result)
            stream.write(json.dumps(asdict(result)) + "\n")
            stream.flush()
            print("TRIAL", json.dumps(asdict(result) | {"start_inventory": None}), flush=True)
        del running[slot]

    def replace_worker(slot: int, error: str) -> None:
        """Count the slot's trial as crashed and start a new worker in its place.

        A killed worker's game keeps running in its own process group;
        MineStudio's next launch garbage-collects such orphans.
        """
        if procs[slot].is_alive():
            procs[slot].kill()
        procs[slot].join(timeout=30)
        finish(slot, _crashed(running[slot], error))
        spawn(slot)
        assign(slot)

    started = time.time()
    for slot in range(min(cfg.workers, len(queue))):
        spawn(slot)
        assign(slot)
    while running:
        # A game launch can hang without raising (MineStudio waits on its output
        # with no timeout), so every wait is bounded and silent workers replaced.
        ready = wait([conns[s] for s in running], timeout=30)
        now = time.time()
        frames: dict[int, npt.NDArray[np.uint8]] = {}
        for slot in list(running):
            if conns[slot] not in ready:
                if now - last_heard[slot] > cfg.stall_seconds:
                    replace_worker(slot, f"no message for {cfg.stall_seconds} s (hung)")
                continue
            last_heard[slot] = now
            try:
                kind, payload = conns[slot].recv()
            except EOFError:  # the worker process died (e.g. a JVM crash took it down)
                replace_worker(slot, f"worker exit code {procs[slot].exitcode}")
                continue
            if kind == "obs":
                frames[slot] = payload
            else:
                finish(slot, payload)
                assign(slot)
        if frames:
            for slot, actions in agent.act(frames).items():
                try:
                    conns[slot].send(actions)
                except (BrokenPipeError, ConnectionResetError):  # died after its frame
                    replace_worker(slot, f"worker exit code {procs[slot].exitcode}")
    stream.close()
    instruction_logs.close()
    step_logs.close()
    for slot, conn in conns.items():
        if procs[slot].is_alive():
            conn.send(None)
    for proc in procs.values():
        proc.join(timeout=60)

    per_task: dict[str, Any] = {}
    for event_key in cfg.tasks:
        mine = sorted((r for r in results if r.event_key == event_key), key=lambda r: r.index)
        scored = [r for r in mine if r.error is None]
        n_success = sum(r.success for r in scored)
        low, high = wilson_interval(n_success, len(scored)) if scored else (0.0, 1.0)
        published = TASKS[event_key].max_steps
        n_published = sum(r.success and r.steps <= published for r in scored)
        low_p, high_p = wilson_interval(n_published, len(scored)) if scored else (0.0, 1.0)
        per_task[event_key] = {
            "success_rate": n_success / len(scored) if scored else None,
            "wilson_95": [round(low, 4), round(high, 4)],
            "successes": n_success,
            "trials_scored": len(scored),
            "trials_errored": len(mine) - len(scored),
            "max_steps": cfg.max_steps_override or TASKS[event_key].max_steps,
            # The published protocol's number, from the same trials.
            "published_max_steps": published,
            "successes_within_published": n_published,
            "wilson_95_within_published": [round(low_p, 4), round(high_p, 4)],
            "source": TASKS[event_key].source,
            "trials": [asdict(r) for r in mine],
        }
    summary = {
        "per_task": per_task,
        "eval_seconds": round(time.time() - started, 1),
        "system2_calls": agent.pointer_calls,
        "system2_seconds": round(agent.pointer_seconds, 1),
        "retried": sorted(f"{e}#{i}" for e, i in retried),
    }
    (result_dir / "results.json").write_text(json.dumps(summary, indent=2))
    errored = {k: v["trials_errored"] for k, v in per_task.items() if v["trials_errored"]}
    if errored:
        # Fewer scored trials than the protocol's: never let this become the
        # cached result. results.json above keeps what was learned.
        raise RuntimeError(f"trials still failing after one retry: {errored}")
    fields = (
        "success_rate", "wilson_95", "successes", "trials_scored", "trials_errored",
        "max_steps", "published_max_steps", "successes_within_published",
    )  # fmt: skip
    return {
        "per_task": {k: {f: v[f] for f in fields} for k, v in per_task.items()},
        "eval_seconds": summary["eval_seconds"],
        "system2_calls": summary["system2_calls"],
        "system2_seconds": summary["system2_seconds"],
    }


def main() -> None:
    """Script entry point: ``python -m mcgnn.stages.evaluate <args.json>``.

    The arguments file holds ``config`` (EvalConfig fields), ``policy_path``,
    ``encoder``, ``ticks_per_step``, ``result_dir`` and ``device``. The
    summary is written to ``<result_dir>/summary.json``. Running as a script
    (not inside the Modal function's own process) gives the spawned workers
    an ordinary ``__main__`` to re-import.
    """
    args = json.loads(Path(sys.argv[1]).read_text())
    config = args["config"]
    cfg = replace(EvalConfig(), **{**config, "tasks": tuple(config["tasks"])})
    result_dir = Path(args["result_dir"])
    summary = run(
        cfg,
        Path(args["policy_path"]),
        args["encoder"],
        int(args["ticks_per_step"]),
        result_dir,
        torch.device(args["device"]),
        args.get("hf_dir"),
    )
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
