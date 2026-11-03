"""Stage 4: online evaluation of a trained policy in the Minecraft simulator.

Runs ``EvalConfig.trials`` trials of each task across ``EvalConfig.workers``
simulator processes, while this (coordinating) process holds the encoder and
policy on the GPU and answers each worker's decision steps in batches.
Writes into the stage's result directory:

- ``results.json``: per task, the success rate with its 95% Wilson interval,
  and every trial's outcome;
- ``videos/<task>-<trial>.mp4``: the first ``videos_per_task`` trials of
  each task;
- ``frames/<task>-<trial>.npz``: every trial's decision-step frames,
  lossless, exactly as the policy and Qwen received them
  (``evaluation.worker``, ``_Recording``);
- ``world.jsonl``: per trial, what the simulator reported at each decision
  step (position, view, health, menu, kills by mob, blocks mined, deaths and
  the game's other statistics; ``worker.world_state``);
- with System 2 instructions, ``instructions.jsonl`` (what System 2 said,
  per tick) and ``steps.jsonl`` (``Agent``'s per-step log: target, Qwen's
  answer, instruction, action; for ``scripts/overlay_video.py``);
- with Qwen's graphs (E5, ``system2_prompt`` "graph"), ``graphs.jsonl``:
  per trial, every System 2 tick in the annotation's row format (both raw
  answers, the memory, the graph, the chosen commands), and ``steps.jsonl``.

**E5: Qwen's graphs** (features/system2-graph/e5-evaluation.md). Qwen runs in
its own container (``system2_service``: a callable taking and returning a
tick's plain data, ``graphs.live.serve``'s side), and the text vectors start
from the training table's (``graphs_dir``). Time stops while Qwen answers,
and the slots step in lockstep (``_Lockstep``) so every slot at a tick is
answered in one batch.

With a tick budget longer than a task's published cap
(``EvalConfig.max_steps_override``), each task also reports its successes
within the published cap, counted from the same trials.

Must run under a virtual display (``xvfb-run``); ``mcgnn.modal_app`` (and
``mcgnn.colab.run``) start it as ``python -m mcgnn.stages.evaluate <args.json>``
so that the worker processes are spawned from an ordinary script (see ``main``).
Qwen is either Modal's container (``system2_function_id``) or a server on the
same machine (``system2_address``, ``mcgnn.colab.system2_server``); both answer
with ``graphs.live.serve``.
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


def world_seed(eval_seed: int, event_key: str, index: int) -> int:
    """A trial's own Minecraft world (``EvalConfig.vary_worlds``): the same for every policy.

    Hashed like ``trial_seed`` but separately, so the world and the trial's
    other draws do not share a number. Below 2**63, a Minecraft seed (Java long).
    """
    digest = hashlib.sha256(f"world:{eval_seed}:{event_key}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def _trials(cfg: EvalConfig, video_dir: Path, frames_dir: Path | None = None) -> list[worker.Trial]:
    """Every trial to run, interleaving tasks so a cut-short run covers all of them.

    With ``frames_dir``, every trial keeps its decision-step frames there.
    """
    trials: list[worker.Trial] = []
    for index in cfg.trial_indices or range(cfg.trials):
        for event_key in cfg.tasks:
            name = event_key.replace(":", "-")
            recorded = index < cfg.videos_per_task or bool(cfg.trial_indices)
            video = video_dir / f"{name}-{index:02d}.mp4" if recorded else None
            trials.append(
                worker.Trial(
                    event_key=event_key,
                    index=index,
                    seed=trial_seed(cfg.seed, event_key, index),
                    max_steps=cfg.max_steps_override or TASKS[event_key].max_steps,
                    video_path=str(video) if video else None,
                    world_seed=world_seed(cfg.seed, event_key, index) if cfg.vary_worlds else None,
                    frames_path=str(frames_dir / f"{name}-{index:02d}.npz") if frames_dir else None,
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


class _Lockstep:
    """Which slots' frames to act on now, so that the slots' System 2 ticks coincide (E5).

    Qwen answers the slots at a tick in one batch, so every slot should reach
    its ticks (steps ``0, period, …``) in the same round. A slot already
    stepping is acted on only together with every other stepping slot; a
    slot starting a trial waits (its simulator paused, its first frame held)
    until the round count is a multiple of ``period``, at most ``period - 1``
    rounds. Nothing about any one episode changes: only when it is stepped.
    """

    def __init__(self, period: int):
        """Nothing stepping yet."""
        self.period = period
        self.stepping: set[int] = set()
        self.rounds = 0

    def stop(self, slot: int) -> None:
        """The slot's trial ended (or its worker was replaced)."""
        self.stepping.discard(slot)

    def ready(self, pending: dict[int, Any]) -> list[int]:
        """The slots to act on this round (empty: wait for more frames)."""
        if any(s not in pending for s in self.stepping):
            return []  # a stepping slot's simulator is still stepping
        new = [s for s in pending if s not in self.stepping]
        if not self.stepping:
            self.rounds = 0  # nothing to align with: start the phase afresh
        if self.rounds % self.period == 0:
            self.stepping.update(new)
        chosen = sorted(self.stepping)
        if chosen:
            self.rounds += 1
        return chosen


# ``system2_settings`` of an evaluation whose policy reads no Qwen node (the ``none`` view,
# the proposal's experiment 1): Qwen is never started, and no Qwen cost is added.
NO_QWEN = {"model": None, "reason": "the policy reads no Qwen node (graphs.views: none)"}


def uses_qwen(system2_settings: dict[str, Any] | None) -> bool:
    """Whether an evaluation with these settings calls Qwen (not ``NO_QWEN``)."""
    return system2_settings is not None and system2_settings.get("model") is not None


def key_inputs(
    cfg: EvalConfig,
    simulator: dict[str, Any],
    system2_settings: dict[str, Any] | None = None,
    graphs_key: str = "",
) -> dict[str, Any]:
    """What an evaluation's cache key hashes, besides the stage code and the trained policy.

    The config and the simulator (``run_environment.simulator_fingerprint``);
    with Qwen's graphs, also what decides Qwen's answers (``system2_settings``:
    model, revision, decoding, graph code, and where it ran) and the graph
    table the text vectors come from. Shared by Modal and Colab, so the same
    inputs on either give the same key.
    """
    inputs: dict[str, Any] = {"config": cfg, "simulator": simulator}
    if cfg.system2_prompt == "graph":
        if not (system2_settings and graphs_key):
            raise ValueError("Qwen's graphs need the System 2 settings and the graph table")
        inputs |= {"system2": system2_settings, "graphs": graphs_key}
    return inputs


def _finished_trials(result_dir: Path) -> list[worker.TrialResult]:
    """Trials an earlier, cut-short attempt finished (``results.jsonl``), for ``resume``.

    Trials are independent (each has its own seed and world), so a resumed run
    scores the same trials as one that ran straight through. A trial is
    counted once even if a line was written twice.
    """
    path = result_dir / "results.jsonl"
    if not path.exists():
        return []
    done: dict[tuple[str, int], worker.TrialResult] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            result = worker.TrialResult(**json.loads(line))
            done[(result.event_key, result.index)] = result
    return list(done.values())


def _live_graphs(
    cfg: EvalConfig, service: Any | None, graphs_dir: Path, device: torch.device
) -> Any:
    """E5's ``LiveGraphs``: Qwen's tick through ``service``, text vectors from training.

    ``service`` may be None only for the ``none`` view (experiment 1), whose
    policy reads no Qwen node: its ticks are answered by ``live.no_qwen``.
    """
    import numpy as np

    from mcgnn.evaluation.live_graphs import LiveGraphs
    from mcgnn.graphs import live
    from mcgnn.graphs.tensors import GraphTable
    from mcgnn.graphs.views import is_json
    from mcgnn.text_embedding import DIM as TEXT_DIM
    from mcgnn.text_embedding import Embedder, TextVectors

    def ask_qwen(inputs: list[live.TickInput]) -> list[Any]:
        return live.decode_answers(service(live.encode_inputs(inputs)))

    # The view of Qwen's graphs the policy was trained on (``PolicyConfig.graph_view``); the
    # training table of that view seeds the text vectors (a phrase of the "phrases" view
    # gets exactly its trained vector; an unseen one is embedded the same way).
    table = GraphTable.load(graphs_dir / "graphs.npz")
    if table.view == "none":
        answer = live.no_qwen
    elif service is None:
        raise ValueError(f"the {table.view!r} view needs Qwen, and no System 2 service was given")
    else:
        answer = ask_qwen
    if is_json(table.view):
        # A JSON view's tokens get their vectors over each live document, as training's
        # were computed (graphs.json_vectors): the same model and recipe, loaded once. Its
        # table has no text vectors (texts.npy is empty).
        vectors = TextVectors([], np.zeros((0, TEXT_DIM), dtype=np.float16))
        token_states = Embedder().token_states
    else:
        vectors = TextVectors(table.texts, np.load(graphs_dir / "texts.npy"))
        token_states = None
    return LiveGraphs(
        answer, vectors, cfg.system2_period_steps, device, cfg.system2_history_ticks,
        view=table.view, token_states=token_states, structure=table.structure,
    )  # fmt: skip


def run(
    cfg: EvalConfig,
    policy_path: Path,
    encoder_name: str,
    ticks_per_step: int,
    result_dir: Path,
    device: torch.device,
    hf_dir: str | None = None,
    system2_service: Any | None = None,
    graphs_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate the policy at ``policy_path``; return the summary for the run record.

    ``hf_dir`` holds cached model snapshots (System 2 weights), if any.
    ``system2_service`` and ``graphs_dir``: E5's Qwen and training text
    vectors (module docstring), needed when ``cfg.system2_prompt`` is "graph".
    ``resume``: keep the trials an earlier attempt in ``result_dir`` finished
    and run only the rest (``_finished_trials``; the Colab runner, whose
    session can end mid-run). Off by default: a Modal attempt starts afresh.
    """
    unknown = [t for t in cfg.tasks if t not in TASKS]
    if unknown:
        raise KeyError(f"no task spec for {unknown}; known: {sorted(TASKS)}")
    video_dir = result_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = result_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Each Minecraft launch starts a MineStudio thread that drains the game's
    # stdout into <logdir>/logs/. It creates that directory without exist_ok,
    # so when two workers launch at once one thread dies, and that game blocks
    # once its stdout pipe fills. Creating the directory first, before any
    # worker exists, removes the race; workers inherit the variable.
    log_dir = result_dir / "minecraft"
    (log_dir / "logs").mkdir(parents=True, exist_ok=True)
    os.environ["MALMO_MINECRAFT_OUTPUT_LOGDIR"] = str(log_dir)
    pointer = None
    live_graphs = None
    if cfg.system2_prompt == "graph":
        if graphs_dir is None:
            raise ValueError("Qwen's graphs need the graph table")
        live_graphs = _live_graphs(cfg, system2_service, graphs_dir, device)  # checks the service
    elif cfg.system2 is not None:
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
        live=live_graphs,
    )
    lockstep = _Lockstep(cfg.system2_period_steps) if live_graphs is not None else None
    graph_logs = (result_dir / "graphs.jsonl").open("a") if live_graphs is not None else None
    instruction_logs = (result_dir / "instructions.jsonl").open("a")
    step_logs = (result_dir / "steps.jsonl").open("a")
    world_logs = (result_dir / "world.jsonl").open("a")  # the simulator's report, per trial

    queue = list(_trials(cfg, video_dir, frames_dir))
    results: list[worker.TrialResult] = _finished_trials(result_dir) if resume else []
    if results:
        done = {(r.event_key, r.index) for r in results}
        queue = [t for t in queue if (t.event_key, t.index) not in done]
        print("RESUMED", len(results), "trials finished earlier,", len(queue), "to run", flush=True)
    # Frames received and not yet answered: slot -> (frame, menu open). Without
    # lockstep, every round answers all of them.
    pending: dict[int, tuple[npt.NDArray[np.uint8], bool]] = {}
    retried: set[tuple[str, int]] = set()
    # Each finished trial, as it lands; appended to when resuming.
    stream = (result_dir / "results.jsonl").open("a" if resume else "w")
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
        if lockstep is not None:
            lockstep.stop(slot)
            pending.pop(slot, None)
        state = agent.slots.get(slot)
        if graph_logs is not None and live_graphs is not None and slot in live_graphs.episodes:
            trial = {"event_key": result.event_key, "index": result.index,
                     "error": bool(result.error)}  # fmt: skip
            ticks = live_graphs.episodes[slot].rows
            graph_logs.write(json.dumps(trial | {"ticks": ticks}) + "\n")
            graph_logs.flush()
            steps = state.step_log if state else []
            step_logs.write(json.dumps(trial | {"steps": steps}) + "\n")
            step_logs.flush()
        if state is not None and state.instruction_log:  # E4-min: what System 2 said, per tick
            record = {"event_key": result.event_key, "index": result.index,
                      "error": bool(result.error), "ticks": state.instruction_log}  # fmt: skip
            instruction_logs.write(json.dumps(record) + "\n")
            instruction_logs.flush()
            record = {"event_key": result.event_key, "index": result.index,
                      "error": bool(result.error), "steps": state.step_log}  # fmt: skip
            step_logs.write(json.dumps(record) + "\n")
            step_logs.flush()
        if result.world is not None:
            record = {"event_key": result.event_key, "index": result.index,
                      "error": bool(result.error), "world": result.world}  # fmt: skip
            world_logs.write(json.dumps(record) + "\n")
            world_logs.flush()
        if result.error and key not in retried:  # one retry of a crashed trial
            retried.add(key)
            queue.insert(0, running[slot])
            print("RETRY", key, result.error.strip().splitlines()[-1], flush=True)
        else:
            results.append(result)
            outcome = {k: v for k, v in asdict(result).items() if k != "world"}  # world.jsonl
            stream.write(json.dumps(outcome) + "\n")
            stream.flush()
            print("TRIAL", json.dumps(outcome | {"start_inventory": None}), flush=True)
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
        waiting = [conns[s] for s in running if s not in pending]
        ready = wait(waiting, timeout=30) if waiting else []
        now = time.time()
        for slot in list(running):
            if slot in pending:  # its simulator waits for our answer, not hung
                last_heard[slot] = now
                continue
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
                pending[slot] = payload
            else:
                finish(slot, payload)
                assign(slot)
        chosen = sorted(pending) if lockstep is None else lockstep.ready(pending)
        if chosen:
            batch = {s: pending.pop(s) for s in chosen}
            frames = {s: frame for s, (frame, _) in batch.items()}
            menus = {s: menu for s, (_, menu) in batch.items()}
            for slot, actions in agent.act(frames, menus).items():
                try:
                    conns[slot].send(actions)
                except (BrokenPipeError, ConnectionResetError):  # died after its frame
                    replace_worker(slot, f"worker exit code {procs[slot].exitcode}")
    stream.close()
    if graph_logs is not None:
        graph_logs.close()
    instruction_logs.close()
    step_logs.close()
    world_logs.close()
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
            "trials": [{k: v for k, v in asdict(r).items() if k != "world"} for r in mine],
        }
    summary = {
        "per_task": per_task,
        "eval_seconds": round(time.time() - started, 1),
        "system2_calls": agent.pointer_calls,
        "system2_seconds": round(agent.pointer_seconds, 1),
        "retried": sorted(f"{e}#{i}" for e, i in retried),
    }
    if live_graphs is not None:  # E5: Qwen's container time (its cost), new texts embedded
        summary["system2_container_seconds"] = getattr(system2_service, "container_seconds", None)
        summary["texts_embedded"] = live_graphs.vectors.embedded
        summary["system2_tick_errors"] = live_graphs.tick_errors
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
        **{
            k: summary[k]
            for k in ("system2_container_seconds", "texts_embedded", "system2_tick_errors")
            if k in summary
        },
    }


def _remote_system2(function_id: str) -> Any:
    """Qwen's tick in its own Modal container, checked to run this code's prompts and parser.

    The function (``modal_e5.system2_tick``) belongs to the running app that
    launched this evaluation, so it is found by its ID. The first call, with
    no episodes, starts Qwen's container while the games launch, and returns
    the fingerprint of the graph code there (``graphs.live.code_fingerprint``),
    which must match this side's: the same prompts, parser and assembly.
    """
    import modal

    from mcgnn.graphs.live import code_fingerprint

    return _RemoteSystem2(modal.Function.from_id(function_id), code_fingerprint())


class _RemoteSystem2:
    """Calls into Qwen's container; remembers how long that container has been up (its cost)."""

    def __init__(self, function: Any, code: str):
        """Start Qwen's container and check its graph code (``_remote_system2``)."""
        self.function = function
        self.container_seconds = 0.0
        reply = function.remote([])
        if reply["code"] != code:
            raise RuntimeError(f"System 2 runs other graph code ({reply['code']} != {code})")
        self.container_seconds = float(reply["container_seconds"])

    def __call__(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """One tick's answers (``graphs.live.serve``)."""
        reply = self.function.remote(data)
        self.container_seconds = float(reply["container_seconds"])
        return reply["answers"]


def _local_system2(address: str, authkey_path: str) -> Any:
    """Qwen's tick from a server on this machine (``mcgnn.colab.system2_server``).

    Checked to run this code's prompts and parser, as ``_remote_system2``
    checks Modal's. ``authkey_path``: the file holding the server's key.
    """
    from mcgnn.graphs.live import code_fingerprint

    host, port = address.rsplit(":", 1)
    return _LocalSystem2((host, int(port)), Path(authkey_path).read_bytes(), code_fingerprint())


class _LocalSystem2:
    """Calls into the local Qwen server; the same replies as ``_RemoteSystem2``'s."""

    def __init__(self, address: tuple[str, int], authkey: bytes, code: str):
        """Connect and check the server's graph code (``_local_system2``)."""
        from multiprocessing.connection import Client

        self.connection = Client(address, authkey=authkey)
        self.container_seconds = 0.0
        reply = self._call([])
        if reply["code"] != code:
            raise RuntimeError(f"System 2 runs other graph code ({reply['code']} != {code})")

    def _call(self, data: list[dict[str, Any]]) -> dict[str, Any]:
        self.connection.send(data)
        reply = self.connection.recv()
        if "error" in reply:  # the server's traceback, so the run fails here with it
            raise RuntimeError(f"System 2 server failed:\n{reply['error']}")
        self.container_seconds = float(reply["container_seconds"])
        return reply

    def __call__(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """One tick's answers (``graphs.live.serve``)."""
        return self._call(data)["answers"]


def main() -> None:
    """Script entry point: ``python -m mcgnn.stages.evaluate <args.json>``.

    The arguments file holds ``config`` (EvalConfig fields), ``policy_path``,
    ``encoder``, ``ticks_per_step``, ``result_dir`` and ``device``; for E5,
    Qwen's ``system2_function_id`` (Modal) or ``system2_address`` and
    ``system2_authkey`` (a local server), ``graphs_dir``, and ``resume``. The
    summary is written to ``<result_dir>/summary.json``. Running as a script
    (not inside the Modal function's own process) gives the spawned workers
    an ordinary ``__main__`` to re-import.
    """
    args = json.loads(Path(sys.argv[1]).read_text())
    config = args["config"]
    tuples = {k: tuple(config[k]) for k in ("tasks", "trial_indices") if k in config}
    cfg = replace(EvalConfig(), **{**config, **tuples})
    result_dir = Path(args["result_dir"])
    service = None
    if args.get("system2_function_id"):  # E5: Qwen in its own container (module docstring)
        service = _remote_system2(args["system2_function_id"])
    elif args.get("system2_address"):  # E5 on Colab: Qwen in a server on this machine
        service = _local_system2(args["system2_address"], args["system2_authkey"])
    summary = run(
        cfg,
        Path(args["policy_path"]),
        args["encoder"],
        int(args["ticks_per_step"]),
        result_dir,
        torch.device(args["device"]),
        args.get("hf_dir"),
        system2_service=service,
        graphs_dir=Path(args["graphs_dir"]) if args.get("graphs_dir") else None,
        resume=bool(args.get("resume", False)),
    )
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
