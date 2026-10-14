"""Simulator worker process: runs whole trials, asking the coordinator for actions.

Each worker is a separate process (MineStudio's simulator is not thread-safe,
and each one drives its own Minecraft JVM). Protocol over a ``Pipe``:

- coordinator -> worker: ``Trial`` to run one trial, or ``None`` to exit;
- worker -> coordinator: ``("obs", (frame, menu_open))`` at each decision
  step (the frame and the simulator's ``isGuiOpen``, which E5's System 2
  needs to letter menu slots), answered by a list of env actions (one per
  tick); then ``("done", TrialResult)``.

A fresh simulator is built for every trial, as JARVIS-VLA's ``evaluate.py``
does (see ``mcgnn.evaluation.tasks``): its first reset is a hard reset at the
world seed's spawn point, and nothing carries over between trials (game
statistics, inventory, mobs, modified terrain).
"""

from __future__ import annotations

import random
import time
import traceback
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.evaluation.tasks import TASKS, TaskSpec

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    import numpy.typing as npt

OBS_SIZE = (640, 360)  # (width, height): JARVIS-VLA's origin_resolution, as in the training data
VIDEO_FPS = 20


@dataclass(frozen=True)
class Trial:
    """One trial to run: which task, its index, and its seed."""

    event_key: str
    index: int
    seed: int  # seeds Python's and NumPy's global generators in this worker
    max_steps: int  # tick budget: the task's published cap, except in free dry runs
    video_path: str | None  # write an MP4 of the trial here, if set
    world_seed: int | None = None  # this trial's own world; None: the task's fixed one


@dataclass(frozen=True)
class TrialResult:
    """Outcome of one trial; ``error`` is set (and ``success`` False) if it crashed."""

    event_key: str
    index: int
    success: bool
    steps: int  # ticks taken (success step, or the cap)
    seconds: float
    start_inventory: str  # for checking the setup, e.g. the sword or planks
    video_path: str | None
    error: str | None = None


def _make_sim(spec: TaskSpec, world_seed: int | None = None) -> Any:
    """Build the simulator and callbacks for ``spec`` as JARVIS-VLA's evaluate.py does."""
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import (
        CommandsCallback,
        FastResetCallback,
        InitInventoryCallback,
        RewardsCallback,
        SummonMobsCallback,
    )

    callbacks: list[Any] = [
        FastResetCallback(
            biomes=list(spec.biomes),
            random_tp_range=spec.random_tp_range,
            start_time=spec.start_time,
        ),
        RewardsCallback(
            [
                {
                    "event": spec.reward_event,
                    "max_reward_times": 1,
                    "reward": 1.0,
                    "objects": [spec.reward_object],
                    "identity": spec.event_key,
                }
            ]
        ),
        # MineStudio 1.1.6 names this argument distraction_level; JARVIS-VLA's
        # newer MineStudio calls it inventory_distraction_level ("zero" = [0]).
        InitInventoryCallback(
            [asdict(item) for item in spec.init_inventory], distraction_level=[0]
        ),
    ]
    # MineStudio 1.1.6's CommandsCallback fails on an empty list, so it is only
    # added when there are commands (an empty list is a no-op in JARVIS-VLA).
    if spec.commands:
        callbacks.append(CommandsCallback(list(spec.commands)))
    if spec.mobs:
        callbacks.append(SummonMobsCallback([asdict(mob) for mob in spec.mobs]))
    return MinecraftSim(
        action_type="env",
        seed=spec.world_seed if world_seed is None else world_seed,
        obs_size=OBS_SIZE,
        render_size=OBS_SIZE,
        preferred_spawn_biome=spec.preferred_spawn_biome,
        callbacks=callbacks,
    )


class _Video:
    """H.264 MP4 writer for 640x360 RGB frames (PyAV's bundled libx264).

    Baseline profile, with the index at the start of the file (``faststart``),
    so the videos play in browsers and chat viewers: the default High-profile
    file with its index at the end did not load there (2026-10-14).
    """

    def __init__(self, path: str):
        import av

        self.container = av.open(path, mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream(
            "libx264", rate=VIDEO_FPS, options={"profile": "baseline"}
        )
        self.stream.width, self.stream.height = OBS_SIZE
        self.stream.pix_fmt = "yuv420p"

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        import av

        image = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in self.stream.encode(image):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def _filled_slots(inventory: Any) -> str:
    """The non-empty inventory slots, e.g. ``{14: 'oak_planks x13'}``, as text."""
    if not isinstance(inventory, dict):
        return str(inventory)[:400]
    filled = {
        slot: f"{item.get('type')} x{item.get('quantity')}"
        for slot, item in inventory.items()
        if isinstance(item, dict) and item.get("type") not in (None, "none", "air")
    }
    return str(filled)


def _run_trial(trial: Trial, conn: Connection, ticks_per_step: int) -> TrialResult:
    """Run one trial; every decision step is a round trip to the coordinator."""
    spec = TASKS[trial.event_key]
    # The callbacks draw from the global generators (teleport, inventory
    # quantity) and from the simulator's own (mob offsets); seed both.
    random.seed(trial.seed)
    np.random.seed(trial.seed)  # noqa: NPY002 -- MineStudio draws from the legacy global
    started = time.time()
    sim = _make_sim(spec, trial.world_seed)
    video = _Video(trial.video_path) if trial.video_path else None
    try:
        sim.np_random = np.random.default_rng(trial.seed)
        obs, info = sim.reset()
        if spec.open_inventory:
            # JARVIS-VLA's CraftWorker takes one no-op step when it is built
            # (GUIWorker._get_state), then evaluate.py takes another
            # (_null_action(1)) before checking for an open menu.
            for _ in range(2):
                obs, _, _, _, info = sim.step(sim.noop_action())
            if not info.get("isGuiOpen", False):
                press = sim.noop_action()
                press["inventory"] = 1
                obs, _, _, _, info = sim.step(press)
        # Recorded once setup is done: at reset, info["inventory"] can lag the
        # game (the crafting planks were missing from it but on screen).
        start_inventory = _filled_slots(info.get("inventory", {}))
        success, steps = False, 0
        if video:
            video.write(obs["image"])
        while steps < trial.max_steps and not success:
            conn.send(("obs", (obs["image"], bool(info.get("isGuiOpen", False)))))
            actions: list[dict[str, Any]] = conn.recv()
            for action in actions[:ticks_per_step]:
                full = sim.noop_action()
                full.update(action)
                obs, reward, _, _, info = sim.step(full)
                steps += 1
                if video:
                    video.write(obs["image"])
                if reward > 0:
                    success = True
                    break
                if steps >= trial.max_steps:
                    break
        return TrialResult(
            event_key=trial.event_key,
            index=trial.index,
            success=success,
            steps=steps,
            seconds=round(time.time() - started, 1),
            start_inventory=start_inventory,
            video_path=trial.video_path,
        )
    finally:
        # A failure while shutting down must not turn a finished trial into an
        # error (and so a rerun): log it instead.
        for close in ([video.close] if video else []) + [sim.close]:
            try:
                close()
            except Exception:
                print(
                    "CLOSE FAILED", trial.event_key, trial.index, traceback.format_exc(), flush=True
                )


def serve(conn: Connection, ticks_per_step: int) -> None:
    """Worker process entry point: run trials until told to stop."""
    while (trial := conn.recv()) is not None:
        try:
            result = _run_trial(trial, conn, ticks_per_step)
        except Exception:  # report, do not kill the evaluation
            result = TrialResult(
                event_key=trial.event_key,
                index=trial.index,
                success=False,
                steps=0,
                seconds=0.0,
                start_inventory="",
                video_path=None,
                error=traceback.format_exc()[-2000:],
            )
        conn.send(("done", result))
