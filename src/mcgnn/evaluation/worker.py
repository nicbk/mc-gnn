"""Simulator worker process: runs whole trials, asking the coordinator for actions.

Each worker is a separate process (MineStudio's simulator is not thread-safe,
and each one drives its own Minecraft JVM). Protocol over a ``Pipe``:

- coordinator -> worker: ``Trial`` to run one trial, or ``None`` to exit;
- worker -> coordinator: ``("obs", (frame, menu_open))`` at each decision
  step (the frame and the simulator's ``isGuiOpen``, which E5's System 2
  needs to letter menu slots), answered by a list of env actions (one per
  tick); then ``("done", TrialResult)``.

Besides the video, every trial keeps a lossless record (``_Recording``):

- the frame of every decision step, exactly as the coordinator received it
  (the input of the policy's encoder and of Qwen's calls), in
  ``frames_path`` (``.npz``, ``frames`` ``(S, 360, 640, 3)`` uint8, frame
  ``i`` read at decision step ``i``);
- what the simulator reported about the world at each decision step
  (``world_state``: position, view, health, the menu, and the game's
  cumulative statistics such as kills by mob, blocks mined and deaths),
  returned in ``TrialResult.world``.

Both cost no simulator time: they are read from what each step already
returns. They let a finished evaluation be analysed further (deaths, wrong
targets, the policy replayed on its exact inputs) without running it again.

A fresh simulator is built for every trial, as JARVIS-VLA's ``evaluate.py``
does (see ``mcgnn.evaluation.tasks``): its first reset is a hard reset at the
world seed's spawn point, and nothing carries over between trials (game
statistics, inventory, mobs, modified terrain).
"""

from __future__ import annotations

import random
import threading
import time
import traceback
import zipfile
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
    frames_path: str | None = None  # keep every decision step's frame here, losslessly (.npz)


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
    # The simulator's report at each decision step and at the end (``world_state``); the
    # coordinator writes it to world.jsonl, not results.jsonl.
    world: list[dict[str, Any]] | None = None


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


# The game's cumulative statistics that MineStudio's ``info`` carries (its observation spec,
# HumanSurvival), kept per decision step where non-zero: e.g. kill_entity {"cow": 1} is a
# cow killed in a sheep task; custom holds "deaths" and "damage_taken".
STAT_GROUPS = (
    "kill_entity", "mine_block", "damage_dealt", "custom", "pickup", "use_item", "craft_item",
    "break_item",
)  # fmt: skip


def _number(value: Any) -> float | None:
    """A plain float, or None for a missing or non-numeric value."""
    try:
        return round(float(np.asarray(value).reshape(-1)[0]), 3)
    except (TypeError, ValueError, IndexError):
        return None


def _nonzero(stats: Any) -> dict[str, float]:
    """A statistics group's non-zero entries (``{}`` if absent)."""
    if not isinstance(stats, dict):
        return {}
    out = {str(k): _number(v) for k, v in stats.items()}
    return {k: v for k, v in sorted(out.items()) if v}


def _jsonable(value: Any) -> Any:
    """``value`` with NumPy arrays and scalars as plain lists and numbers."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def world_state(info: dict[str, Any], tick: int) -> dict[str, Any]:
    """What the simulator reports about the world after ``tick`` ticks, JSON-ready.

    MineStudio's ``info`` always has ``player_pos`` (x, y, z, pitch, yaw) and
    ``isGuiOpen``. ``health``, ``food_level`` and ``mobs`` are there only when
    the game sends them, so each is kept when present (None or absent
    otherwise). ``mainhand`` is the held item's type.
    """
    pos = info.get("player_pos") or {}
    equipped = info.get("equipped_items") or {}
    mainhand = equipped.get("mainhand") if isinstance(equipped, dict) else None
    row: dict[str, Any] = {
        "tick": tick,
        "pos": [_number(pos.get(k)) for k in ("x", "y", "z")] if pos else None,
        "pitch": _number(pos.get("pitch")) if pos else None,
        "yaw": _number(pos.get("yaw")) if pos else None,
        "health": _number(info.get("health")),
        "food": _number(info.get("food_level")),
        "menu": bool(info.get("isGuiOpen", False)),
        "mainhand": str(mainhand.get("type")) if isinstance(mainhand, dict) else None,
    }
    for group in STAT_GROUPS:
        row[group] = _nonzero(info.get(group))
    if "mobs" in info:
        row["mobs"] = _jsonable(info["mobs"])
    return row


class _Recording:
    """One trial's lossless record beside its video (module docstring)."""

    def __init__(self, frames_path: str | None):
        """Keep frames only if ``frames_path`` is set; the world is always kept."""
        self.frames_path = frames_path
        self.frames: list[npt.NDArray[np.uint8]] = []
        self.world: list[dict[str, Any]] = []

    def step(self, frame: npt.NDArray[np.uint8], info: dict[str, Any], tick: int) -> None:
        """A decision step starts: its frame (the policy's input) and the world then."""
        if self.frames_path:
            self.frames.append(frame)  # a new array every step (the simulator's resize)
        self.world.append(world_state(info, tick))

    def end(self, info: dict[str, Any], tick: int) -> None:
        """The world after the trial's last tick."""
        self.world.append(world_state(info, tick))

    def save(self) -> None:
        """Write the frames (``frames`` ``(S, 360, 640, 3)`` uint8) as a losslessly compressed npz.

        Deflate at level 1: 1.5 s and 45 MB for a full 150-step trial, against
        3.4 s and 42 MB at NumPy's default level (measured 2026-11-03). Read
        back with ``np.load(path)["frames"]``.
        """
        if not (self.frames_path and self.frames):
            return
        with (
            zipfile.ZipFile(
                self.frames_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as archive,
            archive.open("frames.npy", "w", force_zip64=True) as f,
        ):
            np.lib.format.write_array(f, np.stack(self.frames))

    def save_in_background(self) -> threading.Thread:
        """Save on a thread, so the worker launches its next game meanwhile (no added wall time).

        A failed save is printed, never raised: the trial's result stands.
        """

        def save() -> None:
            try:
                self.save()
            except Exception:
                print("FRAMES NOT SAVED", self.frames_path, traceback.format_exc(), flush=True)

        thread = threading.Thread(target=save, name="save-frames")
        thread.start()
        return thread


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


def _run_trial(
    trial: Trial, conn: Connection, ticks_per_step: int, recording: _Recording
) -> TrialResult:
    """Run one trial; every decision step is a round trip to the coordinator.

    ``recording`` collects the trial's frames and world states as it runs; the
    caller saves it (``serve``).
    """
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
            recording.step(obs["image"], info, steps)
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
        recording.end(info, steps)
        return TrialResult(
            event_key=trial.event_key,
            index=trial.index,
            success=success,
            steps=steps,
            seconds=round(time.time() - started, 1),
            start_inventory=start_inventory,
            video_path=trial.video_path,
            world=recording.world,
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
    """Worker process entry point: run trials until told to stop.

    Each trial's frames are saved on a thread while the next trial's game
    launches (``_Recording.save_in_background``); the worker waits for every
    save before it exits.
    """
    saving: list[threading.Thread] = []
    while (trial := conn.recv()) is not None:
        recording = _Recording(trial.frames_path)
        try:
            result = _run_trial(trial, conn, ticks_per_step, recording)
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
        saving.append(recording.save_in_background())
        conn.send(("done", result))
    for thread in saving:
        thread.join()
