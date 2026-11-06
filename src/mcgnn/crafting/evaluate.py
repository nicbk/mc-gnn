"""One evaluation trial: a policy decides, the executor clicks, the game says whether it crafted.

A **policy** has ``start(task_text)`` and ``decide(frame, cursor) -> (source,
target)``: it sees the decision frame (``(360, 640, 3)`` uint8) and where the
executor left the cursor (needed for the held crop), and returns a move edge
or ``(STOP, STOP)``. A trial ends at stop, at success (the game's
``craft_item`` reward for the recipe), or after ``MAX_DECISIONS``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.crafting.executor import Executor
from mcgnn.crafting.parse import STOP
from mcgnn.crafting.recipes import task_text
from mcgnn.crafting.task import Layout, Session

if TYPE_CHECKING:
    from pathlib import Path

MAX_DECISIONS = 20


class Policy(Protocol):
    def start(self, task_text: str) -> None: ...
    def decide(self, frame: np.ndarray, cursor: tuple[float, float]) -> tuple[int, int]: ...


@dataclass
class TrialResult:
    recipe: str
    seed: int
    success: bool
    decisions: list[tuple[int, int]]
    ticks: int
    seconds: float
    stopped: bool  # the policy chose stop (rather than running out of decisions)


def run_trial(
    policy: Policy, layout: Layout, session: Session, video: Path | None = None
) -> TrialResult:
    """Run ``policy`` on ``layout`` in ``session``'s simulator; optionally write an MP4 of every tick."""
    t0 = time.time()
    sim, obs, _ = session.start(layout)
    writer = _Writer(video) if video else None
    executor = Executor()
    decisions: list[tuple[int, int]] = []
    success, ticks, stopped = False, 0, False
    try:
        policy.start(task_text(layout.recipe))
        if writer:
            writer.add(obs["image"])
        for action in executor.park(sim.noop_action()):  # the first frame, cursor parked
            obs, _, _, _, _ = sim.step(action)
            ticks += 1
            if writer:
                writer.add(obs["image"])
        while len(decisions) < MAX_DECISIONS and not success:
            source, target = policy.decide(obs["image"], executor.cursor)
            decisions.append((int(source), int(target)))
            if source == STOP:
                stopped = True
                break
            for action in executor.ticks(source, target, sim.noop_action()):
                obs, reward, _, _, _ = sim.step(action)
                ticks += 1
                if writer:
                    writer.add(obs["image"])
                if reward > 0:
                    success = True
    finally:
        if writer:
            writer.close()
    return TrialResult(layout.recipe, layout.seed, success, decisions, ticks,
                       round(time.time() - t0, 1), stopped)  # fmt: skip


def as_dict(r: TrialResult) -> dict[str, Any]:
    return asdict(r)


class _Writer:
    def __init__(self, path: Path):
        import av

        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("h264", rate=20)
        self.stream.width, self.stream.height, self.stream.pix_fmt = 640, 360, "yuv420p"

    def add(self, frame: np.ndarray) -> None:
        import av

        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
