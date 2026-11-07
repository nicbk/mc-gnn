"""One evaluation trial: a policy decides, the executor clicks, the game says whether it crafted.

A **policy** has ``start(task_text)`` and ``decide(frame, cursor) -> (source,
target)``: it sees the decision frame (``(360, 640, 3)`` uint8) and where the
executor left the cursor (needed for the held crop), and returns a move edge
or ``(STOP, STOP)``. A trial ends at stop, at success (the game's
``craft_item`` reward for the recipe), after ``MAX_DECISIONS`` (the oracle needs
at most 11), or **stuck**: the policy repeats its last decision and no slot has
changed since, so nothing can change any more (a deterministic policy would
repeat it to the end; seen in the first local runs, 2026-11-07).

**Videos** (``video``): every tick, captioned with the run, the recipe and the
current decision, an arrow from the decision's source slot to its target, and
the outcome held for a second at the end (``_Writer``).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mcgnn.crafting.executor import PARK, Executor
from mcgnn.crafting.layout import CENTRES, GRID, HELD_NODE, INVENTORY, OUTPUT, ROLES, crops
from mcgnn.crafting.parse import STOP
from mcgnn.crafting.recipes import task_text

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mcgnn.crafting.task import Layout, Session

MAX_DECISIONS = 14


class Policy(Protocol):
    """What a trial drives: it is told the task, then decides moves from frames."""

    def start(self, task_text: str) -> None:
        """Begin a trial with the task text."""

    def decide(self, frame: np.ndarray, cursor: tuple[float, float]) -> tuple[int, int]:
        """``(source, target)`` for ``frame`` ``(360, 640, 3)`` uint8 and the cursor ``(x, y)`` px.

        ``-1, -1`` is stop.
        """


@dataclass
class TrialResult:
    """One trial's outcome: decisions, ticks used, wall seconds and why it ended."""

    recipe: str
    seed: int
    success: bool
    decisions: list[tuple[int, int]]
    ticks: int
    seconds: float
    stopped: bool  # the policy chose stop
    stuck: bool = False  # it repeated a decision with nothing changed (module docstring)


def run_trial(
    policy: Policy,
    layout: Layout,
    session: Session,
    video: Path | None = None,
    label: str = "",
    prefix: Sequence[tuple[int, int]] = (),
) -> TrialResult:
    """Run ``policy`` on ``layout`` in ``session``'s simulator; optionally write a captioned MP4.

    ``prefix``: decisions the executor makes first, before the policy's first decision (C14's
    shifted start, ``oracle.shifted_prefix``); they are captioned "set-up" and are not the
    policy's.
    """
    t0 = time.time()
    sim, obs, _ = session.start(layout)
    writer = _Writer(video, f"{label}  {layout.recipe.replace('_', ' ')}") if video else None
    executor = Executor()
    decisions: list[tuple[int, int]] = []
    success, ticks, stopped, stuck = False, 0, False, False
    last_state = None
    try:
        policy.start(task_text(layout.recipe))
        if writer:
            writer.add(obs["image"])
        for action in executor.park(sim.noop_action()):  # the first frame, cursor parked
            obs, _, _, _, _ = sim.step(action)
            ticks += 1
            if writer:
                writer.add(obs["image"])
        for source, target in prefix:
            if writer:
                writer.decision = (0, source, target)
            for action in executor.ticks(source, target, sim.noop_action()):
                obs, _, _, _, _ = sim.step(action)
                ticks += 1
                if writer:
                    writer.add(obs["image"])
        while len(decisions) < MAX_DECISIONS and not success:
            state = crops(obs["image"]).tobytes()
            source, target = policy.decide(obs["image"], executor.cursor)
            decision = (int(source), int(target))
            if decisions and decision == decisions[-1] and state == last_state:
                stuck = True
                break
            decisions.append(decision)
            last_state = state
            if source == STOP:
                stopped = True
                break
            if writer:
                writer.decision = (len(decisions), source, target)
            for action in executor.ticks(source, target, sim.noop_action()):
                obs, reward, _, _, _ = sim.step(action)
                ticks += 1
                if writer:
                    writer.add(obs["image"])
                if reward > 0:
                    success = True
    finally:
        if writer:
            outcome = "CRAFTED" if success else ("STUCK" if stuck else "NOT CRAFTED")
            writer.finish(obs["image"], outcome, success)
    return TrialResult(layout.recipe, layout.seed, success, decisions, ticks,
                       round(time.time() - t0, 1), stopped, stuck)  # fmt: skip


def as_dict(r: TrialResult) -> dict[str, Any]:
    """``r`` as a plain dict (for the JSON line)."""
    return asdict(r)


def slot_name(node: int) -> str:
    """A node's name for captions.

    One of ``grid r1c2``, ``output``, ``inv r0c4``, ``hotbar 3``, ``held``.
    """
    if node == HELD_NODE:
        return "held stack"
    role = ROLES[node]
    if role == GRID:
        return f"grid r{node // 3}c{node % 3}"
    if role == OUTPUT:
        return "output"
    if role == INVENTORY:
        return f"inv r{(node - 10) // 9}c{(node - 10) % 9}"
    return f"hotbar {node - 37}"


class _Writer:
    """An MP4 of every tick, captioned (module docstring)."""

    def __init__(self, path: Path, title: str):
        import av

        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("h264", rate=20)
        self.stream.width, self.stream.height, self.stream.pix_fmt = 640, 360, "yuv420p"
        self.title = title
        self.decision: tuple[int, int, int] | None = None

    def _draw(self, frame: np.ndarray, banner: str | None = None, ok: bool = False) -> np.ndarray:
        from PIL import Image, ImageDraw

        im = Image.fromarray(frame)
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 640, 30], fill=(0, 0, 0))
        draw.text((6, 3), self.title, fill=(255, 255, 255))
        if self.decision:
            k, s, t = self.decision
            what = "set-up" if k == 0 else f"decision {k}"
            draw.text((6, 16), f"{what}: {slot_name(s)} -> {slot_name(t)}", fill=(255, 220, 0))
            a = PARK if s == HELD_NODE else tuple(CENTRES[s])
            b = tuple(CENTRES[t])
            draw.line([a, b], fill=(255, 220, 0), width=2)
            draw.ellipse([b[0] - 9, b[1] - 9, b[0] + 9, b[1] + 9], outline=(255, 220, 0), width=2)
        if banner:
            colour = (40, 200, 60) if ok else (220, 50, 50)
            draw.rectangle([200, 300, 440, 340], fill=colour)
            draw.text((215, 313), banner, fill=(255, 255, 255))
        return np.asarray(im)

    def add(self, frame: np.ndarray) -> None:
        self._encode(self._draw(frame))

    def _encode(self, frame: np.ndarray) -> None:
        import av

        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def finish(self, frame: np.ndarray, outcome: str, ok: bool) -> None:
        """Hold the last frame for a second under the outcome, then close the file."""
        for _ in range(20):
            self._encode(self._draw(frame, outcome, ok))
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
