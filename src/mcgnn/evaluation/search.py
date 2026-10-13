"""Where to look while System 2 does not see the target: a memory kept in code.

The Qwen arm of E4 (``Agent`` with ``instruction_source="qwen"``) gives a
camera instruction every System 2 tick. When Qwen sees the target, the
instruction centres it. When it does not, this module decides, and the
division of labour is deliberate:

- **Qwen decides what and whether:** is the target in the last frame, and
  if it just left, by which edge.
- **Code keeps where:** the bearing of the last confirmed sighting,
  dead-reckoned through the agent's own camera moves (the gated
  ``TargetSet``), and how far the agent has turned while searching. A
  language model cannot keep camera degrees, and it need not.

What went wrong before (E4-min, 30 trials, 2026-10-12): Qwen's note "the sheep
went out of view on the left" was repeated with no sheep in any recent
frame, and a fixed two-tick limit (``EXIT_TICKS``) then cut every turn
short, so the agent faced a wall turning left, stopping, and turning left
again (trial 0's video).

Rules, in order, at each System 2 tick while the target is not seen:

1. **A fresh exit:** Qwen names a left or right edge, and the target was
   seen within the last System 2 period (by Qwen, or by the confirmed
   track). A sweep starts toward that edge. An exit with no recent
   sighting is a stale note and is ignored (the caller clears the note).
2. **No sweep under way, and the last confirmed bearing** is out of the
   centre of the view: turn toward it (``instruction_of_bearing``, the
   training labels' bins); a left or right turn starts a sweep that way.
   Once a sweep is under way the bearing no longer steers: it dates from
   the last sighting, and an exit reported since is newer (an agent that
   turned past the bearing would otherwise be turned back against the
   exit).
3. **Keep sweeping** toward the sweep's side, until the agent has turned
   ``SWEEP_DEG`` toward it since the sweep began: the target moved after
   it was last seen, and continuing the same way covers the whole circle.
4. **Never seen in this episode:** sweep toward ``FIRST_SIDE``. The mob is
   spawned 3–10 blocks from the player (``mcgnn.evaluation.tasks``), but the
   player's facing after the teleport is not controlled.
5. Otherwise, or once a sweep has turned a full circle without a
   sighting, no instruction: the policy acts on its own.

Units: degrees, pitch then yaw; negative yaw is a left turn
(``mcgnn.targets.geometry``).
"""

from __future__ import annotations

from dataclasses import dataclass

from mcgnn.instructions import AHEAD, LEFT, NONE, RIGHT, instruction_of_bearing

SWEEP_DEG = 360.0  # a sweep ends after a full turn toward its side
FIRST_SIDE = "right"  # the direction of the first sweep when nothing was ever seen
_TURN = {"left": LEFT, "right": RIGHT}


@dataclass
class Search:
    """One episode's search state (see the module docstring)."""

    side: str | None = None  # "left" or "right": the current sweep's direction
    turned: float = 0.0  # degrees turned toward ``side`` since the sweep began
    last_seen_step: int | None = None  # decision step of the last confirmed sighting
    gave_up: bool = False  # a sweep ended without a sighting (until the next one)

    def seen(self, step: int) -> None:
        """The target is in view at ``step`` (Qwen's point, or the confirmed track)."""
        self.last_seen_step = step
        self.side, self.turned, self.gave_up = None, 0.0, False

    def moved(self, yaw: float) -> None:
        """The agent turned ``yaw`` degrees during the last step (negative: left)."""
        if self.side is not None:
            self.turned += yaw if self.side == "right" else -yaw

    def recent(self, step: int, period: int) -> bool:
        """Whether the target was seen within the last ``period`` steps."""
        return self.last_seen_step is not None and step - self.last_seen_step <= period

    def instruction(
        self,
        step: int,
        period: int,
        bearing: tuple[float, float] | None,
        exit_side: str | None,
    ) -> int:
        """The camera instruction for a tick at which the target is not seen.

        Args:
            step: the current decision step.
            period: steps per System 2 tick.
            bearing: the gated tracker's dead-reckoned (pitch, yaw) bearing of
                the last confirmed sighting, or None.
            exit_side: the edge Qwen says the target left by this tick, or None.

        Returns:
            A phrase index of ``mcgnn.instructions`` (``NONE`` when giving up).
        """
        if exit_side in _TURN and self.recent(step, period):
            self._start(exit_side)
            return _TURN[exit_side]
        if bearing is not None and self.side is None:
            towards = instruction_of_bearing(*bearing)
            if towards in (LEFT, RIGHT):
                self._start("left" if towards == LEFT else "right")
            if towards != AHEAD:
                return towards
        if self.last_seen_step is None and self.side is None and not self.gave_up:
            self._start(FIRST_SIDE)
        if self.side is not None:
            if self.turned < SWEEP_DEG:
                return _TURN[self.side]
            self.side, self.gave_up = None, True  # a full turn without a sighting
        return NONE

    def _start(self, side: str) -> None:
        if self.side != side:
            self.side, self.turned = side, 0.0
