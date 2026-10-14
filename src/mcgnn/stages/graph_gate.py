"""The stage-2 gate: pass levels the full annotation (stage 3) refuses to start without.

AGENTS.md ("Spending money is a decision"): a stage that feeds a more
expensive one is gated in code on checks fixed in advance. Stage 2
(e5-plan.md) annotates about 400 clips stage 1 did not use; its summary
(``graph_annotate.summarise``) must reach every level below before stage 3
(about $11) may start.

The levels were set by the agent on 2026-10-13 from the stage-1 runs
(status.md), before stage 2 ran, and await the user's review. Each states
what the stage-1 runs showed. Measures that only describe (routing counts,
the rollout comparison, mobs on slots) are reported, not gated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

Quality = dict[str, Any]  # the summary's "quality" part (``graph_annotate.summarise``)


@dataclass(frozen=True)
class Level:
    """One pass level: a name, how to read its value from the summary, and its bound."""

    name: str
    read: Callable[[Quality], float]
    at_least: float | None = None
    at_most: float | None = None

    def passes(self, quality: Quality) -> tuple[bool, float]:
        """Whether the summary passes this level, and the value read."""
        value = float(self.read(quality))
        low_ok = self.at_least is None or value >= self.at_least
        high_ok = self.at_most is None or value <= self.at_most
        return low_ok and high_ok, value


CHANNELS = ("camera_x", "camera_y", "forward", "attack", "use", "jump", "inventory")


def _channel(name: str) -> Callable[[Quality], float]:
    return lambda q: q["tracking"]["written"]["balanced_accuracy"][name]


def _share(part: str, whole: str) -> Callable[[Quality], float]:
    return lambda q: q["format"][part] / max(q["format"][whole], 1)


def _vision(q: Quality) -> float:
    return q["routing"]["ticks_with_vision"]


# The bounds, with what the stage-1 runs showed (status.md, 2026-10-13):
# - belief answers valid: 0.957-0.974; footage answers valid: 0.991-1.0;
# - footage commands follow the game's record: 0.91-0.98 per channel in the last run;
# - recorded directions lost: 5 of 93 (5.4%) in the last run, 17% before the fix it catches;
# - belief edges lost: 0.6%; footage links lost: 9%; ticks with a vision edge: 0.955-0.99.
STAGE2_LEVELS = (
    Level("belief answers valid", lambda q: q["belief_valid"], at_least=0.95),
    Level("footage answers valid", lambda q: q["written_valid"], at_least=0.98),
    *(Level(f"footage follows {c}", _channel(c), at_least=0.85) for c in CHANNELS),
    Level(
        "recorded directions lost", _share("directions_lost", "directions_recorded"), at_most=0.08
    ),
    Level("belief edges lost", _share("edges_lost", "belief_edges"), at_most=0.02),
    Level("footage links lost", _share("footage_links_lost", "footage_links"), at_most=0.15),
    Level("ticks with a vision edge", _vision, at_least=0.9),
)


def check(quality: Quality, levels: tuple[Level, ...] = STAGE2_LEVELS) -> dict[str, Any]:
    """``{"passed": bool, "levels": {name: {"value", "passed", "bound"}}}`` for a summary."""
    out: dict[str, Any] = {}
    for level in levels:
        ok, value = level.passes(quality)
        bound = f">= {level.at_least}" if level.at_least is not None else f"<= {level.at_most}"
        out[level.name] = {"value": round(value, 3), "passed": ok, "bound": bound}
    return {"passed": all(v["passed"] for v in out.values()), "levels": out}


def check_stored(records: Path) -> dict[str, Any]:
    """``check`` on a stored annotation run, its answers re-read with the current parser.

    Stage 3's precondition (e5-plan.md): stage 2's record must pass before the
    full annotation starts. Re-reading the raw answers (``graphs.reparse``)
    judges the run by the parser stage 3 will use, not the one it ran with.
    """
    import json

    from mcgnn.graphs.reparse import reparse_row
    from mcgnn.stages.graph_annotate import summarise

    with records.open() as f:
        rows = [reparse_row(json.loads(line)) for line in f]
    return {"ticks": len(rows), **check(summarise(rows))}
