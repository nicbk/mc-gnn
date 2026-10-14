"""Does the line answer format regress against JSON? Checks fixed before the paid run.

The user's protocol (2026-10-14; e5-spec.md, "Data and staged generation"): the
JSON format is the preserved baseline; the line format (``mcgnn.graphs.lines``)
replaces it only if a run on the same clips shows no regression. Both runs are
re-read with the current parser (``mcgnn.graphs.reparse``) and summarised by
``graph_annotate.summarise``; ``compare`` then applies every check below.

The checks and their tolerances were written by the agent on 2026-10-14,
before the line-format run, and await the user's review. Where a tolerance is
"noise", it is the difference between two JSON runs of the same 412 clips and
the same settings (stage 2 and the speed check: batches of 100 and of 412,
which vLLM computes slightly differently), floored so one run's luck cannot
make it zero (``noise_tolerances``; status.md, 2026-10-14).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.stages import graph_gate
from mcgnn.stages.graph_gate import CHANNELS

if TYPE_CHECKING:
    from collections.abc import Callable

Rows = list[dict[str, Any]]
Summary = dict[str, Any]

SIZE_TOLERANCE = 0.10  # graph sizes per tick: within 10% of the baseline, either way
TRACKING_DROP = 0.02  # footage commands following the game's record: at most 0.02 lower
VALIDITY_DROP = 0.02  # valid answers: at most 0.02 lower
NOISE_FLOOR = {"share": 0.02, "mean": 0.05}  # the least tolerance for routing and slots


@dataclass(frozen=True)
class Measure:
    """One compared quantity: its name, how to read it, and its kind of tolerance."""

    name: str
    read: Callable[[Rows, Summary], float]
    kind: str  # "size" (relative, both ways), "noise" (absolute, both ways), "drop" (one way)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _per_tick(part: str, what: str) -> Callable[[Rows, Summary], float]:
    return lambda rows, _: _mean([len(r[part][what]) for r in rows])


def _routing(name: str) -> Callable[[Rows, Summary], float]:
    return lambda _, s: s["routing"][name]


def _slots_per_tick(rows: Rows, summary: Summary) -> float:
    named = summary["slots_named"]
    return (named["menu"] + named["hotbar"]) / max(len(rows), 1)


def _channel(c: str) -> Callable[[Rows, Summary], float]:
    return lambda _, s: s["tracking"]["written"]["balanced_accuracy"][c]


MEASURES = (
    Measure("belief nodes per tick", _per_tick("belief", "nodes"), "size"),
    Measure("belief edges per tick", _per_tick("belief", "edges"), "size"),
    Measure("footage nodes per tick", _per_tick("written", "nodes"), "size"),
    Measure("footage edges per tick", _per_tick("written", "edges"), "size"),
    Measure("vision edges per tick", _routing("vision_mean"), "noise"),
    Measure("Qwen's action edges per tick", _routing("informs_mean"), "noise"),
    Measure("readout fallbacks per tick", _routing("readout_mean"), "noise"),
    Measure("slot links per tick", _routing("slots_mean"), "noise"),
    Measure("ticks with a vision edge", _routing("ticks_with_vision"), "noise"),
    Measure("slots named per tick", _slots_per_tick, "noise"),
    Measure("belief answers valid", lambda _, s: s["belief_valid"], "drop"),
    Measure("footage answers valid", lambda _, s: s["written_valid"], "drop"),
    *(Measure(f"footage follows {c}", _channel(c), "drop") for c in CHANNELS),
)


def measure(rows: Rows, summary: Summary) -> dict[str, float]:
    """Every ``MEASURES`` value of one run (its rows, re-read, and their summary)."""
    return {m.name: round(m.read(rows, summary), 4) for m in MEASURES}


def noise_tolerances(run_a: dict[str, float], run_b: dict[str, float]) -> dict[str, float]:
    """Per "noise" measure, the tolerance: the two baseline runs' difference, floored.

    Shares (``ticks with a vision edge``) take the share floor, per-tick means the mean floor.
    """
    out = {}
    for m in MEASURES:
        if m.kind == "noise":
            floor = NOISE_FLOOR["share" if m.name.startswith("ticks") else "mean"]
            out[m.name] = round(max(abs(run_a[m.name] - run_b[m.name]), floor), 4)
    return out


def compare(
    baseline: dict[str, float],
    candidate: dict[str, float],
    candidate_quality: Summary,
    noise: dict[str, float],
) -> dict[str, Any]:
    """Every check of the candidate against the baseline, and whether all pass.

    ``baseline``, ``candidate``: ``measure`` of each run; ``candidate_quality``:
    the candidate's summary (the gate reads it); ``noise``: ``noise_tolerances``.
    """
    checks: dict[str, Any] = {}
    for m in MEASURES:
        b, c = baseline[m.name], candidate[m.name]
        if m.kind == "size":
            low, high = b * (1 - SIZE_TOLERANCE), b * (1 + SIZE_TOLERANCE)
        elif m.kind == "noise":
            low, high = b - noise[m.name], b + noise[m.name]
        else:
            low, high = b - (VALIDITY_DROP if "valid" in m.name else TRACKING_DROP), np.inf
        checks[m.name] = {
            "baseline": b,
            "candidate": c,
            "allowed": [round(low, 4), None if high == np.inf else round(high, 4)],
            "passed": bool(low <= c <= high),
        }
    gate = graph_gate.check(candidate_quality)
    return {
        "passed": gate["passed"] and all(v["passed"] for v in checks.values()),
        "gate": gate,
        "checks": checks,
    }
