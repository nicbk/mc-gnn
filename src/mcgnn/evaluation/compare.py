"""Compare evaluated arms on the same trials: success tables, paired tests, behaviour (E5).

The input is an evaluation's result directory, as ``stages.evaluate``
writes it and ``scripts/e5_compare.py`` fetches it:

- ``results.jsonl``: one ``worker.TrialResult`` per trial (task, index,
  success, steps in 20 Hz ticks);
- ``steps.jsonl``: per trial, every decision step's action (shares of the
  step's 4 ticks with ``attack``, ``forward``, ``inventory``) and the System 2
  tick it read (``qwen.tick``, a step index);
- ``graphs.jsonl``: per trial, every System 2 tick's graph (``belief``,
  ``written``, ``written_phrases``), keyed by its step index.

Arms are paired by (task, trial index): the evaluation seeds each trial's
world and sampling from (eval seed, task, index) alone
(``stages.evaluate.trial_seed`` and ``world_seed``), so the same index is the
same world in every arm, whichever tasks a run included. Methods and the
reasons for each measure: features/system2-graph/e5-results/methods.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcgnn.evaluation.stats import mcnemar_exact, wilson_interval

if TYPE_CHECKING:
    from pathlib import Path

TrialKey = tuple[str, int]  # (task name without its "kill_entity:" prefix, trial index)


@dataclass(frozen=True)
class Trial:
    """One finished trial: did it succeed, and after how many 20 Hz ticks."""

    task: str
    index: int
    success: bool
    steps: int  # ticks to success, or the episode budget

    def won(self, cap: int | None = None) -> bool:
        """Success within ``cap`` ticks (None: within the run's own budget)."""
        return self.success and (cap is None or self.steps <= cap)


def task_name(event_key: str) -> str:
    """``"kill_entity:sheep"`` -> ``"sheep"``."""
    return event_key.split(":")[-1]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_trials(result_dir: Path) -> dict[TrialKey, Trial]:
    """Every trial in ``results.jsonl``, by (task, index); a resumed trial keeps its last line."""
    trials = {}
    for r in _jsonl(result_dir / "results.jsonl"):
        t = Trial(task_name(r["event_key"]), int(r["index"]), bool(r["success"]), int(r["steps"]))
        trials[(t.task, t.index)] = t
    return trials


def load_per_trial(result_dir: Path, name: str, field: str) -> dict[TrialKey, list[dict[str, Any]]]:
    """Each trial's ``field`` in ``name`` (``steps`` of steps.jsonl, ``ticks`` of graphs.jsonl)."""
    return {
        (task_name(r["event_key"]), int(r["index"])): r[field] for r in _jsonl(result_dir / name)
    }


# ---------------------------------------------------------------------------------------------
# Successes and paired tests
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rate:
    """Successes of one arm on one task (or pooled), with its 95% Wilson interval."""

    successes: int
    trials: int

    @property
    def interval(self) -> tuple[float, float]:
        """The 95% Wilson interval of the success rate."""
        return wilson_interval(self.successes, self.trials)

    def __str__(self) -> str:
        """``"17/30 (0.39–0.73)"``: successes, trials and the interval."""
        lo, hi = self.interval
        return f"{self.successes}/{self.trials} ({lo:.2f}–{hi:.2f})"


def rate(trials: dict[TrialKey, Trial], tasks: tuple[str, ...], cap: int | None = None) -> Rate:
    """Successes over ``tasks`` (pooled when several), within ``cap`` ticks."""
    chosen = [t for (task, _), t in trials.items() if task in tasks]
    return Rate(sum(t.won(cap) for t in chosen), len(chosen))


@dataclass(frozen=True)
class Paired:
    """Two arms on the trials both ran: how many each alone won, and the exact McNemar p."""

    n: int
    both: int
    only_x: int
    only_y: int
    neither: int

    @property
    def p(self) -> float:
        """The two-sided exact McNemar p-value of the discordant counts."""
        return mcnemar_exact(self.only_x, self.only_y)


def paired(
    x: dict[TrialKey, Trial],
    y: dict[TrialKey, Trial],
    tasks: tuple[str, ...],
    cap: int | None = None,
) -> Paired:
    """Pair ``x`` and ``y`` by (task, index) over ``tasks``, leaving out trials one arm lacks."""
    keys = [k for k in x if k in y and k[0] in tasks]
    wx = {k: x[k].won(cap) for k in keys}
    wy = {k: y[k].won(cap) for k in keys}
    both = sum(wx[k] and wy[k] for k in keys)
    only_x = sum(wx[k] and not wy[k] for k in keys)
    only_y = sum(wy[k] and not wx[k] for k in keys)
    return Paired(len(keys), both, only_x, only_y, len(keys) - both - only_x - only_y)


def discordant(
    x: dict[TrialKey, Trial], y: dict[TrialKey, Trial], task: str, cap: int | None = None
) -> list[int]:
    """Trial indices of ``task`` that ``x`` won and ``y`` did not (the worlds to watch)."""
    return sorted(
        i
        for (t, i) in x
        if t == task and (t, i) in y and x[(t, i)].won(cap) and not y[(t, i)].won(cap)
    )


# ---------------------------------------------------------------------------------------------
# Behaviour, from the per-step log and Qwen's graphs
# ---------------------------------------------------------------------------------------------
def pressed_inventory(steps: list[dict[str, Any]]) -> bool:
    """Whether the policy pressed the inventory key on any tick of the trial.

    ``action["inventory"]`` is the share of the step's 4 ticks with the key
    down, so one tick reads 0.25: any value above 0 is a press. A press is
    not always a stuck trial (some close it again); the videos show which.
    """
    return any(s["action"].get("inventory", 0) > 0 for s in steps)


def commands_by_step(ticks: list[dict[str, Any]]) -> dict[int, str]:
    """Qwen's commands at each System 2 tick, as one string of phrases ("walk forward attack")."""
    return {t["step"]: " ".join(t.get("written_phrases") or []) for t in ticks}


def attack_split(
    steps: list[dict[str, Any]], ticks: list[dict[str, Any]]
) -> tuple[list[float], list[float]]:
    """The policy's attack share on steps whose Qwen command includes "attack", and on the rest.

    Each step reads the graph of the last System 2 tick (``qwen.tick``); a
    step before the first tick reads no command.
    """
    commands = commands_by_step(ticks)
    told, otherwise, current = [], [], ""
    for s in steps:
        tick = (s.get("qwen") or {}).get("tick")
        if tick is not None:
            current = commands.get(tick, current)
        bucket = told if "attack" in current.split() else otherwise
        bucket.append(s["action"].get("attack", 0.0))
    return told, otherwise


def target_on_screen(tick: dict[str, Any], target: str) -> bool | None:
    """Whether Qwen's belief graph links the target object from the screen (None: invalid graph).

    This is Qwen's report, not ground truth: Qwen can miss or invent a
    target. It is the same reporter in every arm, so arms are comparable.
    """
    if not tick.get("belief_valid"):
        return None
    belief = tick.get("belief") or {}
    ids = {
        n["id"]
        for n in belief.get("nodes", [])
        if n["type"] == "object" and target in n["text"].lower()
    }
    return any(e["from"] == "vision" and e["to"] in ids for e in belief.get("edges", []))


@dataclass(frozen=True)
class Behaviour:
    """One arm's behaviour measures over the trials of ``tasks``."""

    trials: int
    inventory_trials: int  # trials with any inventory press
    attack_when_told: float  # mean attack share on steps whose command includes "attack"
    attack_otherwise: float
    on_screen: dict[str, float]  # task -> mean share of ticks with the target on screen
    on_screen_failed: dict[
        str, float
    ]  # the same, over failed trials only (all run the full budget)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def behaviour(
    trials: dict[TrialKey, Trial],
    steps: dict[TrialKey, list[dict[str, Any]]],
    ticks: dict[TrialKey, list[dict[str, Any]]],
    tasks: tuple[str, ...],
) -> Behaviour:
    """The measures above for one arm.

    Successful trials end early, often with the target in front, which
    inflates their on-screen share; the failed-only figure removes that bias
    (every failed trial runs the whole budget).
    """
    keys = [k for k in trials if k[0] in tasks and k in steps]
    told, otherwise = [], []
    seen: dict[str, list[float]] = {t: [] for t in tasks}
    seen_failed: dict[str, list[float]] = {t: [] for t in tasks}
    for k in keys:
        a, b = attack_split(steps[k], ticks.get(k, []))
        told += a
        otherwise += b
        flags = [f for f in (target_on_screen(t, k[0]) for t in ticks.get(k, [])) if f is not None]
        if flags:
            share = sum(flags) / len(flags)
            seen[k[0]].append(share)
            if not trials[k].success:
                seen_failed[k[0]].append(share)
    return Behaviour(
        trials=len(keys),
        inventory_trials=sum(pressed_inventory(steps[k]) for k in keys),
        attack_when_told=_mean(told),
        attack_otherwise=_mean(otherwise),
        on_screen={t: _mean(v) for t, v in seen.items()},
        on_screen_failed={t: _mean(v) for t, v in seen_failed.items()},
    )
