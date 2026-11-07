"""v6's results table: success per arm and condition, with intervals over seeds and recipes (C15).

Reads ``<root>/<arm>_f<fold>_s<seed>/<group>/trials.jsonl`` (``modal volume get
mcgnn-data /crafting/eval/v6 <root>``). Groups: ``held`` and ``seen`` (empty grid),
``held_shift`` and ``seen_shift`` (shifted start, C14).

For ``seen`` and ``seen_shift`` each seed saw its own half of the seen recipes, so
there a seed's rate is its mean over its own recipes and only seeds are resampled.

The independent units are training runs and recipes, not trials: a run's trials of
one recipe are nearly copies of each other (v5: 56% of (run, recipe) cells were all
or nothing). So for each arm and group the rate is the mean over folds, then recipes,
then seeds of the per-(run, recipe) success rate. The 95% intervals come from a
bootstrap that resamples, within each fold, the arm's seeds and the recipes
(``BOOT`` draws). Differences between arms resample both arms' seeds independently
and the recipes jointly, since recipes and layouts are matched.

Writes ``<root>/results.json``.
Usage: ``python scripts/crafting_results_v6.py ROOT``.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from mcgnn.crafting.arms import ARMS
from mcgnn.crafting.run_eval import read_trials

GROUPS = ("held", "seen", "held_shift", "seen_shift")
BOOT = 2000
BASELINE = "gps_slot_ids"  # arm 2, the strongest non-graph arm of v5


def load(root: Path):
    """``{(arm, group): {fold: {seed: {recipe: rate}}}}`` and the setup-error count."""
    rates: dict = defaultdict(lambda: defaultdict(dict))
    errors = 0
    for path in sorted(root.glob("*_f*_s*/*/trials.jsonl")):
        run, group = path.parent.parent.name, path.parent.name
        arm, rest = run.rsplit("_f", 1)
        fold, seed = (int(x) for x in rest.split("_s"))
        by: dict = defaultdict(list)
        for r in read_trials(path):
            if "error" in r:
                errors += 1
                continue
            by[r["recipe"]].append(bool(r["success"]))
        rates[(arm, group)][fold][seed] = {k: float(np.mean(v)) for k, v in by.items()}
    return rates, errors


def _shared(seeds: dict) -> list[str]:
    """The recipes every seed of a fold was evaluated on (none for ``seen``: they alternate)."""
    return sorted(set.intersection(*(set(v) for v in seeds.values())))


def _fold_rate(seeds: dict, chosen_seeds, recipes) -> float:
    """A fold's rate: over shared recipes, or each seed's own recipes when none are shared."""
    if recipes:
        return float(np.mean([[seeds[s][r] for r in recipes] for s in chosen_seeds]))
    return float(np.mean([np.mean(list(seeds[s].values())) for s in chosen_seeds]))


def point(cell: dict) -> float:
    """Mean over folds, recipes and seeds."""
    return float(
        np.mean([_fold_rate(seeds, list(seeds), _shared(seeds)) for seeds in cell.values()])
    )


def draws(cells: list[dict], rng: np.random.Generator) -> np.ndarray:
    """``(BOOT, len(cells))``: each cell's resampled rate, recipes shared across the cells."""
    out = np.zeros((BOOT, len(cells)))
    folds = sorted(set.intersection(*(set(c) for c in cells)))
    for b in range(BOOT):
        per = np.zeros((len(folds), len(cells)))
        for i, f in enumerate(folds):
            recipes = sorted(set.intersection(*(set(v) for c in cells for v in c[f].values())))
            pick = list(rng.choice(recipes, len(recipes))) if recipes else []
            for j, c in enumerate(cells):
                seeds = list(c[f])
                chosen = rng.choice(seeds, len(seeds))
                per[i, j] = _fold_rate(c[f], chosen, pick)
        out[b] = per.mean(0)
    return out


def main(root: Path) -> None:
    """Print and write the table (module docstring)."""
    rates, errors = load(root)
    rng = np.random.default_rng(0)
    arms = [a for a in ARMS if any((a, g) in rates for g in GROUPS)]
    report: dict = {"setup_errors": errors, "arms": {}, f"vs_{BASELINE}": {}}
    for arm in arms:
        row = {}
        for g in GROUPS:
            if (arm, g) not in rates:
                continue
            c = rates[(arm, g)]
            d = draws([c], rng)[:, 0]
            n_runs = sum(len(s) for s in c.values())
            row[g] = {"rate": round(point(c), 3), "ci95": [round(float(x), 3) for x in
                      np.percentile(d, [2.5, 97.5])], "runs": n_runs}  # fmt: skip
        report["arms"][arm] = row
    for g in GROUPS:
        if (BASELINE, g) not in rates:
            continue
        for arm in arms:
            if arm == BASELINE or (arm, g) not in rates:
                continue
            d = draws([rates[(arm, g)], rates[(BASELINE, g)]], rng)
            diff = d[:, 0] - d[:, 1]
            report[f"vs_{BASELINE}"].setdefault(g, {})[arm] = {
                "diff": round(point(rates[(arm, g)]) - point(rates[(BASELINE, g)]), 3),
                "ci95": [round(float(x), 3) for x in np.percentile(diff, [2.5, 97.5])],
                "share_of_draws_above_0": round(float((diff > 0).mean()), 3),
            }
    (root / "results.json").write_text(json.dumps(report, indent=1))
    head = f"{'arm':17}" + "".join(f"{g:>24}" for g in GROUPS)
    print(head)
    for arm, row in report["arms"].items():
        cells = [f"{row[g]['rate']:.2f} [{row[g]['ci95'][0]:.2f},{row[g]['ci95'][1]:.2f}]"
                 if g in row else "-" for g in GROUPS]  # fmt: skip
        print(f"{arm:17}" + "".join(f"{c:>24}" for c in cells))
    summary = {f"vs_{BASELINE}": report[f"vs_{BASELINE}"], "setup_errors": errors}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
