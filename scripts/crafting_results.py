"""The relational crafting experiment's results table, from the evaluations' trial records.

Reads ``<root>/<run>/<group>/trials.jsonl`` (``modal volume get mcgnn-data
/crafting/eval/<tag> <root>``), where a run is ``<arm>_s<seed>``, and prints:

- per arm, success on the held-out recipes and on the seen ones, pooled over
  training seeds, with Wilson 95% intervals, and per seed (spread);
- per arm and held-out recipe, successes over trials (pooled);
- exact McNemar tests between arms on matched trials (same recipe, layout
  seed and training seed), for the held-out recipes, the comparison the
  experiment is for (features/relational-crafting/index.md).

Writes the same as JSON to ``<root>/results.json``.
Usage: ``python scripts/crafting_results.py ROOT``.
"""

import json
import math
import sys
from itertools import combinations
from pathlib import Path

from mcgnn.crafting.arms import ARMS
from mcgnn.crafting.recipes import HELD_OUT
from mcgnn.crafting.run_eval import read_trials

SETUP_ERRORS: dict[str, int] = {}  # per run: trials whose task could not be set up


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval ``(low, high)`` for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 3), round(centre + half, 3))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(root: Path) -> dict[tuple[str, int], dict[tuple[str, int], bool]]:
    """``{(arm, training seed): {(recipe, layout seed): success}}``."""
    out: dict[tuple[str, int], dict[tuple[str, int], bool]] = {}
    for path in sorted(root.glob("*/*/trials.jsonl")):
        run = path.parent.parent.name
        if run == "oracle":
            arm, seed = "oracle", 0
        else:
            arm, s = run.rsplit("_s", 1)
            seed = int(s)
        trials = out.setdefault((arm, seed), {})
        for r in read_trials(path):
            if "error" in r:  # the task could not be set up (run_eval._attempt): not a trial
                SETUP_ERRORS[run] = SETUP_ERRORS.get(run, 0) + 1
                continue
            trials[(r["recipe"], r["seed"])] = bool(r["success"])
    return out


def main(root: Path) -> None:
    """Write ``root/results.json`` and print the table.

    The report has per-arm success, per-recipe held-out counts and McNemar tests between arms.
    """
    runs = load(root)
    arms = [a for a in (*ARMS, "oracle") if any(k[0] == a for k in runs)]
    report: dict = {"arms": {}, "held_out_by_recipe": {}, "mcnemar_held_out": {}}
    for arm in arms:
        seeds = sorted(s for a, s in runs if a == arm)
        row: dict = {"seeds": seeds}
        for name, held in (("held_out", True), ("seen", False)):
            k = n = 0
            per_seed = []
            for s in seeds:
                vals = [v for (r, _), v in runs[(arm, s)].items() if (r in HELD_OUT) == held]
                k, n = k + sum(vals), n + len(vals)
                per_seed.append(round(sum(vals) / len(vals), 3) if vals else None)
            row[name] = {"success": k, "trials": n, "rate": round(k / n, 3) if n else None,
                         "wilson95": wilson(k, n), "per_seed": per_seed}  # fmt: skip
        report["arms"][arm] = row
        # fmt: off
        report["held_out_by_recipe"][arm] = {
            recipe: f"{sum(v for s in seeds for (r, _), v in runs[(arm, s)].items() if r == recipe)}"  # noqa: E501
            f"/{sum(1 for s in seeds for (r, _) in runs[(arm, s)] if r == recipe)}"
            for recipe in HELD_OUT
        }
        # fmt: on
    for a, b in combinations([x for x in arms if x != "oracle"], 2):
        wins_a = wins_b = 0
        for s in {s for x, s in runs if x == a} & {s for x, s in runs if x == b}:
            ta, tb = runs[(a, s)], runs[(b, s)]
            for key in set(ta) & set(tb):
                if key[0] in HELD_OUT and ta[key] != tb[key]:
                    wins_a += ta[key]
                    wins_b += tb[key]
        report["mcnemar_held_out"][f"{a} vs {b}"] = {
            f"only_{a}": wins_a,
            f"only_{b}": wins_b,
            "p": round(mcnemar(wins_a, wins_b), 4),
        }
    report["setup_errors"] = SETUP_ERRORS
    (root / "results.json").write_text(json.dumps(report, indent=1))
    print(f"{'arm':14} {'held-out':>22} {'seen':>22}")
    for arm, row in report["arms"].items():
        h, s = row["held_out"], row["seen"]
        print(f"{arm:14} {h['success']:>4}/{h['trials']:<4} {h['rate']!s:>6} {h['wilson95']!s:>14}"
              f" {s['success']:>4}/{s['trials']:<4} {s['rate']!s:>6}")  # fmt: skip
    print(json.dumps({"held_out_by_recipe": report["held_out_by_recipe"],
                      "mcnemar_held_out": report["mcnemar_held_out"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]))
