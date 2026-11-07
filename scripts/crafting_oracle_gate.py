"""Gate 2 of the relational crafting experiment: the oracle through the executor and the task.

Runs ``TRIALS`` oracle trials of every recipe (``recipes.all_recipes``) in the local
simulator and writes one JSON line per trial. The gate passes when every recipe
crafts in at least 95% of its trials (features/relational-crafting/index.md).

Usage (with the simulator's environment): ``python scripts/crafting_oracle_gate.py OUT_DIR``.
"""

import json
import sys
from pathlib import Path

from mcgnn.crafting.evaluate import as_dict, run_trial
from mcgnn.crafting.oracle import Oracle
from mcgnn.crafting.recipes import all_recipes
from mcgnn.crafting.task import Session, layout_for

TRIALS = 5
ORACLE_SEEDS = 900_000  # disjoint from the policies' evaluation seeds


def main(out: Path) -> None:
    """Run ``TRIALS`` oracle trials of every recipe, resuming from ``out/oracle.jsonl``.

    Prints the recipes that craft in under 95% of their trials.
    """
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    results = out / "oracle.jsonl"
    if results.exists():
        done = {(r["recipe"], r["seed"]) for r in map(json.loads, results.open())}
    session = Session()
    with results.open("a") as f:
        for recipe in all_recipes():
            for k in range(TRIALS):
                layout = layout_for(recipe, ORACLE_SEEDS + k)
                if (recipe, layout.seed) in done:
                    continue
                video = out / f"{recipe}_{k}.mp4" if k == 0 else None
                r = run_trial(Oracle(layout), layout, session, video)
                f.write(json.dumps(as_dict(r)) + "\n")
                f.flush()
    session.close()
    rows = [json.loads(line) for line in results.open()]
    per = {}
    for r in rows:
        per.setdefault(r["recipe"], []).append(r["success"])
    failing = {k: f"{sum(v)}/{len(v)}" for k, v in per.items() if sum(v) < 0.95 * len(v)}
    print(json.dumps({"recipes": len(per), "trials": len(rows), "failing": failing}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
