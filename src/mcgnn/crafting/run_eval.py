"""Evaluate one trained run (or the oracle) on a list of recipes.

Run as ``python -m mcgnn.crafting.run_eval ARGS.json``.

``ARGS.json``: ``{"checkpoint": path or "oracle", "table": path, "recipes":
[...], "trials": n, "out": dir, "videos_per_recipe": k}``. Trial ``k`` of a
recipe uses layout seed ``EVAL_SEED + k`` (``task.layout_for``), the same for
every arm. One JSON line per trial goes to ``out/trials.jsonl``; a trial
already there is skipped (a restarted run resumes). Needs a display
(``xvfb-run``) and the simulator's environment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcgnn.crafting.evaluate import as_dict, run_trial
from mcgnn.crafting.task import Session, layout_for

EVAL_SEED = 500_000


def main(args_path: Path) -> None:
    args = json.loads(args_path.read_text())
    out = Path(args["out"])
    out.mkdir(parents=True, exist_ok=True)
    results = out / "trials.jsonl"
    done = set()
    if results.exists():
        done = {(r["recipe"], r["seed"]) for r in map(json.loads, results.read_text().splitlines())}
    policy = None
    if args["checkpoint"] != "oracle":
        import torch

        from mcgnn.crafting.agent import LearnedPolicy
        from mcgnn.crafting.features import CropEncoder

        torch.set_num_threads(int(args.get("threads", 4)))
        policy = LearnedPolicy(Path(args["checkpoint"]), Path(args["table"]), CropEncoder("cpu"))
    session = Session()
    with results.open("a") as f:
        for recipe in args["recipes"]:
            for k in range(args["trials"]):
                layout = layout_for(recipe, EVAL_SEED + k)
                if (recipe, layout.seed) in done:
                    continue
                if policy is None:
                    from mcgnn.crafting.oracle import Oracle

                    actor = Oracle(layout)
                else:
                    policy.log = []
                    actor = policy
                video = out / f"{recipe}_{k}.mp4" if k < args.get("videos_per_recipe", 1) else None
                r = run_trial(actor, layout, session, video, args.get("label", ""))
                f.write(json.dumps(as_dict(r)) + "\n")
                f.flush()
                print(json.dumps({"recipe": recipe, "k": k, "success": r.success,
                                  "decisions": len(r.decisions),
                                  "seconds": r.seconds}), flush=True)  # fmt: skip
    session.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
