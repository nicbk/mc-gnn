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
import traceback
from pathlib import Path

from mcgnn.crafting.evaluate import as_dict, run_trial
from mcgnn.crafting.task import Session, layout_for

EVAL_SEED = 500_000


def main(args_path: Path) -> None:
    """Run the trials listed in the ``ARGS.json`` at ``args_path``.

    Appends one JSON line per trial to ``out/trials.jsonl``, skipping those already there.
    """
    args = json.loads(args_path.read_text())
    out = Path(args["out"])
    out.mkdir(parents=True, exist_ok=True)
    results = out / "trials.jsonl"
    done = set()
    if results.exists():
        done = {(r["recipe"], r["seed"]) for r in read_trials(results)}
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
                r, session = _attempt(actor, layout, session, video, args.get("label", ""))
                if r is None:  # the task could not be set up twice: not the policy's failure
                    f.write(
                        json.dumps({"recipe": recipe, "seed": layout.seed, "error": "setup"}) + "\n"
                    )
                    f.flush()
                    continue
                f.write(json.dumps(as_dict(r)) + "\n")
                f.flush()
                print(json.dumps({"recipe": recipe, "k": k, "success": r.success,
                                  "decisions": len(r.decisions),
                                  "seconds": r.seconds}), flush=True)  # fmt: skip
    session.close()


def read_trials(path: Path) -> list[dict]:
    """The trial records in ``path``, skipping a line cut short (a container killed mid-write)."""
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"skipping a damaged line in {path}", flush=True)
    return out


def _attempt(actor, layout, session: Session, video, label: str):
    """``(result or None, session)``: run a trial, retrying once on a fresh simulator.

    A trial can fail before the policy acts: after a fast reset's teleport the
    crafting table's GUI may never open (seen on Modal, 2026-11-07, after which the
    whole group stopped). Such a trial is retried once with a new simulator, and if
    it fails again it is recorded as a setup error (``"error": "setup"``), which the
    results leave out of success rates and count separately.
    """
    for attempt in range(2):
        try:
            return run_trial(actor, layout, session, video, label), session
        except Exception:
            traceback.print_exc()
            print(f"TRIAL SETUP FAILED ({layout.recipe}, seed {layout.seed}, "
                  f"attempt {attempt + 1})", flush=True)  # fmt: skip
            try:
                session.close()
            except Exception:
                traceback.print_exc()
            session = Session()
    return None, session


if __name__ == "__main__":
    main(Path(sys.argv[1]))
