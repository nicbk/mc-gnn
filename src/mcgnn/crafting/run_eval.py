"""Evaluate one trained run (or the oracle) on a list of recipes.

Run as ``python -m mcgnn.crafting.run_eval ARGS.json``.

``ARGS.json``: ``{"checkpoint": path or "oracle", "table": path, "out": dir,
"label": text, "segments": [{"group", "recipes", "trials", "condition", "videos"}]}``
(or, as before, one segment as top-level ``recipes``, ``trials``,
``videos_per_recipe``). A segment's condition is ``normal`` or ``shifted``
(``trial_setup``). Trial ``k`` of a recipe uses the same layout seed for every arm.
One JSON line per trial goes to ``out/<group>/trials.jsonl``; a trial already there
is skipped (a restarted run resumes). Needs a display (``xvfb-run``) and the
simulator's environment.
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
    """Run the trials listed in the ``ARGS.json`` at ``args_path`` (module docstring).

    Each segment appends one JSON line per trial to ``out/<group>/trials.jsonl``, skipping
    trials already there. One simulator serves every segment.
    """
    args = json.loads(args_path.read_text())
    out = Path(args["out"])
    segments = args.get("segments") or [
        {"group": "", "recipes": args["recipes"], "trials": args["trials"],
         "condition": "normal", "videos": args.get("videos_per_recipe", 1)}
    ]  # fmt: skip
    policy = None
    if args["checkpoint"] != "oracle":
        import torch

        from mcgnn.crafting.agent import LearnedPolicy
        from mcgnn.crafting.features import CropEncoder

        torch.set_num_threads(int(args.get("threads", 4)))
        policy = LearnedPolicy(Path(args["checkpoint"]), Path(args["table"]), CropEncoder("cpu"))
    session = Session()
    for seg in segments:
        session = _segment(seg, out / seg["group"], policy, session, args.get("label", ""))
    session.close()


SHIFT_SEED = 1_000  # shifted-start layouts: EVAL_SEED + SHIFT_SEED + k, apart from normal ones


def trial_setup(recipe: str, k: int, condition: str):
    """``(layout, transform, prefix)`` of trial ``k``; ``None`` if no shifted placement exists.

    ``normal``: the empty grid, layout seed ``EVAL_SEED + k``. ``shifted`` (C14): trial ``k``
    uses the recipe's ``k``-th non-identity placement (cycling) and starts with its first
    material item already there (``oracle.shifted_prefix``).
    """
    from mcgnn.crafting.oracle import shifted_prefix
    from mcgnn.crafting.recipes import IDENTITY, transforms

    if condition == "normal":
        return layout_for(recipe, EVAL_SEED + k), IDENTITY, []
    others = transforms(recipe)[1:]
    if not others:
        return None
    t = others[k % len(others)]
    layout = layout_for(recipe, EVAL_SEED + SHIFT_SEED + k)
    return layout, t, shifted_prefix(layout, t)


def _segment(seg: dict, out: Path, policy, session: Session, label: str) -> Session:
    """Run one segment's trials (``main``); returns the session (renewed after a failed setup)."""
    from mcgnn.crafting.oracle import Oracle

    out.mkdir(parents=True, exist_ok=True)
    results = out / "trials.jsonl"
    done = {(r["recipe"], r["seed"]) for r in read_trials(results)} if results.exists() else set()
    with results.open("a") as f:
        for recipe in seg["recipes"]:
            for k in range(seg["trials"]):
                setup = trial_setup(recipe, k, seg["condition"])
                if setup is None:
                    break
                layout, transform, prefix = setup
                if (recipe, layout.seed) in done:
                    continue
                if policy is None:
                    actor = Oracle(layout, transform, shifted=bool(prefix))
                else:
                    policy.log = []
                    actor = policy
                video = out / f"{recipe}_{k}.mp4" if k < seg.get("videos", 1) else None
                r, session = _attempt(actor, layout, session, video, label, prefix)
                if r is None:  # the task could not be set up twice: not the policy's failure
                    row = {"recipe": recipe, "seed": layout.seed, "error": "setup"}
                else:
                    row = as_dict(r) | {"condition": seg["condition"], "transform": transform,
                                        "prefix": prefix}  # fmt: skip
                f.write(json.dumps(row) + "\n")
                f.flush()
                if r is not None:
                    print(json.dumps({"group": seg["group"], "recipe": recipe, "k": k,
                                      "success": r.success, "decisions": len(r.decisions),
                                      "seconds": r.seconds}), flush=True)  # fmt: skip
    return session


def read_trials(path: Path) -> list[dict]:
    """The trial records in ``path``, skipping a line cut short (a container killed mid-write)."""
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"skipping a damaged line in {path}", flush=True)
    return out


def _attempt(actor, layout, session: Session, video, label: str, prefix=()):
    """``(result or None, session)``: run a trial, retrying once on a fresh simulator.

    A trial can fail before the policy acts: after a fast reset's teleport the
    crafting table's GUI may never open (seen on Modal, 2026-11-07, after which the
    whole group stopped). Such a trial is retried once with a new simulator, and if
    it fails again it is recorded as a setup error (``"error": "setup"``), which the
    results leave out of success rates and count separately.
    """
    for attempt in range(2):
        try:
            return run_trial(actor, layout, session, video, label, prefix), session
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
