"""Report tables for the relational-crafting experiment (run tag v6), from the stored trials.

Inputs (both fetched from the Modal Volume with ``modal volume get``; nothing is recomputed
on Modal):

- ``EVAL``: ``outputs/crafting/eval/v6/<run>/<group>/trials.jsonl`` (``/crafting/eval/v6``);
- ``RUNS``: ``outputs/crafting/runs/v6/<run>/policy.json`` (``/crafting/runs/v6``), the training
  records.

What it computes:

1. Success per arm and condition, with the v6 bootstrap over seeds and recipes
   (``crafting_results_v6``, decision C15), for three trial subsets:
   - ``all``: every trial (the table in results-v6.md);
   - ``clean``: trials whose starting inventory has no distractor item;
   - ``distractor``: trials whose starting inventory has one or two distractor items.

   The subset of a trial is recomputed from its recipe and layout seed with the evaluation's
   own ``task.layout_for``. The subsets are a post-hoc analysis (2026-12-10), not decided
   before the runs.
2. Each arm's difference from the slot-identifier arm (``crafting_results_v6.BASELINE``) per
   condition and subset, with the same bootstrap.
3. Per held-out recipe: successes / trials pooled over seeds and folds.
4. How trials end: success, stop, stuck (a repeated decision with nothing changed), or the
   decision limit.
5. The oracle's successes, and each arm's training record (parameters, validation move
   accuracy, wall time, GPU).

Writes ``OUT/report.json`` and the LaTeX tables in ``TEX`` (see ``write_tex``).
Usage: ``python scripts/crafting_report.py``.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import crafting_results_v6 as v6

from mcgnn.crafting.arms import ARMS
from mcgnn.crafting.recipes import DISTRACTORS
from mcgnn.crafting.run_eval import read_trials
from mcgnn.crafting.task import layout_for
from mcgnn.evaluation.stats import wilson_interval

EVAL = Path("outputs/crafting/eval/v6")
RUNS = Path("outputs/crafting/runs/v6")
OUT = EVAL
TEX = Path("features/relational-crafting/report/latex")
GROUPS = v6.GROUPS  # held, seen (empty grid); held_shift, seen_shift (shifted start)
SUBSETS = ("all", "clean", "distractor")
BASELINE = v6.BASELINE

_layout_cache: dict[tuple[str, int], bool] = {}


def has_distractor(recipe: str, seed: int) -> bool:
    """Whether the trial's starting inventory holds a distractor (``task.layout_for``)."""
    key = (recipe, seed)
    if key not in _layout_cache:
        stacks = layout_for(recipe, seed).stacks.values()
        _layout_cache[key] = any(item in DISTRACTORS for item, _ in stacks)
    return _layout_cache[key]


def keep(trial: dict, subset: str) -> bool:
    """Whether ``trial`` belongs to ``subset`` (module docstring)."""
    if subset == "all":
        return True
    d = has_distractor(trial["recipe"], trial["seed"])
    return d if subset == "distractor" else not d


def load(subset: str):
    """``crafting_results_v6.load``, restricted to the trials of ``subset``."""
    rates: dict = defaultdict(lambda: defaultdict(dict))
    for path in sorted(EVAL.glob("*_f*_s*/*/trials.jsonl")):
        run, group = path.parent.parent.name, path.parent.name
        arm, rest = run.rsplit("_f", 1)
        fold, seed = (int(x) for x in rest.split("_s"))
        by: dict = defaultdict(list)
        for r in read_trials(path):
            if "error" not in r and keep(r, subset):
                by[r["recipe"]].append(bool(r["success"]))
        if by:
            rates[(arm, group)][fold][seed] = {k: float(np.mean(v)) for k, v in by.items()}
    return rates


def bootstrap_tables(rng: np.random.Generator) -> dict:
    """Rates and differences from the baseline, per subset, arm and condition."""
    out: dict = {}
    for subset in SUBSETS:
        rates = load(subset)
        arms = [a for a in ARMS if any((a, g) in rates for g in GROUPS)]
        rows: dict = {}
        diffs: dict = {}
        for arm in arms:
            for g in GROUPS:
                if (arm, g) not in rates:
                    continue
                c = rates[(arm, g)]
                d = v6.draws([c], rng)[:, 0]
                rows.setdefault(arm, {})[g] = {
                    "rate": round(v6.point(c), 3),
                    "ci95": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])],
                }
                if arm != BASELINE and (BASELINE, g) in rates:
                    dd = v6.draws([c, rates[(BASELINE, g)]], rng)
                    diff = dd[:, 0] - dd[:, 1]
                    diffs.setdefault(arm, {})[g] = {
                        "diff": round(v6.point(c) - v6.point(rates[(BASELINE, g)]), 3),
                        "ci95": [round(float(x), 3) for x in np.percentile(diff, [2.5, 97.5])],
                    }
        out[subset] = {"rates": rows, f"vs_{BASELINE}": diffs}
    return out


def trial_rows() -> list[dict]:
    """Every trial (oracle included) with its arm, fold, group and outcome."""
    rows = []
    for path in sorted(EVAL.glob("*/*/trials.jsonl")):
        run, group = path.parent.parent.name, path.parent.name
        if run.startswith("oracle"):
            arm, fold = "oracle", int(run.removeprefix("oracle_f"))
        else:
            arm, rest = run.rsplit("_f", 1)
            fold = int(rest.split("_s")[0])
        for r in read_trials(path):
            if "error" in r:
                continue
            rows.append({"arm": arm, "fold": fold, "group": group, "recipe": r["recipe"],
                         "success": bool(r["success"]), "stopped": bool(r["stopped"]),
                         "stuck": bool(r.get("stuck", False)),
                         "distractor": has_distractor(r["recipe"], r["seed"])})  # fmt: skip
    return rows


def per_recipe(rows: list[dict]) -> dict:
    """``{group: {recipe: {arm: [successes, trials]}}}`` for the held-out groups."""
    out: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        if r["group"] in ("held", "held_shift"):
            cell = out[r["group"]][r["recipe"]][r["arm"]]
            cell[0] += r["success"]
            cell[1] += 1
    return json.loads(json.dumps(out))


def endings(rows: list[dict]) -> dict:
    """``{arm: Counter of success / stopped / stuck / limit}`` over every trial."""
    out: dict = {}
    for arm in {r["arm"] for r in rows}:
        c: Counter = Counter()
        for r in rows:
            if r["arm"] != arm:
                continue
            c["trials"] += 1
            if r["success"]:
                c["success"] += 1
            elif r["stopped"]:
                c["stopped"] += 1
            elif r["stuck"]:
                c["stuck"] += 1
            else:
                c["limit"] += 1
        out[arm] = dict(c)
    return out


def training() -> dict:
    """Per arm: parameters, runs, validation move accuracy (mean, min, max), wall seconds, GPUs."""
    by: dict = defaultdict(list)
    for p in RUNS.glob("*/policy.json"):
        r = json.loads(p.read_text())
        by[r["arm"]].append(r)
    out = {}
    for arm, rs in by.items():
        acc = [r["val_move_acc"] for r in rs]
        out[arm] = {
            "runs": len(rs),
            "parameters": sorted({r["parameters"] for r in rs}),
            "val_move_acc": [round(float(np.mean(acc)), 3), round(min(acc), 3), round(max(acc), 3)],
            "wall_seconds_mean": round(float(np.mean([r["wall_seconds"] for r in rs]))),
            "gpus": sorted({r["gpu"] for r in rs}),
            "steps": sorted({r["steps"] for r in rs}),
            "batch": sorted({r["batch"] for r in rs}),
            "lr": sorted({r["lr"] for r in rs}),
            "code_version": sorted({r["code_version"] for r in rs}),
            "train_decisions_by_fold": {r["fold"]: r["train_decisions"] for r in rs},
            "val_decisions_by_fold": {r["fold"]: r["val_decisions"] for r in rs},
        }
    return out


# ---- LaTeX -------------------------------------------------------------------------------
ORDER = ["gps_plain", "gps_slot_ids", "json", "gps_gine", "tconv_cand", "gps_gine_offset",
         "gps_gine_rwse"]  # fmt: skip
MACRO = {"gps_plain": r"\armPlain", "gps_slot_ids": r"\armSlotIDs", "json": r"\armJSON",
         "gps_gine": r"\armGINE", "tconv_cand": r"\armTConv", "gps_gine_offset": r"\armOffset",
         "gps_gine_rwse": r"\armRWSE", "oracle": r"\armOracle"}  # fmt: skip
# Arm names used by every crafting table. Rename an arm in arm-names.tex, once.
NAMES = "\n".join([
    "% Arm names used by every crafting table. Rename an arm here, once.",
    r"\providecommand{\armPlain}{Arm 1}    % GPS; no slot identity, no connectivity",
    r"\providecommand{\armSlotIDs}{Arm 2}  % GPS + one-hot slot identifier; no connectivity",
    r"\providecommand{\armGINE}{Arm 3}     % GPS + GINEConv along the graph's edges",
    r"\providecommand{\armTConv}{Arm 4}    % TransformerConv along edges + candidate edges",
    r"\providecommand{\armJSON}{Arm 5}     % the graph as a document, sequence transformer",
    r"\providecommand{\armOffset}{Arm 6}   % Arm 3 + per-head attention bias per grid offset",
    r"\providecommand{\armRWSE}{Arm 7}     % Arm 3 + random-walk structural encodings",
    r"\providecommand{\armOracle}{Oracle}  % scripted policy that knows the recipe",
    "",
])  # fmt: skip
COND = {"held": "Held-out, empty grid", "seen": "Seen, empty grid",
        "held_shift": "Held-out, shifted start", "seen_shift": "Seen, shifted start"}  # fmt: skip
TWO_LINES = r"\begin{{tabular}}[t]{{@{{}}c@{{}}}}{top}\\{{\scriptsize[{lo}, {hi}]}}\end{{tabular}}"


def _signed(x: float) -> str:
    """``+0.21`` / ``-0.05`` with math-mode signs, as LaTeX text."""
    return f"{x:+.2f}".replace("+", "$+$").replace("-", "$-$")


def _ci(cell: dict) -> str:
    """A rate over its 95% interval, as a two-line cell."""
    lo, hi = cell["ci95"]
    return TWO_LINES.format(top=f"{cell['rate']:.2f}", lo=f"{lo:.2f}", hi=f"{hi:.2f}")


def _diff(cell: dict) -> str:
    """A difference over its 95% interval; bold when the interval excludes 0."""
    lo, hi = cell["ci95"]
    top = _signed(cell["diff"])
    if lo > 0 or hi < 0:
        top = rf"\textbf{{{top}}}"
    return TWO_LINES.format(top=top, lo=_signed(lo), hi=_signed(hi))


def _table(label: str, caption: str, cols: str, head: list[str], rows: list[str]) -> str:
    """One ``table`` environment (booktabs)."""
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", "",
    ])  # fmt: skip


def _row(arm: str, cells: list[str], end: str = r" \\[2pt]") -> str:
    return MACRO[arm] + " & " + " & ".join(cells) + end


COND_HEAD = ["Arm & " + " & ".join(COND[g] for g in GROUPS) + r" \\"]
CAPTION_MAIN = (
    "Crafting success rate per arm and condition: mean over folds, recipes and training seeds, "
    r"with a 95\% bootstrap interval resampling seeds and recipes within each fold. "
    "Held-out recipes are never trained on; a shifted start places the recipe's first item at a "
    "shifted or mirrored grid cell before the policy takes over. "
    "The oracle row gives successes / trials."
)
CAPTION_DIFF = (
    r"Each arm's success rate minus {base}'s, with a 95\% bootstrap interval "
    "(the two arms' seeds resampled independently, recipes jointly). "
    "Bold: the interval excludes 0."
)
CAPTION_DISTRACTORS = (
    "Held-out success split by whether the starting inventory holds 1--2 distractor items "
    "(about a third of layouts; the same layouts for every arm). Same estimator as the main "
    "table. This split was made after the runs."
)
CAPTION_RECIPE = (
    "Held-out recipes, {label}: successes / trials pooled over training seeds and folds. "
    "Diamond and wooden pickaxes are held out in every fold and absent from the dataset."
)
CAPTION_NO_PICKAXE = (
    " Pickaxes are not in the shifted condition: their pattern fills the grid, so it has only "
    "one placement."
)
CAPTION_ENDINGS = (
    "How every trial ended, all conditions pooled: crafted; the policy chose stop; stuck (it "
    "repeated its last decision with nothing changed); or 14 decisions used."
)
CAPTION_ARMS = (
    r"Each arm's parameter count (encoder and move head), training runs (5 seeds $\times$ 3 "
    "folds; Arm 1 one seed per fold), validation move accuracy on seen recipes at canonical "
    "placement (mean [min, max] over runs), and mean wall time per run on one NVIDIA A10 or L4."
)


def write_tex(rep: dict) -> None:
    """The report's LaTeX tables, one file each, plus ``arm-names.tex`` (module docstring)."""
    TEX.mkdir(parents=True, exist_ok=True)
    (TEX / "arm-names.tex").write_text(NAMES)
    boot = rep["bootstrap"]

    # 1. Main results, every trial, with the oracle's counts.
    rates = boot["all"]["rates"]
    rows = [_row(a, [_ci(rates[a][g]) for g in GROUPS]) for a in ORDER]
    oracle = [f"{rep['oracle'][g][0]}/{rep['oracle'][g][1]}" for g in GROUPS]
    rows.append(r"\midrule" + "\n" + _row("oracle", oracle, r" \\"))
    (TEX / "results-main.tex").write_text(
        _table("tab:craft-results", CAPTION_MAIN, "lcccc", COND_HEAD, rows)
    )

    # 2. Differences from the slot-identifier arm: every trial, and clean layouts only.
    for subset, name, label, caption in (
        ("all", "results-vs-slot-ids.tex", "tab:craft-vs-slot-ids",
         CAPTION_DIFF.format(base=MACRO[BASELINE])),
        ("clean", "results-vs-slot-ids-clean.tex", "tab:craft-vs-slot-ids-clean",
         r"As Table~\ref{tab:craft-vs-slot-ids}, on the layouts without distractor items only."),
    ):  # fmt: skip
        diffs = boot[subset][f"vs_{BASELINE}"]
        rows = [_row(a, [_diff(diffs[a][g]) for g in GROUPS]) for a in ORDER if a != BASELINE]
        (TEX / name).write_text(_table(label, caption, "lcccc", COND_HEAD, rows))

    # 3. Held-out success with and without distractors.
    head = [
        r" & \multicolumn{2}{c}{Held-out, empty grid}"
        r" & \multicolumn{2}{c}{Held-out, shifted start} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Arm & No distractor & Distractor & No distractor & Distractor \\",
    ]  # fmt: skip
    rows = [
        _row(a, [_ci(boot[s]["rates"][a][g]) for g in ("held", "held_shift")
                 for s in ("clean", "distractor")])
        for a in ORDER
    ]  # fmt: skip
    (TEX / "results-distractors.tex").write_text(
        _table("tab:craft-distractors", CAPTION_DISTRACTORS, "lcccc", head, rows)
    )

    # 4. Per held-out recipe.
    for g, label in (("held", "empty grid"), ("held_shift", "shifted start")):
        head = ["Recipe & " + " & ".join(MACRO[a] for a in ORDER) + r" \\"]
        rows = []
        for recipe in sorted(rep["per_recipe"][g]):
            counts = [rep["per_recipe"][g][recipe].get(a, [0, 0]) for a in ORDER]
            cells = [f"{k}/{n}" if n else "---" for k, n in counts]
            rows.append(recipe.replace("_", " ") + " & " + " & ".join(cells) + r" \\")
        caption = CAPTION_RECIPE.format(label=label)
        if g == "held_shift":
            caption += CAPTION_NO_PICKAXE
        name = g.replace("_", "-")
        (TEX / f"per-recipe-{name}.tex").write_text(
            _table(f"tab:craft-per-recipe-{name}", caption, "l" + "c" * len(ORDER), head, rows)
        )

    # 5. How trials end.
    head = [r"Arm & Trials & Success & Stopped & Stuck & Decision limit \\"]
    keys = ("trials", "success", "stopped", "stuck", "limit")
    rows = [_row(a, [str(rep["endings"][a].get(k, 0)) for k in keys], r" \\") for a in ORDER]
    (TEX / "trial-endings.tex").write_text(
        _table("tab:craft-endings", CAPTION_ENDINGS, "lrrrrr", head, rows)
    )

    # 6. Arms: parameters and training.
    head = [r"Arm & Runs & Parameters & Val.\ move accuracy & Training time \\"]
    rows = []
    for a in ORDER:
        t = rep["training"][a]
        mean, lo, hi = t["val_move_acc"]
        params = f"{t['parameters'][0]:,}".replace(",", "{,}")
        minutes = rf"{t['wall_seconds_mean'] / 60:.1f}\,min"
        acc = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(_row(a, [str(t["runs"]), params, acc, minutes], r" \\"))
    (TEX / "arms-training.tex").write_text(
        _table("tab:craft-arms", CAPTION_ARMS, "lrrcr", head, rows)
    )


def wilson_by_distractor(learned: list[dict]) -> dict:
    """``{arm: {group: {subset: [successes, trials, lo, hi]}}}``, Wilson 95% on pooled trials."""
    out: dict = {}
    for arm in ORDER:
        for g in GROUPS:
            for subset, flag in (("clean", False), ("distractor", True)):
                mine = [r for r in learned if r["arm"] == arm and r["group"] == g]
                hits = [r["success"] for r in mine if r["distractor"] == flag]
                k, n = sum(hits), len(hits)
                cell = [k, n, *[round(x, 3) for x in wilson_interval(k, n)]] if n else None
                out.setdefault(arm, {}).setdefault(g, {})[subset] = cell
    return out


def main() -> None:
    """Compute everything (module docstring), write ``report.json`` and the LaTeX tables."""
    rng = np.random.default_rng(0)
    rows = trial_rows()
    oracle = {}
    for g in GROUPS:
        hits = [r["success"] for r in rows if r["arm"] == "oracle" and r["group"] == g]
        oracle[g] = [sum(hits), len(hits)]
    learned = [r for r in rows if r["arm"] != "oracle"]
    rep = {
        "bootstrap": bootstrap_tables(rng),
        "per_recipe": per_recipe(rows),
        "endings": endings(rows),
        "oracle": oracle,
        "training": training(),
        "trials": len(rows),
        "share_of_layouts_with_distractor": round(float(np.mean(list(_layout_cache.values()))), 3),
        "wilson_by_distractor": wilson_by_distractor(learned),
    }
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    write_tex(rep)
    print(json.dumps({s: rep["bootstrap"][s]["rates"] for s in SUBSETS}, indent=0)[:4000])


if __name__ == "__main__":
    main()
