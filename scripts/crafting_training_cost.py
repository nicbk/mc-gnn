"""Training time and estimated cost per crafting arm (run tag v6), as a table and a figure.

For the final report (2026-12-11). Reads the 93 v6 training records
(``outputs/crafting/runs/v6/<run>/policy.json``, fetched from the Modal Volume on 2026-12-10)
and, per arm, reports runs, wall-clock minutes per run (mean, min, max) and estimated cost.

**Cost** is an estimate: each run's wall seconds × Modal's published per-second rates for its
GPU plus the container's 4 CPU cores and 24 GiB (``modal_crafting.train_run``), via
``mcgnn.costs.estimate_cost``. Summed over the 93 runs it gives $5.23, against $5.34 that Modal
billed for v6 training (container start-up is billed but not in the records' wall seconds).

**Figure** (``features/relational-crafting/report/media/training-time-cost.png``): two panels,
one measure each (no shared axis): minutes per run, with each arm's min-max range, and estimated
dollars per run. Per-run values keep arm 1 (3 runs) comparable with the others (15 runs).

Usage: ``uv run --extra train --with matplotlib python scripts/crafting_training_cost.py``
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mcgnn.costs import estimate_cost

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/crafting/runs/v6"
OUT = ROOT / "features/relational-crafting/report/media/training-time-cost.png"

ARMS = ("gps_plain", "gps_slot_ids", "gps_gine", "tconv_cand", "json", "gps_gine_offset",
        "gps_gine_rwse")  # fmt: skip
LABELS = ("1 Plain GPS", "2 GPS + slot IDs", "3 GPS + GINE", "4 TransformerConv",
          "5 Sequence Format", "6 Arm 3 + offset bias", "7 Arm 3 + RWSE")  # fmt: skip
GPU_KEY = {"NVIDIA A10": "A10", "NVIDIA L4": "L4"}  # record's device name -> costs.GPU_RATE_PER_S
CPU_CORES, MEMORY_GIB = 4, 24  # modal_crafting.train_run: cpu=4, memory=24,576 MB

# Light-mode reference palette (dataviz skill): one series, so one hue and no legend.
BAR, RANGE, TEXT, TEXT_2, GRID = "#257de0", "#191919", "#191919", "#666666", "#e6e6e6"


def summarise() -> list[dict]:
    """One row per arm: runs, minutes per run (mean, min, max), dollars per run and in total."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(RUNS.glob("*/policy.json")):
        record = json.loads(path.read_text())
        by_arm[record["arm"]].append(record)
    rows = []
    for arm, label in zip(ARMS, LABELS, strict=True):
        records = by_arm[arm]
        seconds = np.array([r["wall_seconds"] for r in records], dtype=float)
        dollars = np.array([estimate_cost(r["wall_seconds"], GPU_KEY[r["gpu"]], CPU_CORES,
                                          MEMORY_GIB) for r in records])  # fmt: skip
        rows.append({"arm": arm, "label": label, "runs": len(records),
                     "min_mean": seconds.mean() / 60, "min_lo": seconds.min() / 60,
                     "min_hi": seconds.max() / 60, "usd_per_run": dollars.mean(),
                     "usd_total": dollars.sum(),
                     "gpus": dict(sorted(Counter(r["gpu"] for r in records).items()))})  # fmt: skip
    return rows


def plot(rows: list[dict]) -> None:
    """Two horizontal bar panels, arms top to bottom in arm order, values printed at bar ends."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax_t, ax_c) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True,
                                     gridspec_kw={"wspace": 0.08})  # fmt: skip
    y = np.arange(len(rows))[::-1]
    mean = np.array([r["min_mean"] for r in rows])
    lo, hi = np.array([r["min_lo"] for r in rows]), np.array([r["min_hi"] for r in rows])
    usd = np.array([r["usd_per_run"] for r in rows])

    ax_t.barh(y, mean, height=0.6, color=BAR, zorder=2)
    ax_t.hlines(y, lo, hi, color=RANGE, linewidth=1.2, zorder=3)  # each arm's fastest-slowest run
    for yi, m, h in zip(y, mean, hi, strict=True):
        ax_t.text(h + 0.12, yi, f"{m:.1f}", va="center", color=TEXT, fontsize=9)
    ax_t.set_xlim(0, max(hi) * 1.18)
    ax_t.set_title("Wall-clock minutes per training run\n(bar: mean; line: fastest to slowest run)",
                   loc="left", fontsize=10, color=TEXT)  # fmt: skip

    ax_c.barh(y, usd, height=0.6, color=BAR, zorder=2)
    for yi, u in zip(y, usd, strict=True):
        ax_c.text(u + max(usd) * 0.02, yi, f"${u:.3f}", va="center", color=TEXT, fontsize=9)
    ax_c.set_xlim(0, max(usd) * 1.22)
    ax_c.set_title("Estimated cost per training run (USD)\n(GPU + 4 CPU cores + 24 GiB)",
                   loc="left", fontsize=10, color=TEXT)  # fmt: skip

    ax_t.set_yticks(y, [f"{r['label']}  (n={r['runs']})" for r in rows])
    for ax in (ax_t, ax_c):
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    # "\$": matplotlib reads a pair of bare dollar signs as math text.
    fig.text(0.01, -0.03, "4,000 steps, batch 64, one NVIDIA A10G or L4 GPU per run. "
             r"Cost = wall seconds × the cloud provider's per-second rates; the 93 runs sum to "
             r"\$5.23 estimated vs \$5.34 billed.", fontsize=8, color=TEXT_2)  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")


def main() -> None:
    """Print the table and write the figure."""
    rows = summarise()
    print(f"{'arm':24}{'runs':>5}{'min/run':>9}{'range':>13}{'$/run':>8}{'$ total':>9}  gpus")
    for r in rows:
        print(f"{r['label']:24}{r['runs']:5d}{r['min_mean']:9.1f}"
              f"{r['min_lo']:7.1f}–{r['min_hi']:<5.1f}{r['usd_per_run']:8.3f}"
              f"{r['usd_total']:9.2f}  {r['gpus']}")  # fmt: skip
    print(f"total estimated: ${sum(r['usd_total'] for r in rows):.2f}")
    plot(rows)
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
