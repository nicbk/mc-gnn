"""Summarise the route probe's runs as Markdown tables (features/vpt-graph-finetune/route-probe.md).

    python scripts/route_probe_table.py

Reads every ``outputs/route_probe/*.json`` (``mcgnn.route_probe.run``), groups
runs that differ only by seed, and prints one table per measure: rows are
``arm, training worlds, variant``; columns the test widths; each cell the mean
over seeds, with the spread (min–max) when there is more than one seed, and the
seed count.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("outputs/route_probe")
NAME = re.compile(r"^(?P<arm>[a-z_]+)-n(?P<n>\d+)(?P<variant>.*)-s(?P<seed>\d+)$")
ORDER = ("oracle", "bellman", "costs_dijkstra", "gnn", "transformer", "transformer_loop", "vin")


def main() -> None:
    """Print the tables (module docstring)."""
    groups: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for path in sorted(RUNS.glob("*.json")):
        match = NAME.match(path.stem)
        if match is None:
            continue
        key = (match["arm"], int(match["n"]), match["variant"].lstrip("-") or "default")
        groups[key].append(json.loads(path.read_text()))
    widths = ("12", "20", "32")
    for measure in ("success", "next_step"):
        print(f"\n### {measure}\n")
        print("| arm | worlds | variant | seeds | " + " | ".join(f"W {w}" for w in widths) + " |")
        print("|---|---|---|---|" + "---|" * len(widths))
        for key in sorted(groups, key=lambda k: (ORDER.index(k[0]), k[2], k[1])):
            runs = groups[key]
            cells = []
            for w in widths:
                values = np.array([r["test"][w][measure] for r in runs])
                cell = f"{values.mean():.2f}"
                if len(values) > 1:
                    cell += f" ({values.min():.2f}–{values.max():.2f})"
                cells.append(cell)
            arm, n, variant = key
            print(f"| {arm} | {n} | {variant} | {len(runs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
