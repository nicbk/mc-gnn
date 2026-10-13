"""Print the E1 comparison table (features/system2-graph) from ``system2_e1_latest.json``.

    modal volume get mcgnn-data results/system2_e1_latest.json outputs/system2/ --force
    python scripts/s2_report.py outputs/system2/system2_e1_latest.json

One row per arm and target event. The headline columns are the step-level
aiming error relative to never moving (lower is better; 1.0 = no better than
standing still) and its change against B0 at the same data size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVENTS = ("kill_entity:sheep", "craft_item:crafting_table")
COLUMNS = (
    ("aim_dir_cos", "dir cos"),
    ("off_dir_cos", "off-screen cos"),
    ("click_cos", "click cos"),
    ("human_click_cos", "human click cos"),
    ("cam_entropy", "entropy"),
    ("cam_big_move_share", ">5° share"),
    ("human_big_move_share", "human >5°"),
    ("camera_acc", "cam acc"),
    ("button_acc", "btn acc"),
)


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def main() -> None:
    """Print the table."""
    summary = json.loads(Path(sys.argv[1]).read_text())
    arms = summary["arms"]
    base: dict[tuple[str, str], float] = {}
    for a in arms:
        fusion, fraction = a["arm"].split("@")
        if fusion == "b0":
            for e in EVENTS:
                m = a["per_target_event_val"].get(e)
                if m and m.get("aim_never_move_err_deg"):
                    base[(fraction, e)] = m["aim_step_err_deg"] / m["aim_never_move_err_deg"]
    for e in EVENTS:
        print(f"\n## {e}")
        head = ["arm", "err/never", "vs b0", *(c[1] for c in COLUMNS)]
        print(" | ".join(head))
        for a in arms:
            m = a["per_target_event_val"].get(e)
            if not m:
                continue
            fraction = a["arm"].split("@")[1]
            rel = m["aim_step_err_deg"] / m["aim_never_move_err_deg"]
            ref = base.get((fraction, e))
            delta = f"{100 * (rel - ref) / ref:+.1f}%" if ref else "—"
            cells = [a["arm"], f"{rel:.3f}", delta, *(_fmt(m.get(k)) for k, _ in COLUMNS)]
            print(" | ".join(cells))
    print(f"\ntotal cost (est.): ${summary['total_cost_usd_est']:.2f}")


if __name__ == "__main__":
    main()
