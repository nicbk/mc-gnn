"""Compare an annotation run in the line format against JSON runs of the same clips (free).

    uv run python scripts/compare_answer_formats.py BASELINE CANDIDATE --noise OTHER_JSON_RUN

BASELINE and OTHER_JSON_RUN: ``records.jsonl`` of two JSON runs of the same
sample (their difference sets the noise tolerances); CANDIDATE: the line-format
run's. Each is re-read with the current parser (``mcgnn.graphs.reparse``), in
its own format, and checked by ``mcgnn.stages.format_comparison``. Prints the
checks and exits non-zero if any fails. With ``--candidate-format json`` the
candidate is read as JSON (to see the checks on two JSON runs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mcgnn.graphs.reparse import reparse_row
from mcgnn.stages import format_comparison
from mcgnn.stages.graph_annotate import summarise


def _run(path: Path, answer_format: str) -> tuple[dict[str, float], dict]:
    rows = [reparse_row(json.loads(line), answer_format) for line in path.open()]
    summary = summarise(rows)
    return format_comparison.measure(rows, summary), summary


def main() -> int:
    """Print the comparison; 0 if every check passes."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--candidate-format", default="lines")
    args = parser.parse_args()
    baseline, _ = _run(args.baseline, "json")
    other, _ = _run(args.noise, "json")
    candidate, quality = _run(args.candidate, args.candidate_format)
    noise = format_comparison.noise_tolerances(baseline, other)
    result = format_comparison.compare(baseline, candidate, quality, noise)
    width = max(len(name) for name in result["checks"])
    for name, check in result["checks"].items():
        low, high = check["allowed"]
        allowed = f"[{low}, {high if high is not None else '…'}]"
        mark = "ok  " if check["passed"] else "FAIL"
        print(f"{mark} {name:<{width}}  json {check['baseline']:<8} "
              f"other json {other[name]:<8} {args.candidate_format} {check['candidate']:<8} "
              f"allowed {allowed}")  # fmt: skip
    failed_levels = [k for k, v in result["gate"]["levels"].items() if not v["passed"]]
    print("gate:", "passed" if result["gate"]["passed"] else f"FAILED {failed_levels}")
    print("ALL PASSED" if result["passed"] else "REGRESSION")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
