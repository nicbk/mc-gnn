"""Gate G2 of E4-min, locally: the steering check of ``mcgnn.evaluation.steering``.

On a CPU the full-size policy takes over 15 min; ``modal_s2.system2_e4_g2``
runs the same check on a GPU in about a minute and stores the verdict where
the E4 launcher requires it.

    python scripts/steering_check.py <policy.pt> <tokens-val.npz> --out g2.json [--device cuda]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcgnn.evaluation.steering import run


def main() -> None:
    """Run the check and write the verdict."""
    parser = argparse.ArgumentParser()
    parser.add_argument("policy")
    parser.add_argument("tokens")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verdict = run(args.policy, args.tokens, args.device)
    Path(args.out).write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
