"""Command line for the route probe: train one arm on one data size, score it on every width.

    python -m mcgnn.route_probe.run --arm gnn --train-size 2000 --seed 0

Writes ``outputs/route_probe/<arm>-n<size>-s<seed>.json`` (with ``-t<steps>``
``-clean`` or ``-patchy``, and ``-rr`` before the seed when the step budget, the
perception noise or the rounds are not the default; the config, the
training time and loss, and the scores per test width) and skips the run if
that file already exists. Runs on one CPU thread, so several runs can share a
machine.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from mcgnn.route_probe.arms import ARMS
from mcgnn.route_probe.observe import Noise
from mcgnn.route_probe.train import evaluate, fit, make_set

OUT = Path("outputs/route_probe")
TRAIN_WIDTH = 12
TEST_WIDTHS = (12, 20, 32)
DEFAULT_STEPS = 2000  # a run with another budget gets "-t<steps>" in its file name
# Perception: the default noise, or none at all (isolates planning from denoising);
# a run without the default gets "-<name>" in its file name.
NOISES = {
    "default": Noise(),
    "clean": Noise(flip=0.0, height_noise=0.0, unseen=0.0),
    # Correlated error: regions seen wrong as a whole, plus milder independent noise.
    "patchy": Noise(flip=0.05, height_noise=0.3, unseen=0.1, patch_density=1.5),
}


def main() -> None:
    """Parse the arguments and run (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", choices=sorted(NOISES), default="default")
    parser.add_argument("--random-rounds", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    budget = "" if args.steps == DEFAULT_STEPS else f"-t{args.steps}"
    perceived = "" if args.noise == "default" else f"-{args.noise}"
    varied = "-rr" if args.random_rounds else ""
    path = OUT / f"{args.arm}-n{args.train_size}{budget}{perceived}{varied}-s{args.seed}.json"
    if path.exists():
        print("exists", path)
        return
    noise = NOISES[args.noise]
    train = make_set(args.seed, TRAIN_WIDTH, args.train_size, "train", noise)
    fitted = fit(args.arm, train, args.steps, args.seed, args.random_rounds)
    record = {
        "config": vars(args) | {"train_width": TRAIN_WIDTH, "noise": asdict(noise)},
        "train_seconds": fitted.seconds,
        "final_loss": fitted.final_loss,
        "test": {},
    }
    for width in TEST_WIDTHS:
        # Test worlds use seed 1000 for every run, so all arms and seeds face the same ones.
        test = make_set(1000, width, args.test_size, "test", noise)
        record["test"][str(width)] = evaluate(fitted, test)
        print(args.arm, args.train_size, width, record["test"][str(width)], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
