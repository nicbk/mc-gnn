"""Check that the simulator's crops map to the dataset's item codes (before evaluating policies).

For a few recipes and layouts, opens the evaluation task, parks the cursor as
the executor does, and reads the first decision's frame the way
``agent.LearnedPolicy`` does (compression, crops, DINO, quantisation). The
layout says what each slot holds; the code of a crop is right when it is the
empty code for an empty slot, and for an item slot a code whose training crops
were labelled with that item (majority, gate 3's labels). Prints the share of
right codes per item. Needs the simulator's environment and a display.

Usage: ``python scripts/crafting_sim_codes_check.py TABLE``.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from crafting_dino_gate import labels

from mcgnn.crafting.agent import compress
from mcgnn.crafting.executor import Executor
from mcgnn.crafting.features import EMPTY_CODE, CropEncoder
from mcgnn.crafting.layout import N_SLOTS, crops
from mcgnn.crafting.task import Session, layout_for

RAW = True  # no H.264 round trip (it greyed sticks, 2026-11-06)
RECIPES = ("diamond_pickaxe", "wooden_pickaxe", "golden_shovel", "iron_helmet", "stone_hoe",
           "leather_boots", "iron_sword")  # fmt: skip


def main(table: Path) -> None:
    """Print, per expected item, how many simulator slot crops got that item's dataset code."""
    d = dict(np.load(table / "decisions.npz"))
    codes = np.load(table / "codes.npy")
    centres = np.load(table / "centres.npy")
    th = json.loads((table / "thresholds.json").read_text())
    votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for row, node, item in labels(d):
        votes[int(codes[d["crop"][row, node]])][item] += 1
    item_of = {c: v.most_common(1)[0][0] for c, v in votes.items()}
    encoder = CropEncoder("cpu")
    session = Session()
    right: dict[str, list[bool]] = collections.defaultdict(list)
    for recipe in RECIPES:
        for k in range(2):
            layout = layout_for(recipe, 700_000 + k)
            sim, obs, _ = session.start(layout)
            for action in Executor().park(sim.noop_action()):
                obs, *_ = sim.step(action)
            c = crops(obs["image"]) if RAW else crops(compress(obs["image"]))
            v = encoder(c)
            unit = v / np.linalg.norm(v, axis=1, keepdims=True)
            sims = unit @ centres.T
            code = np.where(
                sims[:, EMPTY_CODE] >= th["empty_cos"], EMPTY_CODE, 1 + sims[:, 1:].argmax(1)
            )
            for slot in range(N_SLOTS):
                want = layout.stacks.get(slot, ("empty", 0))[0]
                got = "empty" if code[slot] == EMPTY_CODE else item_of.get(int(code[slot]), "?")
                right[want].append(got == want)
    session.close()
    print(json.dumps({k: f"{sum(v)}/{len(v)}" for k, v in right.items()}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
