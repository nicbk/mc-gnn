"""Item codes: which item a slot crop shows, as the node feature every arm reads.

C6 (user): "empty node has a value and then each item type has a separate node
feature value". A crop's **code** is one of the labelled classes (the six
materials, sticks, empty) or ``OTHER`` (anything else: distractors, crafted
items); a node's input vector is its code's **centre**, the mean frozen-DINO
vector of that class's training crops. Why codes rather than raw vectors
(agent's choices, 2026-11-06):

- **positions leaked through the pixels**: the dataset's compression leaves a
  different artifact pattern in each slot, and a grid cell was identified from
  its empty crop alone in 84% of validation decisions (chance 11%); one vector
  per item removes it;
- **counts**: the stack-size digits (bottom-right) moved DINO's vector more than
  some items differ, so they are masked before encoding (``features.mask_count``);
- **colour**: iron and gold ingots share a shape, and DINO's CLS vectors of the
  two were 0.875 apart; a simulator gold ingot sat nearer iron. Assignment
  therefore also uses the crop's mean foreground colour (``colour``).

**Assignment** (``assign``): the feature is ``[DINO unit vector, colour]``,
normalised; the code is the nearest class prototype (the classes' mean features
on the training split) when its cosine is at least ``REJECT``, else ``OTHER``.

**Labels** (``labels``) come from the data itself: replaying an episode's
decisions with its recipe says what grid cells, pick-up sources and held stacks
show (gate 3's labels).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from mcgnn.crafting.layout import GRID, HELD_NODE, OUTPUT, ROLES

OUTPUT_NODE = int(np.flatnonzero(ROLES == OUTPUT)[0])
from mcgnn.crafting.recipes import all_recipes, cells

if TYPE_CHECKING:
    from pathlib import Path

EMPTY = "empty"
REJECT = 0.78  # simulator check, 2026-11-06: true items ≥ 0.82, an apple 0.73
BACKGROUND = 139  # the slot's grey (RGB)


def labels(d: dict) -> list[tuple[int, int, str]]:
    """``(decision row, node, label)`` for every crop a replay of the decisions labels.

    A filled grid cell shows the recipe's item for that cell and an unfilled one
    is empty; a "slot → grid cell" decision's source shows that cell's item, and
    so does the held stack of a "held → grid cell" decision. Taking the output
    empties the grid.
    """
    recipes = all_recipes()
    out = []
    filled: dict[int, str] = {}
    for row in range(len(d["episode"])):
        if d["step"][row] == 0:
            filled = {}
        want = cells(recipes[d["recipe"][row]])
        out += [(row, cell, filled.get(cell, EMPTY)) for cell in range(9)]
        s, t = int(d["source"][row]), int(d["target"][row])
        if t >= 0 and ROLES[t] == GRID:
            out.append((row, s, want[t]))  # s is the source slot, or HELD_NODE
            filled[t] = want[t]
        if s >= 0 and s != HELD_NODE and ROLES[s] == OUTPUT:
            filled = {}
    return out


def colour(crops: np.ndarray) -> np.ndarray:
    """``(N, 16, 16, 3)`` uint8 → ``(N, 3)`` mean RGB in [0, 1] of the non-background pixels."""
    c = crops.astype(np.float32)
    fg = np.abs(c - BACKGROUND).max(-1) > 25
    n = fg.sum((1, 2))[:, None]
    mean = (c * fg[..., None]).sum((1, 2)) / np.maximum(n, 1) / 255.0
    return np.where(n > 0, mean, BACKGROUND / 255.0).astype(np.float32)


def feature(vectors: np.ndarray, crops: np.ndarray) -> np.ndarray:
    """``(N, D + 3)``: unit DINO vectors (of the masked crops) and colour, normalised."""
    from mcgnn.crafting.features import mask_count

    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    f = np.concatenate([unit, colour(mask_count(crops))], 1)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


class Items:
    """Fitted prototypes and centres (``fit``), saved as ``items.npz``."""

    def __init__(self, names: list[str], prototypes: np.ndarray, centres: np.ndarray):
        """``names``: the classes then ``other``.

        ``prototypes`` ``(C, D + 3)``; ``centres`` ``(C + 1, D)``.
        """
        self.names = names  # the labelled classes, then "other"
        self.prototypes = prototypes  # (C, D + 3) unit, one per labelled class
        self.centres = centres  # (C + 1, D): each code's node vector; the last is OTHER
        self.empty, self.other = names.index(EMPTY), len(names) - 1

    def assign(self, vectors: np.ndarray, crops: np.ndarray) -> np.ndarray:
        """``(N,)`` int64 codes of crops ``(N, 16, 16, 3)`` and their DINO vectors ``(N, D)``."""
        s = feature(vectors, crops) @ self.prototypes.T
        return np.where(s.max(1) >= REJECT, s.argmax(1), self.other)

    def output_rule(self, codes: np.ndarray) -> np.ndarray:
        """``codes`` ``(..., N_NODES)`` with the output slot's code only empty or ``OTHER``.

        A crafted item in the output slot looked like its material to the codes
        (the dataset's iron swords read as iron ingots, golden hoes as sticks), and
        a held-out recipe's output (a diamond pickaxe) was never seen: the output
        then carried no consistent "the craft is ready" signal, and 26-65% of the
        failed trials of the first evaluation (2026-11-07) had filled every cell of
        the recipe. The output slot is now either empty or OTHER.
        """
        out = np.array(codes, copy=True)
        node = out[..., OUTPUT_NODE]
        out[..., OUTPUT_NODE] = np.where(node == self.empty, self.empty, self.other)
        return out

    def save(self, path: Path) -> None:
        """Write names, prototypes and centres to ``path`` (``.npz``)."""
        np.savez(path, names=np.array(self.names), prototypes=self.prototypes, centres=self.centres)

    @classmethod
    def load(cls, path: Path) -> Items:
        """Read the ``Items`` saved at ``path``."""
        z = np.load(path)
        return cls([str(x) for x in z["names"]], z["prototypes"], z["centres"])


def fit(table: Path) -> dict:
    """Fit the prototypes on the training split.

    Writes ``items.npz`` and ``codes.npy`` (per unique crop).
    """
    d = dict(np.load(table / "decisions.npz"))
    vec = np.load(table / "vectors.npy").astype(np.float32)
    crops = np.load(table / "crops.npy")
    lab = labels(d)
    rows = np.array([r for r, _, _ in lab])
    crop = d["crop"][rows, [n for _, n, _ in lab]]
    names = sorted({x for _, _, x in lab})
    y = np.array([names.index(x) for _, _, x in lab])
    train = d["split"][rows] == 0
    f = feature(vec[crop], crops[crop])
    protos = np.stack([f[train & (y == k)].mean(0) for k in range(len(names))])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    centres = np.stack([unit[crop[train & (y == k)]].mean(0) for k in range(len(names))])
    items = Items([*names, "other"], protos, centres)
    codes = items.assign(vec, crops)
    other = unit[codes == items.other]
    centre_other = other.mean(0) if len(other) else unit.mean(0)
    items.centres = np.concatenate([centres, centre_other[None]]).astype(np.float32)
    items.save(table / "items.npz")
    np.save(table / "codes.npy", codes)
    val = d["split"][rows] == 1
    got = codes[crop]
    report = {
        "classes": names,
        "val_accuracy": round(float((got[val] == y[val]).mean()), 4),
        "val_per_class": {
            n: round(float((got[val & (y == k)] == k).mean()), 4) for k, n in enumerate(names)
        },
        "share_other_of_unique": round(float((codes == items.other).mean()), 4),
    }
    (table / "items.json").write_text(json.dumps(report, indent=1))
    return report
