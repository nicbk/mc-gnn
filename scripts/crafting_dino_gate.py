"""Gate 3 of the relational crafting experiment: do DINO slot vectors identify items?

Labels come from the data itself: replaying an episode's parsed decisions
with its recipe says what some crops show at each decision —

- a grid cell already filled shows the recipe's item for that cell; an
  unfilled grid cell is empty;
- the source slot of a "slot → grid cell" decision shows that cell's item;
- the held crop of a "held → grid cell" decision shows that cell's item.

Training episodes fit, validation episodes test (``episodes.split_of``):

1. **identification**: nearest class mean (cosine) over the item labels and
   "empty"; must be ≥ 98% on validation crops;
2. **empty**: the cosine to the empty class mean above which a crop is empty
   (fitted: the midpoint between the classes' closest scores on training);
3. **equality**: for pairs of labelled non-empty crops in the same frame, the
   cosine above which they are the same item (fitted on training pairs to
   maximise F1); precision and recall must be ≥ 99% on validation pairs.

Writes ``thresholds.json`` and ``empty_vector.npy`` into the table (read by
``crafting.graph.Thresholds``) and prints the report.

Usage: ``python scripts/crafting_dino_gate.py outputs/crafting/table``.
"""

import json
import sys
from pathlib import Path

import numpy as np

from mcgnn.crafting.layout import GRID, HELD_NODE, OUTPUT, ROLES
from mcgnn.crafting.recipes import all_recipes, cells

EMPTY = "empty"


def labels(d: dict) -> list[tuple[int, int, str]]:
    """``(decision row, node, label)`` for every crop the replay labels."""
    recipes = all_recipes()
    out = []
    filled: dict[int, str] = {}
    for row in range(len(d["episode"])):
        if d["step"][row] == 0:
            filled = {}
        want = cells(recipes[d["recipe"][row]])
        for cell in range(9):
            out.append((row, cell, filled.get(cell, EMPTY)))
        s, t = int(d["source"][row]), int(d["target"][row])
        if t >= 0 and ROLES[t] == GRID:
            item = want[t]
            out.append((row, s if s != HELD_NODE else HELD_NODE, item))
            filled[t] = item
        if s >= 0 and ROLES[s] == OUTPUT:  # taking the output empties the grid
            filled = {}
    return out


def main(table: Path) -> None:
    """Score the DINO vectors' item identification and write the thresholds.

    Fits class means on the training split, scores the validation split, writes
    ``thresholds.json`` and ``empty_vector.npy`` into ``table`` and prints the gate report.
    """
    d = dict(np.load(table / "decisions.npz"))
    vec = np.load(table / "vectors.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    lab = labels(d)
    rows = np.array([r for r, _, _ in lab])
    crop = d["crop"][rows, [n for _, n, _ in lab]]
    names = sorted({x for _, _, x in lab})
    y = np.array([names.index(x) for _, _, x in lab])
    is_train = d["split"][rows] == 0
    is_val = d["split"][rows] == 1
    v = vec[crop]
    means = np.stack([v[is_train & (y == k)].mean(0) for k in range(len(names))])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    pred = (v @ means.T).argmax(1)
    acc = float((pred[is_val] == y[is_val]).mean())
    per_class = {
        n: round(float((pred[is_val & (y == k)] == k).mean()), 4) for k, n in enumerate(names)
    }

    e = names.index(EMPTY)
    to_empty = v @ means[e]
    lo = to_empty[is_train & (y == e)].min()
    hi = to_empty[is_train & (y != e)].max()
    empty_cos = float((lo + hi) / 2)
    empty_val = {
        "empty_recall": float((to_empty[is_val & (y == e)] >= empty_cos).mean()),
        "nonempty_kept": float((to_empty[is_val & (y != e)] < empty_cos).mean()),
        "train_gap": [float(hi), float(lo)],
    }

    # Pairs of labelled non-empty crops in the same frame.
    def pairs(mask):
        sims, same = [], []
        idx = np.flatnonzero(mask & (y != e))
        by_row: dict[int, list[int]] = {}
        for i in idx:
            by_row.setdefault(int(rows[i]), []).append(int(i))
        for members in by_row.values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    i, j = members[a], members[b]
                    if crop[i] == crop[j] and y[i] == y[j]:
                        continue  # the same crop twice says nothing about the threshold
                    sims.append(float(v[i] @ v[j]))
                    same.append(y[i] == y[j])
        return np.array(sims), np.array(same)

    s_tr, same_tr = pairs(is_train)
    s_va, same_va = pairs(is_val)
    best, equal_cos = -1.0, 0.9
    for t in np.linspace(0.3, 0.99, 139):
        p = same_tr[s_tr >= t].mean() if (s_tr >= t).any() else 0
        r = (s_tr[same_tr] >= t).mean()
        f1 = 2 * p * r / (p + r) if p + r else 0
        if f1 > best:
            best, equal_cos = f1, float(t)
    hit = s_va >= equal_cos
    precision = float(same_va[hit].mean()) if hit.any() else 0.0
    recall = float(hit[same_va].mean())
    report = {
        "labels": names, "crops_labelled": len(lab), "val_identification": round(acc, 4),
        "per_class_val": per_class, "empty_cos": round(empty_cos, 4), **empty_val,
        "equal_cos": round(equal_cos, 4), "val_pairs": len(s_va),
        "val_same_pairs": int(same_va.sum()), "equality_precision": round(precision, 4),
        "equality_recall": round(recall, 4),
        "gate": {"identification>=0.98": acc >= 0.98, "precision>=0.99": precision >= 0.99,
                 "recall>=0.99": recall >= 0.99},
    }  # fmt: skip
    (table / "thresholds.json").write_text(
        json.dumps({"equal_cos": equal_cos, "empty_cos": empty_cos,
                    "report": report}, indent=1))  # fmt: skip
    np.save(table / "empty_vector.npy", means[e])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
