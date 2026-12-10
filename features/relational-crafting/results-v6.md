# Results, run tag v6 (2026-11-07): relational structure wins when placement is relative

Parent: [index.md](./index.md). Decisions C12–C16. Earlier runs: [v5](./results-v5.md),
[v4](./results-v4.md).

## What changed from v5

1. **Arm 4** is TransformerConv with typed candidate edges between every inventory,
   hotbar and held node and every grid cell, both ways (C12).
2. **Arms 6 and 7**: arm 3 (GPS + GINEConv) plus a per-head attention bias per grid
   offset (6), or plus RWSE (7) (C13).
3. **Placement augmentation** in training: every valid shift and left-right mirror
   (C14). Without it, every recipe sat at the same cells in all 3,066 episodes.
4. **Grid codes from the replay** in training: perceived grid crops were wrong at the
   cell about to be filled in 15% of decisions (`train._replayed_grid`).
5. **3 held-out folds × 5 seeds** (arm 1: 1 seed per fold) (C15):
   - fold 0: golden shovel, iron helmet, stone hoe;
   - fold 1: diamond shovel, golden helmet, iron chestplate, leather boots, stone axe;
   - fold 2: diamond hoe, golden boots, iron sword, leather chestplate, stone pickaxe;
   - diamond and wooden pickaxes in every fold (absent from the data).
6. **Evaluation**, per run, on the fold's held-out recipes and half the seen recipes
   (alternating by seed), in two conditions:
   - **empty grid**: 5 trials per held-out recipe, 1 per seen recipe;
   - **shifted start** (C14): the executor places the recipe's first material item at
     a shifted or mirrored cell, then the policy continues; 4 trials per held-out
     recipe and 1 per seen recipe that has more than one placement.

Everything else is unchanged: data, item codes, sizes (~794k parameters per arm),
4,000 steps, seeds' generators, the harness. 96 evaluation containers ran; there were
no setup errors left after retries. The oracle crafted all of its trials, in every
fold and condition (313 stored trials, recounted 2026-12-10; this line first said 290).

## Success rate (mean over folds, recipes and seeds; 95% bootstrap over seeds and recipes)

| Arm | Held-out, empty grid | Seen, empty grid | **Held-out, shifted start** | **Seen, shifted start** |
|---|---|---|---|---|
| 1 GPS, no position | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 GPS + slot identifier (no connectivity) | 0.77 [0.70, 0.84] | **0.85** [0.82, 0.87] | 0.49 [0.29, 0.68] | 0.52 [0.41, 0.64] |
| 3 GPS + GINEConv | 0.78 [0.70, 0.86] | 0.82 [0.79, 0.85] | 0.71 [0.60, 0.81] | **0.87** [0.81, 0.92] |
| 4 TransformerConv + candidate edges | **0.79** [0.71, 0.86] | 0.83 [0.80, 0.86] | 0.70 [0.56, 0.82] | 0.85 [0.80, 0.90] |
| 5 JSON sequence | 0.69 [0.61, 0.77] | 0.83 [0.80, 0.86] | 0.72 [0.61, 0.83] | 0.84 [0.77, 0.91] |
| 6 GINE + offset bias | 0.77 [0.69, 0.84] | 0.80 [0.77, 0.84] | 0.70 [0.58, 0.81] | 0.86 [0.81, 0.92] |
| 7 GINE + RWSE | 0.78 [0.70, 0.85] | 0.82 [0.79, 0.85] | **0.74** [0.61, 0.86] | 0.85 [0.81, 0.90] |

Difference from arm 2, with a 95% bootstrap interval (arm 2's seeds and the other
arm's resampled independently, recipes jointly):

| Arm | Held-out, empty | Seen, empty | Held-out, shifted | Seen, shifted |
|---|---|---|---|---|
| 3 GINE | +0.01 [−0.04, 0.06] | −0.03 [−0.07, 0.01] | **+0.22** [0.02, 0.44] | **+0.35** [0.21, 0.48] |
| 4 TransformerConv + candidate edges | +0.02 [−0.02, 0.06] | −0.02 [−0.06, 0.02] | +0.21 [−0.01, 0.44] | **+0.33** [0.20, 0.46] |
| 5 JSON | **−0.08** [−0.16, −0.01] | −0.02 [−0.06, 0.02] | **+0.23** [0.01, 0.46] | **+0.32** [0.18, 0.46] |
| 6 GINE + offset bias | −0.00 [−0.05, 0.04] | −0.05 [−0.09, −0.00] | **+0.21** [0.03, 0.39] | **+0.34** [0.20, 0.47] |
| 7 GINE + RWSE | +0.01 [−0.06, 0.06] | −0.03 [−0.07, 0.01] | **+0.25** [0.04, 0.46] | **+0.33** [0.20, 0.46] |

## Reading (agent's; for the user's review)

- **On an empty grid, structure does not matter.** Every arm with positions or
  connectivity crafts 77–79% of held-out recipes and 80–85% of seen ones. The
  non-graph arm 2 is as good as or slightly better than the graph arms. The data's
  canonical placement makes absolute slot identity sufficient.
- **When the pattern must continue from where it already is, relational structure
  wins by 21–35 points.** Arm 2 drops to about 50%; every arm that reads the grid's
  connectivity stays at 70–74% (held-out) and 84–87% (seen):
  - the GNNs (3, 4, 6, 7);
  - and the JSON arm (5), which reads the same edges as a document.

  The intervals exclude 0 for all of them except arm 4 on held-out recipes, whose
  lower end is −0.01. This is the user's C3 hypothesis: relative position matters
  more than absolute position once placements vary. Arm 2 saw the same augmented
  placements in training, but with absolute slot identifiers and no connectivity it
  does not continue a shifted pattern reliably.
- **The candidate edges fixed TransformerConv.** It went from 15% (v5, held-out,
  empty grid) to 79%, level with the GPS arms. Its v5 failure was connectivity, as
  measured.
- **Positional encodings add nothing on top of GINE.** The offset bias (arm 6) and
  RWSE (arm 7) are within noise of arm 3 in every condition (all differences ≤ 0.04,
  intervals overlapping). The grid's direction-typed edges already break its
  symmetries.
- **Seed variance is much smaller on the empty grid.** Arm 2's per-seed held-out
  rates on fold 0 are 72–80% (v5: 52–75% on a single fold). The likely cause is the
  replayed grid codes, which removed the training-only label noise at target cells.
  It cannot be separated from the other v6 changes. Shifted starts still vary more by
  seed: their intervals are wider.
- **The graph's cost:** on the empty grid the graph arms are 2–5 points below arm 2
  on seen recipes; only arm 6's interval excludes 0. JSON is 8 points worse on
  held-out recipes there.
- **Not met:** gate 4. Validation move accuracy fell to 0.82–0.86 for every learned
  arm (v5: 0.90–0.95). Validation uses canonical placements only, and the same 4,000
  steps now cover about 3 placements per recipe.

## Costs (Modal billing, `modal billing report`)

| Item | Cost |
|---|---|
| Training, 93 runs | $5.34 |
| Evaluation, 96 runs (each run's own estimate summed: $6.57) | $7.04 |
| **v6 total** | **$12.38** |
| Experiment total so far | **$23.21** |
| Limit (user, 2026-11-07: $10 cap + $13 more) | $23.83 |

Records: `outputs/crafting/eval/v6/` locally and `/crafting/eval/v6/` on the Volume
(trials, captioned videos, `results.json`); `scripts/crafting_results_v6.py`
reproduces the tables.
