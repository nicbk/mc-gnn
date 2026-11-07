# Results, run tag v4 (2026-11-07): confounded by the output slot's code

Parent: [index.md](./index.md). Recorded because it is a real, paid result; it
is **not** the experiment's answer. The output slot's code turned out to be
inconsistent (below), so v5 retrains and re-evaluates with that one change.

## Protocol

- 5 arms (C8) × 3 training seeds, trained on the 34 training recipes; RUN_TAG v4.
- Evaluation in MineStudio 1.1.6 on Modal CPU containers:
  - held-out recipes (C9): 20 trials each;
  - seen recipes: 2 trials each;
  - layout seed `500000 + k`, the same for every arm (matched trials);
  - at most 14 decisions per trial; "stuck" ends a trial.
- 0 setup errors left after retries (5 retried, all set up on the second try).
- The oracle: 172 of 172 crafted.
- Cost of the evaluation: $2.28 (plus the stopped first attempt).

## Success (pooled over 3 seeds; Wilson 95%)

| Arm | Held-out | Seen |
|---|---|---|
| 1 GPS, no position | 0/300 (0–1.3%) | 1/216 |
| 2 GPS + slot identifier | **187/300, 62%** (57–68%) | 103/216, 48% |
| 3 GPS + GINEConv | 131/300, 44% (38–49%) | **123/216, 57%** |
| 4 TransformerConv | 41/300, 14% (10–18%) | 53/216, 25% |
| 5 JSON sequence | 158/300, 53% (47–58%) | 112/216, 52% |
| oracle | 100/100 | 72/72 |

Per seed, held-out:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 2 | 75 | 60 | 52 |
| 3 | 27 | 54 | 50 |
| 4 | 6 | 17 | 18 |
| 5 | 27 | 72 | 59 |

Per held-out recipe (pooled, of 60):

| Recipe | Arm 2 | Arm 3 | Arm 4 | Arm 5 |
|---|---|---|---|---|
| diamond pickaxe | 39 | 34 | 0 | 35 |
| wooden pickaxe | 43 | 2 | 0 | 27 |
| golden shovel | 52 | 50 | 41 | 36 |
| iron helmet | 44 | 26 | 0 | 43 |
| stone hoe | 9 | 19 | 0 | 17 |

Exact McNemar tests on matched trials (trials won only by one arm):

| Recipes | Comparison | Wins | p |
|---|---|---|---|
| held-out | arm 2 vs arm 3 | 92–36 | < 0.001 |
| held-out | arm 2 vs arm 5 | 64–35 | 0.005 |
| held-out | arm 3 vs arm 5 | 39–66 | 0.011 |
| seen | arm 3 vs arm 2 | 44–24 | 0.02 |
| seen | arm 3 vs arm 5 | 38–27 | 0.21 |

## What it showed, and why v4 is not the answer

- **Against the criterion fixed in advance:** no arm reached 80% on seen
  recipes, and the graph arms were not better on held-out ones. On held-out
  recipes the non-graph arm 2 was best, ahead of the JSON arm 5 and then GINE,
  arm 3. On seen recipes GINE was best.
- **Failures were mostly at the end.** Of the failed trials, 65% (arm 2), 55%
  (arm 3), 42% (arm 5) and 26% (arm 4) had filled every grid cell the recipe
  needs, and most of those never took the output.
- **The cause:** in the dataset, a crafted item in the output slot is coded as
  its material (iron swords as iron ingots, golden hoes as sticks), and a
  held-out recipe's output was never seen. So whether the craft is ready had no
  consistent signal, and the output got spurious equality edges.
- **v5 changes one thing:** the output slot's code is only empty or OTHER
  (`items.Items.output_rule`). Everything else is identical: data, arms,
  training, seeds, evaluation protocol and layouts.
- **Shapes differ in difficulty** (pooled over arms 2–5, seen recipes):
  shovels 74%, boots 68%, helmets 67%, axes 34%, pickaxes 44%, hoes 23%,
  swords 19%. Sword failures typically refill the same column after a
  correct first pass.

Records: `outputs/crafting/eval/v4/` locally and `/crafting/eval/v4/` on the
Volume (trials, videos, `results.json`); `scripts/crafting_results.py`
reproduces the tables.
