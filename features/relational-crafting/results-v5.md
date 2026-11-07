# Results, run tag v5 (2026-11-07): the experiment's first clean result

Parent: [index.md](./index.md). v5 differs from [v4](./results-v4.md) in one
thing only: the output slot's code is empty or OTHER
(`items.Items.output_rule`). Data, arms, seeds, training, evaluation
protocol and layouts are unchanged.

## Protocol

- 5 arms (C8) × 3 training seeds, trained on the 34 training recipes (C9, C10).
- Evaluation in MineStudio 1.1.6 on Modal CPU containers:
  - held-out recipes: 20 trials each;
  - seen recipes: 2 trials each;
  - layout seed `500000 + k`, the same for every arm (matched trials);
  - at most 14 decisions per trial; "stuck" ends a trial.
- 4 setup failures, all set up on retry (0 setup errors left).
- The oracle: 172 of 172, from v4 on the same layouts. It does not read item
  codes, so v5's change cannot affect it.
- Cost of the v5 evaluation: $2.53.

## Success (pooled over 3 seeds; Wilson 95%)

| Arm | Held-out | Seen |
|---|---|---|
| 1 GPS, no position | 0/300 (0–1.3%) | 0/216 |
| 2 GPS + slot identifier | 166/300, 55% (50–61%) | 106/216, 49% |
| 3 GPS + GINEConv | 176/300, 59% (53–64%) | **134/216, 62%** |
| 4 TransformerConv | 45/300, 15% (11–20%) | 39/216, 18% |
| 5 JSON sequence | **199/300, 66%** (61–71%) | 115/216, 53% |
| oracle | 100/100 | 72/72 |

Per seed (held-out / seen success rate):

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 2 | 0.53 / 0.43 | 0.53 / 0.50 | 0.60 / 0.54 |
| 3 | 0.37 / 0.49 | 0.79 / 0.74 | 0.60 / 0.64 |
| 4 | 0.18 / 0.17 | 0.09 / 0.14 | 0.18 / 0.24 |
| 5 | 0.61 / 0.44 | 0.71 / 0.64 | 0.67 / 0.51 |

Per held-out recipe (pooled, of 60):

| Recipe | Arm 2 | Arm 3 | Arm 4 | Arm 5 |
|---|---|---|---|---|
| diamond pickaxe | 50 | 49 | 0 | 48 |
| wooden pickaxe | 21 | 15 | 0 | 36 |
| golden shovel | 51 | 53 | 38 | 40 |
| iron helmet | 44 | 22 | 0 | 45 |
| stone hoe | **0** | **37** | 7 | 30 |

Exact McNemar tests on matched trials (trials won only by one arm):

| Recipes | Comparison | Wins | p |
|---|---|---|---|
| held-out | arm 5 vs arm 2 | 61–28 | 0.0006 |
| held-out | arm 5 vs arm 3 | 59–36 | 0.024 |
| held-out | arm 3 vs arm 2 | 61–51 | 0.40 |
| seen | arm 3 vs arm 2 | 50–22 | 0.0013 |
| seen | arm 3 vs arm 5 | 44–25 | 0.030 |
| seen | arm 5 vs arm 2 | 27–18 | 0.23 |

Arm 4 loses to every other learned arm (p < 0.001) and arm 1 crafts nothing.

v4 → v5, held-out / seen crafts:

| Arm | Held-out | Seen |
|---|---|---|
| 2 | 187 → 166 | 103 → 106 |
| 3 | 131 → 176 | 123 → 134 |
| 4 | 41 → 45 | 53 → 39 |
| 5 | 158 → 199 | 112 → 115 |

The output-slot fix mostly helped the arms that read structure (3 and 5).

## Reading (agent's; for the user's review)

- **Against the criterion fixed in advance, not "promising".** The graph arms
  (3, 4) do not craft ≥ 80% of seen recipes: GINE reaches 62%. On held-out
  recipes they do not beat arms 2 and 5: GINE ties the slot-identifier
  transformer (arm 2, p = 0.40) and loses to the JSON arm (p = 0.02).
- **Where structure helps:**
  - the GINE graph arm is the best on **seen** recipes, significantly ahead of
    both arm 2 and arm 5;
  - it alone crafts the held-out **stone hoe** reliably (37/60 against 0/60
    for arm 2);
  - the JSON arm, which also receives the graph's edges but as a document,
    generalises best overall.
  - Positions alone (arm 2) are not enough for stone hoe at all.
- **Arm 4 is limited by connectivity, not depth.** Its 4 rounds cover every
  finite path (longest 4 hops in training, 3 in validation), but 93% of node
  pairs are in different components: inventory slots have no adjacency edges
  (C6) and empty slots no equality edges. In 51% of decisions the move's
  source and target are disconnected, so only the shared head compares them.
  Arms 1–3 add global attention, and arm 5 reads the whole document.
- **Seeds vary widely** (arm 3: 37–79% held-out), and every learned arm is far
  from the oracle. Validation move accuracy is 90–95%, but a trial needs 6–11
  decisions without a mistake; most failures are endings (stopping early, or
  refilling cells) rather than wrong shapes.

## Costs

| Item | Cost |
|---|---|
| Modal billing for the experiment's apps, 2026-11-06–07 (`modal billing report`, 14 apps) | **$10.83** |
| The user's cap | $10 |

The cap was exceeded by **$0.83**. My running estimates missed:

| Missed cost | Amount |
|---|---|
| The stopped first v4 evaluation | $0.81 |
| A launch without the Hugging Face secret | $0.21 |
| Training discarded for the slot leak (v2) and the iron/gold codebook (v3) | about $1.25 |

Nothing more has been launched.

Records: `outputs/crafting/eval/v5/` locally, `/crafting/eval/v5/` on the
Volume (trials, captioned videos, `results.json`); the tables come from
`scripts/crafting_results.py`.
