# Relational Crafting: Data Record for the Final Report

Parent: [../index.md](../index.md). **Kind:** data record for the final report (due 2026-12-11).
It holds facts, parameters and results with their sources, and **no report prose**.
**Compiled:** 2026-12-10, from the run tag v6 data only; no new runs.

## Where everything is

| What | File |
|---|---|
| LaTeX tables (compile-checked; arm names set once in `arm-names.tex`) | [latex/](./latex/) |
| Code citations (permalinks to commit `c39e0ee`, the commit that trained and evaluated v6) | [crafting-code-references.bib](./crafting-code-references.bib) |
| The script that computes every result table from the stored trials | `scripts/crafting_report.py` (reuses `scripts/crafting_results_v6.py`'s bootstrap) |
| GIFs of the training data: dataset footage beside the policy's input, per decision | [media/](./media/README.md) (`scripts/crafting_training_gifs.py`) |
| Design decisions C1–C16 (who decided what, when) | [../index.md](../index.md) |
| Earlier iterations | [../results-v4.md](../results-v4.md), [../results-v5.md](../results-v5.md), [../results-v6.md](../results-v6.md) |
| What the dataset and simulator turned out to contain | [../data-findings.md](../data-findings.md) |

**Inputs, fetched from the Modal Volume on 2026-12-10** (free reads; local copies under
`outputs/crafting/`, git-ignored):

| What | Volume path | Count |
|---|---|---|
| Trials | `/crafting/eval/v6/<run>/<group>/trials.jsonl` | 384 files, 7,243 trials, 0 setup errors |
| Evaluation configs | `/crafting/eval/v6/<run>/args.json` | 96 (93 learned runs + 3 oracle runs) |
| Training records | `/crafting/runs/v6/<run>/policy.json` | 93 |
| Decision table | `/crafting/table/` (`build.json`, `decisions.npz`, `codes.npy`, `items.json`) | — |

**Reproduction check:** `scripts/crafting_results_v6.py` on these trials reproduces the
results-v6.md table. Every rate, interval and difference matches to 0.01; one difference
(JSON, seen, empty grid) reads −0.01 against the record's −0.02, a rounding difference.

## Setup in brief (details in the LaTeX tables and the design record)

- **Task:** craft a named tool or armour piece in Minecraft's 3×3 crafting-table GUI, its
  ingredients scattered in the inventory.
- **Action:** a policy outputs a move edge (source slot → target slot) or stop, and a fixed
  executor clicks it (C5). The mouse motor policy is not learned; every click in the data is
  at a slot centre.
- **Observation:**
  - each of the 47 nodes is a slot crop: 9 grid cells, the output, 27 inventory slots, 9
    hotbar slots, and the held stack;
  - each crop is encoded by frozen DINOv3 ViT-L/16 (CLS token; crop upscaled ×7);
  - a node's feature is its item code's mean vector: 6 materials, sticks, empty, or OTHER.
- **Graph (C6):**
  - grid cells are joined to their 8 neighbours, each edge typed by its offset (8 types);
  - each grid cell has an edge to the output;
  - slots holding the same item are joined by equality edges;
  - the TransformerConv arm also has candidate edges between every player slot and every grid
    cell;
  - inventory and hotbar slots have no adjacency edges.
- **Goal:** the task text's frozen Qwen3-Embedding vector, projected and added to every node.
- **Head (shared by every arm):** a source-or-stop score per node, then a target score per
  slot given the source.
- **Training:**
  - behaviour cloning on scripted demonstrations of 34–36 recipes per fold;
  - placement augmentation: every shift and mirror of the recipe's cells;
  - 4,000 steps, batch 64, AdamW 3e-4.

| Arm | Code name | Encoder | Slot identity | Connectivity |
|---|---|---|---|---|
| 1 | `gps_plain` | GraphGPS, no local conv | none (role only) | edge types as tokens, unjoined |
| 2 | `gps_slot_ids` | GraphGPS, no local conv | one-hot slot identifier | edge types as tokens, unjoined |
| 3 | `gps_gine` | GraphGPS + GINEConv | none | message passing along edges |
| 4 | `tconv_cand` | TransformerConv + candidate edges | none | attention along edges |
| 5 | `json` | sequence transformer over the graph as a document | slot names | edges written as triples |
| 6 | `gps_gine_offset` | arm 3 + per-head bias per grid offset | none | as 3, plus relative-position bias |
| 7 | `gps_gine_rwse` | arm 3 + random-walk encodings | none | as 3, plus RWSE |

Every policy has about 910k parameters (909,699–910,387). Width 128, 4 heads, 4 rounds; the MLP
width is matched per arm.

## What was fixed before the runs (design record, 2026-11-06)

- **Gates:** parser 100%; oracle ≥ 95%; item identification ≥ 98%; validation move
  accuracy ≥ 90% (arm 1 exempt).
- **"Promising":** the graph arms (3, 4) craft ≥ 80% of seen recipes and clearly more held-out
  recipes than arms 2 and 5 (empty grid).
- **"No graph advantage":** arms 2 or 5 generalise as well.
- **"Too hard":** every arm fails the held-out recipes.
- **Shifted start, the folds and the seeds** were decided on 2026-11-07, after v5 and before v6
  (C14, C15).

## Results (v6; tables in [latex/](./latex/))

**Main table** (`results-main.tex`, `results-vs-slot-ids.tex`): every trial; mean over folds,
recipes and seeds; 95% bootstrap over seeds and recipes.

| Arm | Held-out, empty | Seen, empty | Held-out, shifted | Seen, shifted |
|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 (slot IDs) | 0.77 | 0.85 | 0.49 | 0.52 |
| 3 GINE | 0.78 | 0.82 | 0.71 | 0.87 |
| 4 TConv | 0.79 | 0.83 | 0.70 | 0.85 |
| 5 JSON | 0.69 | 0.83 | 0.72 | 0.84 |
| 6 offset | 0.77 | 0.80 | 0.70 | 0.86 |
| 7 RWSE | 0.78 | 0.82 | 0.74 | 0.85 |
| oracle | 95/95 | 104/104 | 40/40 | 74/74 |

**Against the pre-registered reading:**
- **Empty grid:** the graph arms (3, 4) craft ≥ 80% of seen recipes (0.82, 0.83), but not
  clearly more held-out recipes than arm 2 (+0.01, +0.02; intervals include 0). They do beat
  arm 5 there (JSON 0.69). By the criteria fixed before the runs, the empty-grid result is
  "no graph advantage" against arm 2.
- **Shifted start:** every arm that reads the grid's connectivity (3, 4, 5, 6, 7) beats arm 2
  by +0.21 to +0.25 (held-out) and +0.32 to +0.35 (seen). The intervals exclude 0, except arm
  4 held-out, whose lower end is −0.02.

**Distractor split** (post hoc, 2026-12-10; `results-distractors.tex`,
`results-vs-slot-ids-clean.tex`):
- 34% of layouts (54 of 159 distinct recipe × layout seeds) hold 1–2 distractor stacks, the same
  layouts for every arm.
- **Without distractors:**
  - every arm with positions crafts held-out recipes on the empty grid at 0.94–1.00;
  - on the shifted start the graph arms reach 0.85–0.88 against arm 2's 0.59 (differences
    +0.26 to +0.29), and on seen shifted +0.34 to +0.37.
- **With distractors:**
  - held-out success falls to 0.34–0.47 on the empty grid for every arm, the oracle still
    crafting all of them;
  - in the 635 failed distractor trials, 289 moved the distractor stack, and 328 stopped early
    without touching it.
- **Training-data cause:** ~~9.6% of training episodes (294 of 3,066) start with an unknown
  (OTHER) item in a player slot~~, against 34% of evaluation layouts.
  - **Superseded 2026-12-11 (checked by eye):** 294 counts episodes whose first decision has
    a player slot *coded* OTHER. Of those 294:
    - **118 (3.8% of 3,066)** show a real non-ingredient item;
    - 2 are ambiguous;
    - 174 show only blank slots or tooltip/pointer fragments that the codes read as OTHER.
  - Some distractors also read as known materials (e.g. string as iron, logs as planks), so
    OTHER undercounts them. Method and examples:
    [media/README.md](./media/README.md#check-behind-episode-7044-how-many-training-episodes-start-with-a-real-non-ingredient-item-2026-12-11).

**Per held-out recipe** (`per-recipe-held.tex`, `per-recipe-held-shift.tex`):
- diamond pickaxe (absent from the data) 57–72 of 75 for arms 2–7;
- wooden pickaxe 46–51 of 75.
- Leather chestplate is 10/25 for every learned arm: it fails exactly its 3 distractor layouts.
- On the shifted start, arm 2's worst recipes are diamond hoe 3/20, iron sword 3/20 and stone
  hoe 2/20. The graph arms (3, 4, 6, 7) score 12–19/20 on diamond hoe and 13–15/20 on stone hoe.

**How trials end** (`trial-endings.tex`):
- arm 2 fails mostly by getting stuck (165) or hitting the decision limit (89);
- the graph arms fail mostly by stopping early (105–151) and are stuck less (49–83).

**Training** (`arms-training.tex`):
- validation move accuracy 0.82–0.86 per learned arm (arm 1: 0.59);
- gate 4 (≥ 0.90) **not met in v6**. Validation uses canonical placements only, and the
  4,000 steps are spread over about 3 placements per recipe.

## Iterations (for the method's history)

| Run tag | What changed | Held-out success (arms 2 / 3 / 4 / 5) | Status |
|---|---|---|---|
| v4 | first full run: 5 arms × 3 seeds, one fold | 0.62 / 0.44 / 0.14 / 0.53 | confounded: the output slot's item code was inconsistent |
| v5 | output-slot code fixed, nothing else | 0.55 / 0.59 / 0.15 / 0.66 | first clean result; arm 4's source and target were disconnected in 51% of decisions |
| v6 | candidate edges (arm 4), arms 6–7, placement augmentation, replayed grid codes, 3 folds × 5 seeds, shifted start | 0.77 / 0.78 / 0.79 / 0.69 (empty) | final |

## Costs (Modal's bill, read 2026-12-10)

| Item | Cost |
|---|---|
| Crafting app, 2026-11-06 (DINO encoding, gates, early runs) | $3.60 |
| Crafting app, 2026-11-07 (v4, v5, v6) | $19.61 |
| **Total billed** | **$23.21** (limit $23.83) |
| of which v6: 93 trainings / 96 evaluations | $5.34 / $7.04 |

Nothing was billed in December.

## Caveats for the write-up

- **Not end-to-end motor control:** a fixed executor turns move edges into clicks (C5).
- **Node features are item codes:** nearest-prototype classes of DINOv3 crop vectors (6
  materials, sticks, empty, OTHER), not raw DINO vectors. Raw crops leaked slot position
  through compression artefacts (an empty cell identified its slot in 84% of decisions).
- **Single canonical placement in the data:** every recipe in all 3,066 episodes sits at the
  same cells. Placement variety comes only from augmentation (and the shifted-start test).
- **The distractor split is post hoc.** It was made after seeing the per-recipe pattern, so
  treat it as an analysis, not a pre-registered test.
- **Seen-recipe rates per seed cover half the seen recipes** (alternating by seed), so seen
  intervals resample seeds only.
- **Gate 4 was not met in v6.**
- **Arm 1 has one seed per fold.**
- **The two pickaxes** are held out in every fold and absent from the dataset. Their shape
  fills the grid, so they are not in the shifted condition.
- **The oracle:** results-v6.md says it crafted "all 290" of its trials; the stored files hold
  313 oracle trials, all crafted.
