# Proposal Experiments 1–7: Parameters and Results

Parent: [index.md](./index.md). Primary records: [../proposal-experiments/index.md](../proposal-experiments/index.md)
(design), [../proposal-experiments/status.md](../proposal-experiments/status.md) (dated log),
[../proposal-experiments/review-guide.md](../proposal-experiments/review-guide.md) (architecture),
[../vpt-graph-finetune/lessons.md](../vpt-graph-finetune/lessons.md) (findings), `src/mcgnn/proposal.py`
(`TRAINED`, `EVALUATED`: keys and counts). Runs: 2026-11-03 to 2026-11-04.

Citations are `file:line` relative to the repository root unless shortened:
`PI` = features/proposal-experiments/index.md, `PS` = …/status.md, `RG` = …/review-guide.md,
`LS` = features/vpt-graph-finetune/lessons.md, `RJ`/`RM` = features/run-inventory/runs.jsonl / runs.md
(regenerated 2026-11-11).

## Question

- **Hypothesis 2 of the team's proposal** (PI:15-19): "is a graph representation of Qwen's
  reasoning, read by a GNN, better than mapping the same information to the action head
  through a fully connected transformer, within the budget? And do the command nodes alone
  suffice (the (a) ablations)?"
- **The key contrast** (PI:41-45): experiments 2 and 5 read the same tokens with the same kind
  of rounds, and 5 adds the structure. Because parameters are matched, 5's MLPs are narrower
  (5,688 hidden units against 6,530).
- **No success threshold or acceptance criterion was recorded for any proposal experiment.**
  E5's pre-registered rule ("B or C beats A by more than the spread over at least two seeds")
  is the closest antecedent ([e5.md](./e5.md)). Every proposal experiment used one training seed
  (`src/mcgnn/proposal.py:81`, `SEED = 0`).
- The proposal document itself is not in the repository.

## Shared setup

### Data

- DINOv3 ViT-L features of GameWAM `vpt_event` clips: 15.3 h of training footage, 51% kill,
  30% craft, 19% mine (PI:51-54).
- Extraction keys `b9ddf4c6…`, `812311e6…`, `5f1cae0f…`.
- **Zombie clips excluded from training**, so the zombie is a held-out task.
- Split by player: **10,119 training windows, 1,390 validation, 325 held out** (PS:425; RJ, `n_train`).
- 261 training windows of 150 steps (30 s) were added on 2026-10-14 (PS:600-601).
- Qwen annotation table, stage 3 `d0ad0ece…`: 11,834 clips, 66,653 ticks, 647,903 nodes.
  Of those, 66,361 training ticks have a graph (PI:67-68; PS:30).
- **DINOv3 CLS token** as the first token (new in these experiments):
  - keys `b025823e…`, `e438e51e…`, `1b3ec6c9…`;
  - steps 136,341 / 140,377 / 44,905;
  - re-encoded patches equal the cache, share 1.0 (PS:386-389).

### Base model (RG:18-38)

- Width d = 512, 8 heads. Decisions at 5 Hz, 4 game ticks each.
- Inputs: CLS plus 576 patch tokens (18 × 32 grid, 1,024-d each), one linear projection, learned
  positions.
- **Base transformer** (`TransformerRouter`): 2 layers, pre-norm, ReLU, dropout 0.1,
  feed-forward 2,048, over [CLS, 576 patches].
- **Fabric** (the arm under test): returns one vector per decision step.
- **Action head:** a 4-layer causal TransformerEncoder over 16 steps, then per tick
  - an 8,641-way button classifier,
  - a 121-way camera classifier ("joint").
- Every fabric is built from PyG `GPSConv` (`BiasedGPSConv`, LayerNorm per token, dropout 0.1)
  (RG:40-54).
- Experiments 6 and 7 have **no base transformer** (`qwen_fusion.NO_ROUTER_ARMS`).

### Parameter matching

- Every fabric is matched to E5 arm B's count, **36,250,624** (`fabrics/__init__.py`,
  `TARGET_PARAMETERS`), through its MLP width, within one unit per round.

| Fabric | MLP width | Fabric parameters | Whole policy | Experiments |
|---|---|---|---|---|
| `gps_patches` | 7,812 | 36,248,592 | 60,497,486 | 1 |
| `gps_graph` | 6,530 | 36,251,144 | 60,500,038 | 2, 2a, 3, 3a |
| `gps_json` | 6,403 | 36,251,660 | 60,500,554 | 4 |
| `gps_structure` | 5,688 | 36,249,024 | 60,497,914 | 5, 5a |
| `tconv_temporal` | not recorded | — | 60,501,562 | 6 |
| `gps_dual` | graph 5,001; vision 2,048 | — | 60,499,422 | 7 |

Sources: RG:60-65; RJ (`n_params`); PI:336-337, 432.

### Qwen graphs

- **Model:** Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, vLLM 0.30.0, instruct
  decoding, on its own H100. The prompts, parser and schema are E5's.
- **At evaluation:**
  - Qwen answers every 5 decision steps (1 s): `system2_period_steps 5`;
  - no command history: `system2_history_ticks 0`.
- **Text vectors:** `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614…`, 1,024-d, frozen.
- **Views** (`src/mcgnn/graphs/views.py`):

  | View | What the policy reads |
  |---|---|
  | `full` | Qwen's belief and command graph as written |
  | `commands` | the command subgraph only; the screen linked to each command head |
  | `phrases` | one node per command head, its arguments merged into its text |
  | `full_phrases` | the full graph with heads merged with their arguments, beliefs kept |
  | `full_json` / `commands_json` | `full` / `commands` written as one JSON document of `[source, edge, target]` triples |
  | `beliefs` | the belief graph only, with no command and no belief nodes typed command/direction/manner |
  | `none` | no Qwen node |

- **Training graphs carry hindsight commands,** written from the next second's footage and the
  game's record of keys (LS:52-56). Validation losses of arms that read commands are therefore
  not evidence about the policies.

### Training (identical for 1–5a unless noted)

- **E5's recipe:** 12 epochs, batch 64, seed 0, 4 rounds in every fabric, one H100 per arm
  (PI:62-65).
- **Resolved config** (RJ):

  | Setting | Value |
  |---|---|
  | `lr` | 3e-4 |
  | `weight_decay` | 0.04 |
  | `warmup_steps` | 100 |
  | `min_lr_fraction` | 0.1 |
  | `grad_clip` | 1.0 |
  | `window_steps` | 16 (3.2 s) |
  | `camera_head` | joint |
  | `cls_token` | true |
  | `task_dropout` | 0.1 |
  | `target_drop` / `target_shift` | 0.15 / 0.5 |
  | `instructions` | false |
  | `exclude_events` | `kill_entity:zombie` |
  | `graph_layers` | 4 |

- Micro-batch 16, except experiment 1 (4), 4 (8) and 7 (8). The gradient is the same.
- float32, TF32 not set. 3 h hard stop per training.
- All arms trained after the loss fix (`3b72750`). **No E5 run was reused.**
- **Known limitation, not fixed (user's decision):** one 16-step window per clip per epoch. The
  30 s windows are 14% of the footage but 2.6% of the samples (PS:595-616).

### Evaluation protocol (`proposal.EVALUATION`)

- **Tasks:** `kill_entity:sheep` and `kill_entity:zombie` (zombie held out of training).
- **Trials:** 30 per task, each in its own world, the same worlds for every arm.
- **Budget:** 600 ticks (30 s).
  - Success is a kill of the target mob within the budget.
  - Kills by tick 300 (the published cap) are reported from the same trials.
- **Sampling:** evaluation seed 0, temperature 1.0, camera temperature none, instruction
  guidance 1.0, varied worlds.
- **Hardware:** 8 simulators on L4; Qwen live on an H100. Experiment 1 runs without Qwen.
- Successes were checked against the game's `kill_entity` statistic for 1, 4, 5a and 7
  (60/60 agree each).

## Arms

| Exp | Fabric : view | What it tests (PI:27-39) |
|---|---|---|
| 1 | `gps_patches` : none | "a transformer from the DINOv3 patches to the action head, no graph". Qwen not used. No task signal: it cannot tell sheep from zombie. |
| 2 | `gps_graph` : full | "a fully connected transformer over the graph's nodes and edges, without their connectivity". Tokens: action, screen, Qwen's nodes, one token per edge; a `PatchReader` cross-attends to the patches each round. |
| 2a | `gps_graph` : commands | 2 with the command nodes only |
| 3 | `gps_graph` : full_phrases | 2 with each command head merged with its arguments |
| 3a | `gps_graph` : phrases | 3 with the command nodes only |
| 4 | `gps_json` : full_json | "a fully connected transformer over the graph written as one JSON document". Tokens are Qwen3-Embedding's contextual states plus learned positions (2,048). Documents average 259 tokens; 99th percentile 528. |
| 4a | `gps_json` : commands_json | **never trained or evaluated** (budget); only its table was built |
| 5 | `gps_structure` : full | 2 plus structure: GINEConv local conv; RWSE (16) and 8 Laplacian eigenvectors with eigenvalues; per-head attention biases (shortest-path distance, direction, Graphormer path encoding); a patch-reading bias. A known-answer test: 5 can tell "attack → sheep, avoid → zombie" from the swap; 2 cannot. |
| 5a | `gps_structure` : commands | 5 with the command nodes only |
| 6 | `tconv_temporal` : full | PyG `TransformerConv` per relation (HeteroConv, 8 heads); no base transformer; no patch → action edge; temporal edges to the graph 5 steps back (recurrent); 50% command dropout in training. Several changes at once, for budget. |
| 7 | `gps_dual` : beliefs | Experiment 1's patch fabric (vision) plus a GPS over belief tokens (RWSE concatenated); action nodes summed; no command nodes |

## Results

Kills of the target mob, 30 trials per task.

- The first number is within 600 ticks; parentheses give kills by tick 300.
- Intervals are Wilson 95%, within 600 ticks.
- Every count was **recomputed from each evaluation's `results.jsonl`** (2026-11-11) and equals
  the record. 0 trials errored in any run.

| Exp | Arm | Sheep | Sheep 95% | Zombie (held out) | Zombie 95% | Both /60 | Both 95% | Best val. loss* |
|---|---|---|---|---|---|---|---|---|
| 1 | patches, no graph, no Qwen | 7 (6) | 0.12–0.41 | 26 (15) | 0.70–0.95 | 33 | 0.42–0.67 | 6.098 |
| 2 | graph tokens, full | 13 (13) | 0.27–0.61 | 14 (10) | 0.30–0.64 | 27 | 0.33–0.58 | 5.765 |
| 2a | graph tokens, commands | 13 (12) | 0.27–0.61 | 11 (8) | 0.22–0.54 | 24 | 0.29–0.53 | 5.664 |
| 3 | graph tokens, full phrases | **17 (14)** | 0.39–0.73 | 18 (11) | 0.42–0.75 | **35** | 0.46–0.70 | 5.768 |
| 3a | graph tokens, phrases | 14 (13) | 0.30–0.64 | 14 (12) | 0.30–0.64 | 28 | 0.35–0.59 | 5.649 |
| 4 | JSON document, full | 14 (11) | 0.30–0.64 | 21 (13) | 0.52–0.83 | **35** | 0.46–0.70 | 5.825 |
| 4a | JSON, commands | not run | | | | | | |
| 5 | graph structure, full | 12 (11) | 0.25–0.58 | 14 (11) | 0.30–0.64 | 26 | 0.32–0.56 | 5.758 |
| 5a | graph structure, commands | 12 (12) | 0.25–0.58 | 16 (11) | 0.36–0.70 | 28 | 0.35–0.59 | 5.601 |
| 6 | TransformerConv, temporal | 0/4 | 0.00–0.49 | 0/4 | 0.00–0.49 | 0/8, stopped | 0.00–0.32 | 5.969 |
| 7 | dual, beliefs only | 0 (0) | 0.00–0.11 | 7 (6) | 0.12–0.41 | 7 | 0.06–0.22 | 6.082 |

\* Validation losses of arms reading commands use hindsight commands (leaky), so they are not
comparable with 1 and 7, and not evidence about play (LS:70-72: 7's 6.082 is about 1's 6.098,
yet 7 killed 7 mobs against 33).

### Paired exact McNemar tests

These were computed 2026-11-11 from the stored per-trial results; **none was in the records**.

- Each pair of arms played the same worlds.
- The counts are worlds won by only the first arm / only the second; p is the exact two-sided
  value, within 600 ticks.
- No correction for multiple comparisons.
- None of these tests was fixed in advance.

| Pair | What it isolates | Sheep | Zombie | Both |
|---|---|---|---|---|
| **5 vs 2** | **graph structure (the proposal's hypothesis 2)** | 4 / 5, p = 1.00 | 6 / 6, p = 1.00 | **10 / 11, p = 1.00** |
| 5a vs 2a | structure, commands only | 4 / 5, p = 1.00 | 10 / 5, p = 0.30 | 14 / 10, p = 0.54 |
| 2a vs 2 | commands only vs full graph (unstructured) | 4 / 4, p = 1.00 | 4 / 7, p = 0.55 | 8 / 11, p = 0.65 |
| 5 vs 5a | full vs commands (structured) | 3 / 3, p = 1.00 | 5 / 7, p = 0.77 | 8 / 10, p = 0.82 |
| 3 vs 2 | merging arguments into heads | 7 / 3, p = 0.34 | 7 / 3, p = 0.34 | 14 / 6, p = 0.12 |
| 3a vs 2a | merging, commands only | 6 / 5, p = 1.00 | 7 / 4, p = 0.55 | 13 / 9, p = 0.52 |
| 3 vs 3a | full phrases vs phrases | 7 / 4, p = 0.55 | 9 / 5, p = 0.42 | 16 / 9, p = 0.23 |
| 3 vs 5 | merged set model vs structured graph | 7 / 2, p = 0.18 | 7 / 3, p = 0.34 | 14 / 5, p = 0.064 |
| 4 vs 2 | JSON document vs node/edge tokens | 7 / 6, p = 1.00 | 10 / 3, p = 0.092 | 17 / 9, p = 0.17 |
| 1 vs 2 | patches only vs graph tokens | 2 / 8, p = 0.11 | **14 / 2, p = 0.004** | 16 / 10, p = 0.33 |
| 1 vs 5 | patches only vs graph structure | 5 / 10, p = 0.30 | **13 / 1, p = 0.002** | 18 / 11, p = 0.27 |
| 7 vs 1 | dual (beliefs) vs patches only | **0 / 7, p = 0.016** | **1 / 20, p < 0.001** | **1 / 27, p < 0.001** |

### Behaviour, as recorded

- **Experiment 1** (PS:454-460):
  - 60/60 agree with the game's kill statistic;
  - one zombie trial ended in the agent's death, and one sheep trial killed a horse;
  - "This policy has no task signal … It attacks what is near, which the zombie, an attacker,
    makes easy."
- **Deaths in zombie trials** (PS:558-562): 1 (exp. 1), 8 (exp. 4), 11 (exp. 5a). Not recorded
  for the others.
- **Experiment 6** (PS:676-683), stopped after 8 of 60 trials:
  - forward on 68–98% of steps, attack on 31–75%;
  - damage dealt in 3 of 8 trials;
  - button entropy 2.13 against experiment 5's 2.00 nats, camera entropy 3.70 against 3.34;
  - "no bug found. Which of the bundled changes … is responsible is not known."
  - At the other arms' rate (about 40%), 0 of 8 has a chance of about 2%.
- **Experiment 7** (PS:707-712):
  - first 8 worlds: 1/8 against 4–5/8 for the other arms on the same worlds;
  - moved forward on 3% of steps; hotbar keys on 4% (others 1–2%);
  - an empty hand on most steps of 6 of 8 trials; button entropy 1.25.
- **Rollouts, the user's reading** (LS:31-42):
  - "Every arm that kills simply attacks whatever mob is nearby; when the target leaves the view
    and other mobs are in frame, those get attacked instead. No arm selects the tasked mob."
  - "Experiment 1's zombie score comes from spamming attack with basic tracking while the zombie
    walks up to the player."
  - "Experiment 6 walks around and hits random things."
  - "Experiment 7 simply does not walk."

## Findings as recorded (LS:44-75; the labels "fact" and "reading" are the records')

1. **"The training data teaches attacking."** The counts are a fact; their effect on behaviour is a
   reading.
2. **"The training commands leak the answer."** They are written from the next second's footage
   and the game's keys; at evaluation Qwen chooses them without seeing ahead (early sample: exact
   agreement 1 tick in 100). Commands-only arms equal full-graph arms.
3. **"Graph structure did not help on these tasks."** 5 vs 2: 26 vs 27. The likely reason recorded:
   the graphs are small and unambiguous. This is a reading; the frequency of ambiguity has not been
   counted.
4. **"Merging attributes into their node helps a set model"** (experiment 3). "A structure test must
   give the set baseline that merging too."
5. **"Vision needs its direct path"** (experiment 6), and removing commands without a substitute
   removes movement (experiment 7).
6. **"Validation loss does not predict play."**
7. Per-world unions of two arms measure luck, not complementary skill (an agent's error,
   withdrawn).

- On 2026-11-04 the direction changed to fine-tuning the pretrained VPT policy with
  graph-conditioned data (PS:716-722).

## Run keys and costs (record estimates; the bill is in [costs.md](./costs.md))

| Exp | Training key | Train $ | Train time | Eval key | Eval workspace | Eval $ (Qwen $) |
|---|---|---|---|---|---|---|
| 1 | `af2de5e7…` | 15.27 | 2 h 27 min | `67e282cd…` | yours (`nicbk`) | 0.81 (no Qwen) |
| 2 | `b14bd792…` | 3.70 | 36 min | `06ed9295…` | teammate's | 18.74 (1.77) |
| 2a | `29a53133…` | 3.01 | 29 min | `6e8711a2…` | teammate's | 16.31 (9.82) |
| 3 | `3ade494b…` | 3.41 | 33 min | `b5572ff9…` | teammate's | 11.38 (6.10) |
| 3a | `781230a4…` | 3.06 | 29 min | `4e4cf17a…` | teammate's | 9.09 (3.29) |
| 4 | `a8b4a547…` | 12.22 | 1 h 50 min | `5d85ea3c…` | teammate's | 11.06 (4.12) |
| 5 | `33eeb044…` | 4.31 | 41 min | `4dbad5ed…` | teammate's | 18.70 (1.79) |
| 5a | `a473ede7…` | 3.29 | 32 min | `7b13d3a0…` | teammate's | 9.71 (3.50) |
| 6 | `f51b12d8…` | 6.98 | 67 min | `0ac62c05…` (partial, no record) | yours | not recorded |
| 7 | `e48d7a2c…` | 9.62 | 90 min | `aca8aa12…` | teammate's | 8.78 (6.13) |

- **GPU:** every training run requested an H100 (`resources.gpu`). The device actually used
  (`environment.gpu_name`, checked 2026-11-12) was an **H200 for experiments 1 and 5**, as the
  status log says, and an H100 for every other arm.
- **The teammate's evaluation costs count from the first attempt's start, waiting included,
  so they overstate** (PS:569-571).
- Other user-side stages:
  - CLS extraction $3.46;
  - graph tables $1.63 (computed from RM).

## Deviations, bugs and caveats (dated in PS)

- **One training seed per arm.** E5's two-seed rule was not applied.
- **Evaluations interrupted and resumed** (2026-11-03): a reclaimed cloud container, then
  coordinator time limits.
  - **A resume bug overwrote finished trials:** 42 of experiment 4's, 22 of 5a's, 35 of 2a's and
    1 of 3's.
  - 4 and 5a reran from trial 0; 2a reran all 60.
  - In 4's and 5a's directories the per-step logs hold both attempts; take the last entry per
    (task, trial). The stored `results.jsonl` files each hold 60 trials (checked 2026-11-11).
- **Engineering faults:**
  - every training first died building its policy (PyG imported under `torch.device("meta")`
    on torch 2.8.0), about $1.20;
  - experiment 4 crashed in validation (CUDA illegal memory access), about $2;
  - the teammate's evaluations were blocked by DINOv3's gated licence until fixed, $0.38.
- **Code versions differ across runs** (records' `code_tree`):
  - trainings `d8be3130` (1, 2, 2a, 5, 5a), `e532825c` (4), `b16f833e` (3, 3a), `a01df299` (6),
    `1512490c` (7);
  - evaluations `1e247e87` (1), `b16f833e` (4, 5a), `71386d22` (2, 2a, 3, 3a, 5), `1512490c` (7).
- **Experiment 6** changed the architecture and the graph together, for budget. In it, about
  4.2M parameters (7%) get no gradient (`past_action → action` attention weights).
- **Experiment 7's** training ran over its quote ($9.62 against $6–8); the user kept it running.
- The JSON document leaves out slot links (an open point).
