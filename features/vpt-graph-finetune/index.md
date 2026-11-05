# VPT Fine-Tuned on Graph-Conditioned Data (Direction, 2026-11-04)

**Kind:** experiment programme. **Status:** design decided by the user in a
review (2026-11-04 to 2026-11-05); **nothing built or launched.**
This file is the canonical statement of the design; the discussion behind it
is in [analysis.md](./analysis.md).

The evidence it builds on: [lessons.md](./lessons.md) (experiments 1–7);
prior VPT conditioning results: [prior-work.md](./prior-work.md); where longer,
more diverse data can come from: [data-sources.md](./data-sources.md).
**Scratched (user, 2026-11-05):** terrain route planning as the graph's job,
and the waypoint follower for it. The offline probe behind it gave the planners
the whole map at once, so it did not test the real, partially observed task;
record in [route-probe.md](./route-probe.md). Still valid from it: the simulator
check (position, voxels, terrain commands, VPT-2x loading) and the finding that
VPT's own play gives almost only straight-ahead hindsight goals.
The goal below was revised in the review: no format can *require* a GNN
(analysis.md), so the claim is sample efficiency and generalisation.

## Goal (the user's words, 2026-11-04)

A highly sample-efficient way for System 1 to learn three behaviours jointly
— **chasing and attacking a specific mob** (not other mobs in frame), **mining**,
and **crafting** — where System 2 specifies an objective as a graph that System
1 follows, and where **the graph's structure is what makes learning efficient**:
a permutation-invariant graph learning module must give gains that neither a
plain transformer over the graph's nodes and edge tokens, nor a sequence
transformer over a JSON form of the graph (nodes in random order), can match.
The course requires PyG and a real graph-ML method (`high-level-research/course-requirements.md`).

## Decisions

Who: the user. When: 2026-11-04 (direction), 2026-11-04 to 2026-11-05 (review).

### The setup

| # | Decision | Status |
|---|---|---|
| 1 | System 1 is **pretrained VPT** (OpenAI's Minecraft policy, 128×128 input, 20 Hz), **not STEVE-1**. The checkpoint the agent suggested: `rl-from-foundation-2x` (STEVE-1 found it the best start). The user agreed to start from VPT "as you suggest" (2026-11-05) | not built |
| 2 | **STEVE-1's method is repeated with the graph in place of its goal**: an encoder's goal vector, through an affine map, is added to each frame's ResNet output before VPT's transformer | not built |
| 3 | **LoRA** on VPT's transformer lets it learn to respond to that vector (user, 2026-11-05); the ResNet and VPT's own weights stay frozen, so the ResNet outputs can be cached | not built |
| 4 | VPT's 128×128 input is accepted, on the condition that VPT crafts at it: checked, it crafts through the GUI ([prior-work.md](./prior-work.md)) | — |
| 5 | Training graphs are written by the local, self-hosted Qwen in bulk | not built |
| 6 | Evaluation calls a cloud model (Fireworks AI) for System 2, accepted as approximate though it differs from the model that wrote the training graphs | not built; model not chosen |
| 7 | Money is very limited | — |

### The arms (all on the same data size, same LoRA, same injection point)

| # | Arm | Status |
|---|---|---|
| 8 | Set function: GPS with no positional encoding and no conv, over the graph's node and edge tokens | not built |
| 9 | A sequence transformer over the graph as **JSON text with nodes in random order** (not TokenGT; user, 2026-11-05) | not built |
| 10 | TransformerConv along the graph's edges | not built |
| 11 | GraphGPS with positional encoding and a local conv | not built |
| 12 | A text summary of the task and beliefs written by the VLM, embedded, the policy reading its contextualised token embeddings | not built |
| 13 | Prior approaches re-run on the same limited data: STEVE-1's own goal (a MineCLIP embedding) through decision 2. **The agent's interpretation** of "we repeat the VPT method" (2026-11-05): no ROCKET-style arm | not built; to confirm |
| 14 | VPT alone, on the chosen evaluations: the first baseline | not run (about $1, quote first) |

### Data and evaluation

| # | Decision | Status |
|---|---|---|
| 15 | The 4.8 s kill clips (ending at the kill) are poor signal: the data must be **highly diverse**, even if small, and cover chasing a specific mob over longer than the final kill without attacking others in frame, mining, and crafting | not built ([data-sources.md](./data-sources.md)) |
| 16 | All three tasks are evaluated: chasing and attacking a specific mob, mining, crafting | not built (the harness has `craft_item:crafting_table`, `kill_entity:sheep`, `kill_entity:zombie` only) |
| 17 | The graph is informative and well structured; it does not artificially split information to handicap set functions (merging attributes into their node is valid and every arm gets it) | not designed |
| 18 | No leakage: training graphs carry nothing the evaluation graphs cannot (lessons.md, finding 2) | not built |
| 29 | **No command nodes** in the graph (user, 2026-11-05): VPT has already learned its motor policy, and generated commands would only add confusion. The graph holds the task and beliefs (entities, their locations, inventory and recipe state); this also removes the hindsight-command leak (lessons.md, finding 2) | not built |

### Risk mitigations (proposed by the agent, accepted by the user, 2026-11-05)

| # | Mitigation | Status |
|---|---|---|
| 19 | **Windows where vision alone does not give the answer**: two or more candidates in view (mobs; ores beside stone); the goal names the one the player interacted with later (hindsight), the others are non-targets in the graph | not built |
| 20 | **Goal dropout and classifier-free guidance** as STEVE-1: the goal vector dropped with probability 0.1 in training; at inference logits = (1+λ)·with-graph − λ·without-graph (STEVE-1: best near λ = 5–7) | not built; λ not chosen |
| 21 | **Start exactly at VPT**: the injection's affine map and LoRA's B matrices are zero-initialised | not built |
| 22 | **The counterfactual-goal gate**: on held-out clips with two candidates in view, swapping the goal to the other must move the predicted camera and attack toward it; pass thresholds fixed before training; an arm that fails gets no online evaluation | not built; thresholds not set |
| 23 | **Location in the graph**: each entity node carries its screen position as an attribute; per-layer gated cross-attention only if the gate fails; a ROCKET-style mask last | not built |
| 24 | **Small LoRA** (rank about 8–16, attention layers only); split by player; **held-out combinations** (mob pairs, block types, recipes never seen in training); a learning curve at two data sizes (about 25% and 100%); a goal-input-only ablation (no LoRA) on the best arm | not built |
| 25 | **Closed vocabulary** (entity names from the game's registry, fixed edge types); random node drop and location noise in training; a cloud-vs-local graph agreement check on a few hundred training frames before any evaluation | not built |
| 26 | **Movement metrics** (forward rate, turning, distance) against VPT alone, offline then online, with a pass bar fixed in advance | not built |
| 27 | **One primary comparison written before running**: the best graph arm against the best non-graph arm on held-out distractor worlds, paired by world | not written |
| 28 | **Stages, cheapest first, each paid one quoted first**: 0 harness tasks, counterfactual test, movement metrics, LoRA fit (free); 1 VPT alone; 2 data windows, Qwen annotation, ResNet cache; 3 one graph arm and the text arm, gated by 22 and 26; 4 the remaining arms, evaluation, learning curve | stage 0 not started |

## Not decided by anyone

- LoRA's exact rank and target layers; λ; the counterfactual and movement pass bars;
- the graph format for each task (node and edge types, the vocabulary), beyond
  decision 29;
- whether the released STEVE-1 checkpoint is evaluated as is, as a reference
  (agent's proposal, 2026-11-05: in stage 1, beside VPT alone);
- whether arm 12's summary is written in the same Qwen call as the graph
  (agent's proposal: yes, so both carry the same information);
- the data recipe: windows per task, the strata, the sizes of the two
  learning-curve points;
- which combinations are held out;
- the evaluation tasks and worlds (mining tasks, distractor worlds, which
  recipes), trials per task;
- the cloud model;
- the primary comparison's test;
- how VPT's every-tick 20 Hz acting fits the harness and how often Qwen is
  called.

## Free checks available before any money

1. Count exact input tokens per Qwen call from the logged prompts and images.
2. A data audit from the raw jsonl logs: per task family, how many windows
   with pursuit longer than about 10 s, how many block types and recipes.
3. Whether VPT's layers (in MineStudio) are plain `nn.Linear` that `peft`
   can wrap.
