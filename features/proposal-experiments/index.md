# Proposal Experiments (Milestone)

**Kind:** experiment. **Status:** built and tested locally (2026-11-03);
**nothing launched**. Every run waits for the user's review of the modules
([review-guide.md](./review-guide.md)), then for its own cost quote and
go-ahead (AGENTS.md, "Spending money is a decision").

This document is the canonical statement of what the milestone runs. The
dated history is in [status.md](./status.md). The code's table of the
experiments is [`mcgnn/proposal.py`](../../src/mcgnn/proposal.py), and they
are launched from [`mcgnn/modal_proposal.py`](../../src/mcgnn/modal_proposal.py).

## Question

The team's proposal (Final_Project_Proposal, 2026-11-03), hypothesis 2: is
a graph representation of Qwen's reasoning, read by a GNN, better than
mapping the same information to the action head through a fully connected
transformer, within the budget? And do the command nodes alone suffice
(the (a) ablations)?

## The experiments

| # | Arm (`qwen_fusion`) | View (`graphs.views`) | What it tests (the proposal) | Built |
|---|---|---|---|---|
| 1 | `patch_transformer` | `none` | a transformer from the DINOv3 patches to the action head, no graph | new module (`patch_fusion`) and view; evaluation without Qwen |
| 2 | `qwen_dense` | `full` | a fully connected transformer over the graph's nodes, edges ignored | E5's arm A |
| 2a | `qwen_dense` | `commands` | 2 with the command nodes only | existing view (E5's test 2 view) |
| 3 | `qwen_dense` | `full_phrases` | 2 with each command head merged with its arguments | new view |
| 3a | `qwen_dense` | `phrases` | 3 with the command nodes only | E5's test 1 |
| 4 | `qwen_json` | `full_json` | a fully connected transformer over the graph as one JSON document | new arm and view |
| 4a | `qwen_json` | `commands_json` | 4 with the command nodes only | new view |
| 5 | `qwen_gat` | `full` | a four-layer GAT over the environment graph | new arm |
| 5a | `qwen_gat` | `commands` | 5 with the command nodes only | new arm, existing view |

Shared by every experiment, unchanged from E5's runs
([e5-results](../system2-graph/e5-results/index.md), "Setup"):

- **Data:**
  - DINOv3 ViT-L features;
  - 15.3 hours of training footage (kill 51%, craft 30%, mine 19%);
  - zombie clips excluded from training.
- **Training:**
  - E5's recipe (`modal_e5.e5_config`): 12 epochs, batch 64, seed 0;
  - 4 rounds of message passing;
  - one H100 per arm.
- **Qwen:**
  - Qwen3.5-9B at the pinned revision, instruct decoding;
  - its graph annotation of the training clips (stage 3, table `d0ad0ece…`).
- **Evaluation** (`proposal.EVALUATION`):
  - sheep and zombie, 30 trials each, each in its own world (the same worlds
    for every arm);
  - **600-tick episodes**, with successes within the published 300-tick cap
    reported from the same trials;
  - no command history, 8 simulators, every trial on video.
- **Parameters:**
  - every arm's graph module has graph transformer B's parameter count
    (36.25M), within 0.02%;
  - the plain transformer, GAT and JSON arms widen their feed-forward layers
    to reach it (`qwen_fusion.matched_ffn_width`);
  - the whole policy is about 60.5M, as in E5.

## What each evaluation records

The experiments are too costly to repeat for data that was not kept (user,
2026-11-03). Every evaluation therefore keeps, for all 60 trials:

| File | What | Size per evaluation |
|---|---|---|
| `videos/<task>-<trial>.mp4` | every tick at 20 fps (`videos_per_task` 30: all trials) | about 150 MB |
| `frames/<task>-<trial>.npz` | every decision step's frame, **lossless**, exactly as the policy and Qwen received it | about 2 GB (6,000–7,000 steps at about 0.3 MB) |
| `steps.jsonl` | per step: the Qwen tick read, the action summary, **every tick's whole action**, and the policy's **sampled button class, its probability and entropy, and the camera distribution's entropy and top probability** | a few MB |
| `graphs.jsonl` | per Qwen tick: both raw answers, memory in and out, the belief graph, the chosen commands, the slots, the menu | about 6 MB |
| `world.jsonl` | per step: the simulator's **position, view, health, food, menu, held item, and the game's cumulative statistics** (kills by mob, blocks mined, damage dealt and taken, **deaths**, pickups, items used); nearby mobs when the game reports them | a few MB |
| `results.jsonl`, `results.json`, `summary.json`, `record.json` | outcomes, rates and intervals, settings, code version, seeds, cost | small |

- **Cost of the additions:** none measurable.
  - Everything is read from what each step already returns.
  - The frames are compressed on a thread while the worker launches its
    next game: 1.5 s per full trial.
  - Storage is within Modal's free 1 TiB.
- **What the frames make possible:**
  - **The policy, replayed on its exact inputs.** The frames give the
    DINOv3 features, `graphs.jsonl` gives the graphs, and the seeds are
    recorded. Attention weights, activations, probes and counterfactual
    graphs can then be computed later on a small GPU, with no simulator and
    no Qwen. No replay tool is built yet.
  - **Qwen's exact images.** They are rebuilt from the frames, the tick's
    `frame_steps` and its slots.
- **Not kept:**
  - the game's chat (deaths come from the `deaths` statistic instead);
  - the voxel grid (large, and not needed);
  - attention weights, which are recoverable by the replay above.
- **Not yet verified:** the simulator's `info` fields were read from
  MineStudio's source, not from a running game. The container's Java is 21
  and the game needs 8, so no game could run here. The first evaluation's
  `world.jsonl` is checked against its expected outputs as soon as it lands
  (`pos` and the statistics present; `health` and `mobs` if the game sends
  them).

## Decisions (user, 2026-11-03)

| Decision | Where it is implemented |
|---|---|
| Run experiments 1–5 and the (a) ablations; skip every (b) ablation (beliefs only) | `proposal.EXPERIMENTS` |
| Evaluate to 600 ticks | `proposal.EVALUATION["max_steps"]` |
| Train every arm on the current code (with the loss fix `3b72750`); reuse no E5 run | `proposal.py` docstring; `TRAINED` starts empty |
| Split the cost: use $40 of the teammate's credits; the user covers the rest | "Budget" below |
| The teammate's workspace has a payment method (added by the teammate) | needed for its GPU functions (status.md of system2-graph, 2026-10-18) |
| Skip the paid timing run; check the cost estimates against the first results as they land | "Budget" below |
| Run nothing until the user has reviewed every module built | [review-guide.md](./review-guide.md) |
| Keep every piece of data a later analysis could need, at no added cost; all 30 trials on video | "What each evaluation records"; `evaluation.worker`, `evaluation.agent` |
| Success is a kill within the 600-tick episode; kills by tick 300 are also counted, for comparison with published numbers only | `proposal.EVALUATION` comment; the evaluation's `successes` and `successes_within_published` |
| Experiment 1 is another transformer over the same patches, with the other experiments' parameter count, feeding the action head in the graph module's place | `patch_fusion.PatchTransformer` (review-guide.md, Part A) |
| Parameter counts are matched between all experiments, and no parameter is wasted | `PolicyConfig.used_parameters_only`; `qwen_fusion.matched_ffn_width` |
| A JSON document numbers nodes that share a label | `json_document.node_names` |
| The JSON arm reads Qwen3-Embedding's contextual output for every token of the document, plus the `<\|endoftext\|>` summary token, post-processed as every other arm's vectors (L2-normalised final hidden states) | `text_embedding.Embedder.token_states`, `graphs.json_vectors` |
| Experiment 1's module gives the action heads one vector per step, as every module does | `patch_fusion.PatchTransformer` (the action token's output) |

## The agent's interpretations, awaiting the user's review

These turn the proposal's words into mechanisms. None is decided until the
user confirms it.

1. **Experiment 1** (the user's design, 2026-11-03; first built as arm A's
   module with no Qwen node, which left 16.8M of its parameters unused):
   `patch_fusion.PatchTransformer`, in the graph module's place.
   - The agent's choices: arm A's round structure (4 rounds, two token
     types with their own norms and feed-forwards); every patch updated in
     each round; the last round updating the action alone.
   - It has no task signal. No E5 arm has a task token; the task reaches
     System 1 only through Qwen's nodes. So this policy cannot tell sheep
     from zombie, and that is part of what experiment 1 measures.
   - It is evaluated without Qwen (`stages.evaluate.NO_QWEN`).
   - Compute: all 577 tokens pass through its feed-forwards each round,
     where experiment 2's module passes about 10 nodes. Its training
     probably costs 2–3× experiment 2's, an estimate to check on the first
     run.
2. **Experiment 3 merges each head with its arguments, keeping everything
   else** (`views._merge_arguments`).
   - The merged node is the one test 1's `phrases` view makes.
   - Edges that touched an argument move to its head.
   - An argument with no head is kept as written.
3. **Experiment 4's document** (`graphs.json_document`):
   - **Format:** a JSON list of `[source, edge, target]` triples covering
     Qwen's edges, the screen's edges and the edges into the action. Each
     node is written as `"<type>: <text>"`. Slot links are left out, as arm
     2 does not read them.
   - **Length:** triples take 61% of the tokens of the form with keys. Over
     the training ticks, a document is 259 tokens on average and 989 at
     most (`scripts/json_lengths.py`).
   - **Example**, the full view at step 10 of training clip `6xx-048017`
     (a sheep clip; one triple per line here, one JSON list in the document):

     ```
     ["task: kill sheep", "has_part", "subgoal: attack sheep"]
     ["subgoal: attack sheep", "targets", "object: sheep"]
     ["subgoal: attack sheep", "needs", "object: wooden axe"]
     ["location: in front", "location_of", "object: sheep"]
     ["direction: right", "direction_of", "command: turn camera"]
     ["direction: up", "direction_of", "command: turn camera"]
     ["location: in front", "guides", "command: turn camera"]
     ["screen", "shows", "object: sheep"]
     ["screen", "shows", "object: wooden axe"]
     ["screen", "shows", "location: in front"]
     ["subgoal: attack sheep", "informs", "action"]
     ["object: sheep", "readout", "action"]
     ["object: wooden axe", "readout", "action"]
     ["command: turn camera", "controls", "action"]
     ["command: jump", "controls", "action"]
     ["command: sprint", "controls", "action"]
     ```

     Its commands view (experiment 4a) keeps the two `direction_of`
     triples, a `shows` triple from the screen to each command, and the
     three `controls` triples.
   - **Labels repeated in a tick** are numbered ("command: click #2"; user,
     2026-11-03): 7.0% of training ticks had two nodes of one label.
   - **Token vectors** (user, 2026-11-03): the other arms' recipe at every
     token. That is Qwen3-Embedding's final hidden state over the whole
     document, L2-normalised; the `<|endoftext|>` summary token's vector is
     the recipe's vector of the document.
     - They are computed once for the training table (`node_vectors.npy`,
       about 35 GB for the full view and 10 GB for the commands view; about
       $0.30–0.50 of L4 time in `e5_graphs`).
     - At evaluation, each tick's document is embedded live.
   - **Positions:** a learned position embedding (2,048 positions; longer
     documents are cut, keeping the summary token). A token has no type or
     kind.
4. **Experiment 5 is PyTorch Geometric's `GATConv`**, the GAT the proposal
   cites, along B's relations.
   - One convolution per relation, 8 heads, no self-loops (each round's
     residual keeps a node's state).
   - **A GAT reads an edge's label only through its attention score**, and
     scores are normalised over a node's incoming edges of one relation. A
     node with one incoming Qwen edge therefore ignores that edge's label.
     That holds for 38% of Qwen's own edges in training (measured
     2026-11-03).
     - B adds the label into the message itself.
     - Changing this would be a GAT variant, not the cited GAT.
     - A test pins the property
       (`test_the_gat_reads_an_edge_type_only_where_edges_compete`).
5. **Parameter matching** (review-guide.md, Part A):
   - **Yardstick:** E5's graph transformer B, as trained (36,250,624
     parameters).
   - **Matched widths:** each module's feed-forward width is chosen to
     reach it: patch transformer 4,464, plain transformer 4,317, JSON 4,244,
     GAT 2,962.
   - **Every parameter is used** (`used_parameters_only`):
     - E5's dense arms created edge features they never read (0.53M);
     - every E5 module updated its nodes in the last round, which nothing
       read afterwards. In B that was 5.0M of 36.25M, whose used parameters
       were 31.26M.
     - The proposal's modules build neither.
6. **Graph tables:** experiments 2, 2a, 3a and 5/5a read the tables E5
   trained on (`E5_VIEW_GRAPHS`): the same annotation, and code unchanged
   for those views. The new views' tables are built from the same annotation
   on first need (`modal_e5._view_graphs`, about $0.01 each).

## Budget

The quote of 2026-11-03 (status.md), with the user's split:

| | Estimate | Billed to |
|---|---|---|
| 9 trainings: 1, 2, 2a, 3 and 3a about $3 each; 5 and 5a about $5; 4 and 4a $4–10 | $33–47 | user |
| 6 Qwen evaluations, about $6.10 each, plus Qwen's fetch and image builds (about $0.50) | about $37 | teammate (within $40 of credits) |
| the other 2 Qwen evaluations | about $12.20 | user |
| experiment 1's evaluation (no Qwen) | about $1.80 | user |
| **Total** | **about $84–98** | user about $47–61 (the $30 monthly credits first) |

- **How the split works.** Training runs where the features are (the
  user's Volume, about 190 GB). An evaluation on the teammate's workspace
  needs only the policy and its graph table, which `scripts/copy_to_workspace.py`
  copies and checks for free.
- **Not yet decided:** which 6 evaluations run on the teammate's workspace.
  It does not change the results: the code, images and GPU types are the
  same on both.
- **Checking the estimates.** The first trainings and evaluations are
  compared against these figures before the rest launch (user, 2026-11-03).
- **Records.** `scripts/run_inventory.py` reads both workspaces and counts
  a copied record once.

## Commands (after the review and a go-ahead)

```bash
# Training, on the user's workspace:
MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET" \
  uv run modal run --detach src/mcgnn/modal_proposal.py::train --experiments 1,2,5
# Record each key in proposal.TRAINED, then, for an evaluation on the teammate's workspace:
python scripts/copy_to_workspace.py <train key>
MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID_2" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET_2" \
  uv run modal run src/mcgnn/modal_e5.py::e5_fetch_qwen   # once
MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID_2" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET_2" \
  uv run modal run --detach src/mcgnn/modal_proposal.py::evaluate --experiment 5
```

A cloud session needs the Modal proxy setup first
([modal-from-cloud-session.md](../../research/compute-infrastructure/modal-from-cloud-session.md)).
