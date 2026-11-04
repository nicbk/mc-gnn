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

Every experiment's fabric is built from PyTorch Geometric's `GPSConv`
(`mcgnn.fabrics`; user, 2026-11-03). Each fabric sits between the shared base
transformer and the action head and gives the head one vector per step.

| # | Arm (`mcgnn.fabrics`) | View (`graphs.views`) | What it tests (the proposal) |
|---|---|---|---|
| 1 | `gps_patches` | `none` | a transformer from the DINOv3 patches to the action head, no graph |
| 2 | `gps_graph` | `full` | a fully connected transformer over the graph's nodes and edges, without their connectivity |
| 2a | `gps_graph` | `commands` | 2 with the command nodes only |
| 3 | `gps_graph` | `full_phrases` | 2 with each command head merged with its arguments |
| 3a | `gps_graph` | `phrases` | 3 with the command nodes only |
| 4 | `gps_json` | `full_json` | a fully connected transformer over the graph written as one JSON document |
| 4a | `gps_json` | `commands_json` | 4 with the command nodes only |
| 5 | `gps_structure` | `full` | 2's graph transformer told the graph's structure (local message passing, structural encodings, attention biases) |
| 5a | `gps_structure` | `commands` | 5 with the command nodes only |
| 6 | `tconv_temporal` | `full` | a graph transformer along Qwen's edges with no base transformer and no vision skip, over the current graph and the previous three (section "Experiment 6") |
| 7 | `gps_dual` | `beliefs` | a vision subsystem (experiment 1's GPS over the CLS and patches) and a graph subsystem over Qwen's beliefs with no command, their action nodes summed (section "Experiment 7") |

Experiments 2 and 5 read the same tokens with the same kind of rounds; 5 adds
the structure. That is the contrast the proposal's hypothesis 2 asks about
(user, 2026-11-03). One more thing differs, because the parameter counts are
matched (user, 2026-11-03): 5's MLPs are narrower (5,688 hidden units against
6,530), so the structure's parameters come out of the MLPs' share. The architectures, step by step with their
code, are in [review-guide.md](./review-guide.md), Part A.

Shared by every experiment, unchanged from E5's runs
([e5-results](../system2-graph/e5-results/index.md), "Setup") except where marked:

- **Data:**
  - DINOv3 ViT-L features;
  - 15.3 hours of training footage (kill 51%, craft 30%, mine 19%);
  - zombie clips excluded from training.
- **New: DINOv3's CLS token** is the base transformer's first token, in
  place of a learned token (user, 2026-11-03).
  - The cached features kept only the 576 patches, so a separate stage
    re-encodes the same frames and keeps the CLS
    (`stages.cls_extract`; quoted in status.md).
  - It checks that the patches it re-encodes equal the cache before storing
    anything.
- **Training:**
  - E5's recipe (`modal_e5.e5_config`): 12 epochs, batch 64, seed 0;
  - 4 rounds in every fabric;
  - one H100 per arm.
- **Qwen:**
  - Qwen3.5-9B at the pinned revision, instruct decoding;
  - its graph annotation of the training clips (stage 3, table `d0ad0ece…`).
- **Evaluation** (`proposal.EVALUATION`):
  - sheep and zombie, 30 trials each, each in its own world (the same worlds
    for every arm);
  - **600-tick episodes**: success is a kill within them. Kills by tick 300,
    the published cap, are also reported from the same trials;
  - no command history, 8 simulators, every trial on video.
- **Parameters:**
  - every fabric has E5's graph transformer B's count (36,250,624) within
    0.01%, set through its MLP width (`fabrics.matched_width`);
  - every parameter is used, which a test checks by gradients.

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
| Evaluate to 600 ticks; success is a kill within them (kills by tick 300 also reported, for published comparisons only) | `proposal.EVALUATION`; the evaluation's `successes` and `successes_within_published` |
| Train every arm on the current code (with the loss fix `3b72750`); reuse no E5 run | `proposal.py` docstring; `TRAINED` starts empty |
| Split the cost: use $40 of the teammate's credits; the user covers the rest | "Budget" below |
| The night's limits: up to $50 on the user's workspace and $40 on the teammate's; a run in progress may pass its limit, but no new run starts past it (2026-11-03, night) | status.md |
| Train 3 and 3a on the user's workspace and evaluate them on the teammate's; the teammate's limit is now $50 (2026-11-03, 13:15 UTC) | `proposal.TRAINED`, status.md |
| The teammate's workspace has a payment method (added by the teammate) | needed for its GPU functions (status.md of system2-graph, 2026-10-18) |
| Skip the paid timing run; check the cost estimates against the first results as they land | "Budget" below |
| Run nothing until the user has reviewed every module built | [review-guide.md](./review-guide.md) |
| Keep every piece of data a later analysis could need, at no added cost; all 30 trials on video | "What each evaluation records"; `evaluation.worker`, `evaluation.agent` |
| DINOv3's CLS token, extracted over the existing training data, is the base transformer's first token | `features.cls`, `stages.cls_extract`, `modal_proposal.cls`; `PolicyConfig.cls_token` |
| Use PyG for every experiment: PyG's `GPSConv` in every fabric | `fabrics.layer.BiasedGPSConv` |
| Experiment 1: another transformer over the same patches, matched in parameters, one output vector per step | `fabrics.patches.PatchFabric` |
| Experiments 2–3a: the graph's nodes **and edges** as tokens, no connectivity, no positional encoding (so no order) | `fabrics.graph.GraphFabric` (`gps_graph`) |
| Experiment 5: a graph transformer, the same as 2's, told the structure. A GAT is not used. | `GraphFabric` (`gps_structure`) |
| Experiment 5's local conv: `GINEConv` | `GraphFabric.rounds` |
| Experiment 5's structure: random-walk return probabilities, Laplacian eigenvectors, shortest-path distance and direction biases, and Graphormer's path encoding; all only in experiment 5 | `graphs.structure`, `GraphFabric` |
| Parameter counts matched between all experiments; no parameter wasted | `fabrics.matched_width`; `tests/test_fabrics.py` |
| A JSON document numbers nodes that share a label | `json_document.node_names` |
| The JSON arm reads Qwen3-Embedding's contextual output for every token of the document, plus the `<\|endoftext\|>` summary token, L2-normalised as every other arm's vectors | `text_embedding.Embedder.token_states`, `graphs.json_vectors` |

## The agent's interpretations, awaiting the user's review

These turn the proposal's words into mechanisms. None is decided until the
user confirms it.

1. **Experiment 1** (`fabrics.patches.PatchFabric`):
   - the action token starts from the base transformer's output at the CLS
     position, plus a learned vector;
   - the patches get their screen offsets and a learned patch vector, as in
     every fabric;
   - GPS rounds with no local conv, every token updated.
   - It has no task signal: the task reaches System 1 only through Qwen's
     nodes, so this policy cannot tell sheep from zombie. That is part of what
     experiment 1 measures.
   - It is evaluated without Qwen (`stages.evaluate.NO_QWEN`).
   - Its compute is the heaviest of the plain arms: 577 tokens per step pass
     through each round, against about 33 in experiment 2.
2. **Experiment 3 merges each head with its arguments, keeping everything
   else** (`views._merge_arguments`).
   - The merged node is the one test 1's `phrases` view makes.
   - Edges that touched an argument move to its head.
   - An argument with no head is kept as written.
3. **Experiment 4's document** (`graphs.json_document`):
   - **Format:** a JSON list of `[source, edge, target]` triples covering
     Qwen's edges, the screen's edges and the edges into the action. Each
     node is written as `"<type>: <text>"`. Slot links are left out.
     - **Open, awaiting the user:** the reason given for leaving them out was
       that arm 2 did not read them, and arm 2 now does (one token per slot
       link, interpretation 4). So 4 and 2 differ there. Writing each as
       `["screen", "slot", "<its object>"]` would remove the difference. The
       documents' lengths and vectors would then need measuring and
       computing again (free, then part of the JSON tables' build).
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
4. **The graph tokens of experiments 2–3a and 5** (`graphs.structure`,
   `fabrics.graph`):
   - **Order:** the action, a **screen** token (the mean of the step's patch
     outputs plus a learned vector), Qwen's nodes, then one token per edge:
     Qwen's edges, the screen's edges to nodes, the slot links, and the edges
     into the action (System 1's `controls`, `informs`, `readout`).
   - **Edge tokens:** `text_proj(the edge's word) + kind(edge)`. A slot link,
     which has no word, gets a learned vector instead.
   - **Patches:** every fabric's tokens read the 576 patches by cross-attention
     after each GPS round (`fabrics.layer.PatchReader`). The patches are
     memory, never updated; GPSConv has no cross-attention of its own.
   - **Training-time detail:** PyG's `GPSConv` is used with per-token
     LayerNorm (`mode="node"`). Its default batch norm would mix a batch's
     steps, and its `layer_norm` default normalises over a whole graph.
5. **Experiment 5's structure** (`graphs.structure`, `GraphFabric`):
   - **Where it is computed:** on the token graph, where each edge token is
     joined to its source and its target, plus the screen vertex.
   - **Random walk:** PyG's `AddRandomWalkPE`, the exact return probability
     of a walk choosing uniformly among neighbours. Only the even steps 2–32
     are kept: the token graph is bipartite, so a walk returns only at even
     steps.
   - **Laplacian:** the 8 eigenvectors of the symmetric normalised Laplacian
     (PyG's `get_laplacian`, then `eigh`) with the smallest non-zero
     eigenvalues, and those eigenvalues.
     - Signs are flipped at random per graph in training, and not at
       evaluation.
     - Missing ones are zeros.
   - **How they combine:** the 16 + 16 values are concatenated, mapped by an
     MLP (Linear, ReLU, Linear) to 512, and added to the token's vector.
   - **Attention biases**, per head, shared by the 4 rounds:
     - the shortest-path distance (buckets 0–8, longer, unreachable);
     - the direction, for a node and its edge token;
     - Graphormer's path encoding: the edge tokens on the shortest path
       (up to 4), one learned weight per hop, averaged.
   - **Reading the patches:** a per-head bias by each token's distance to the
     screen, plus a learned bias between a slot's object (and its slot link)
     and the patches under the slot.
   - **Local conv:** `GINEConv` on the token graph in both directions, its
     edge feature a learned vector for each of the 4 directions.
   - **Known answer, tested** (`tests/test_fabrics.py`): "attack → sheep,
     avoid → zombie" against the swapped wiring. Experiment 2's fabric gives
     identical outputs for the two; experiment 5's does not.
6. **Parameter matching** (review-guide.md, Part A):
   - the yardstick is E5's graph transformer B as trained (36,250,624),
     computed at each model size;
   - each fabric's MLP width is set to reach it: patch 7,812, graph 6,530,
     JSON 6,403, structure 5,688;
   - GPSConv's local norm is not built where there is no local conv (it
     would be unused).
7. **Graph tables:**
   - experiments 2, 2a and 3a read the tables E5 trained on
     (`E5_VIEW_GRAPHS`): the same annotation, and code unchanged for those
     views;
   - experiment 5's are rebuilt with the encodings (`structure=True`, about
     4 min of CPU each, measured on the full table). Each must equal the same
     view's plain table in every array but the encodings, and it reuses that
     table's text vectors rather than embedding them again
     (`modal_e5.e5_graphs`, `texts_from`). So 5 and 2 read identical graphs
     and vectors;
   - the new views' tables are built from the same annotation on first need
     (`modal_e5._view_graphs`).
8. **The CLS token** (`features.cls`, `stages.cls_extract`, `mcgnn.policy`):
   - it is position 0 of DINOv3's final hidden states, after its final
     LayerNorm, as the patches are;
   - it is projected by the same linear layer as the patches, plus a learned
     position, in place of the learned token;
   - it is stored in the patches' int8 format, and quantised the same way
     live.

## Experiment 7 (decided 2026-11-04)

**Result (2026-11-04): sheep 0/30, zombie 7/30** (60 trials, the same worlds as
1–6; checked against the game's kill statistics). Worse than every other
evaluated arm. In its first 8 trials it moved forward on 3% of steps (experiment
1: 18%, 5: 75%), pressed hotbar keys twice as often as the others and held an
empty hand on most steps, so it fought mostly barehanded. Its leak-free
validation loss, 6.082, was about experiment 1's (6.098): the loss did not
predict play. Training key `e48d7a2c…`, $9.62. Details in status.md.

**Why** (the user): in experiment 1 the agent largely follows and tracks mobs
from the patches alone. The command nodes may give conflicting instruction:
they hold for a second (5 decision steps, 20 action ticks) while the actions
are finer, and in training they are written from the next second's footage.
And the policy should use the patches and the graph equally, instead of one
crowding the other out.

**Decisions (user, 2026-11-04):**

| Decision | Where it is implemented |
|---|---|
| No command nodes, in training and in evaluation | the `beliefs` view (`graphs.views`); the belief nodes Qwen itself typed as a command, direction or manner go too |
| Three action nodes: a vision action over the patches and CLS, a graph action over the belief nodes, and the step vector their unweighted sum | `fabrics.dual.DualFabric` |
| No separate base transformer: the vision action's GPS attends over the 577 tokens directly (design 1, "to stay close to experiment 1") | `qwen_fusion.NO_ROUTER_ARMS`; `DualFabric.vision` is experiment 1's `PatchFabric` |
| The vision subsystem is plain GPS (global attention), no structure and no local conv, at MLP width 2,048 | `fabrics.dual.VISION_WIDTH` |
| The DINOv3 tokens, the CLS included, flow into the graph nodes as the graph specifies | `DualFabric._reading` |
| The graph subsystem's only structure: RWSE, concatenated in its own channels, not added, so it cannot warp the text embeddings; no local conv, no other encoding | `DualFabric.forward` |
| 4 rounds in each subsystem | `modal_e5.E5_GRAPH_LAYERS` |
| Parameter-matched: the whole policy's count equals experiments 2–5's | `fabrics.matched_width` (the graph subsystem's width) |
| Then, working backwards, the same arm without RWSE as its baseline | not built yet |
| Counterfactual graphs (contrastive), a separate later experiment | not built |
| Go-ahead (2026-11-04): train on the user's workspace, evaluate on the teammate's ("I permit you to run eval on teammate's account"); quoted about $13–15 in all | status.md |
| The graph-table build may take another GPU when no L4 is free (2026-11-04, "allow another gpu"): experiment 7's table waited over an hour for an L4. Every earlier table used the L4; experiment 7 trains and evaluates against its own table's vectors, so it stays consistent with itself | `modal_e5.GRAPHS_GPUS`; the device is logged (`GRAPHS_DEVICE`) |

**The agent's interpretations, awaiting the user's review:**

1. **The vision action** starts from the projected CLS plus a learned vector, as
   experiment 1's action token starts from the CLS position; the 576 patches are
   the other tokens. The graph nodes read its final 577 tokens: the vision action
   (the contextualized CLS) and the patches.
2. **Reading:** a node Qwen linked "vision" to reads all 577 by cross-attention; a
   slot's object reads only the patches under its slot (not the CLS); every other
   token reads nothing. The graph action starts from a learned vector, and the
   screen token (Qwen's "vision" node) is a learned vector too, so neither carries
   the screen's content. Reading comes **before** each round's attention: read
   after it, the last round's reading could never reach the graph action (its
   reader got no gradient in the first build).
3. **The channels:** each graph token's feature is built at d − 16 = 496 wide
   (its text, type and kind projections), and the 16 raw return probabilities
   (steps 2–32, `graphs.structure`) fill the last 16 channels. They are not
   projected.
4. **The matched width** goes to the graph subsystem (5,001); the policy has
   60,499,422 parameters (experiment 2: 60,500,038).
5. **Micro-batches of 8 windows** (measured: about 69 GB of activations per 16).
6. Qwen still answers the command call at evaluation, so its beliefs are made
   exactly as for every other arm; the view drops the answer.
7. The view's graphs are built with the encodings (`structure=True`), from the
   same annotation as every other table.

## Experiment 6 (decided 2026-11-03, after the results of 1–5)

**Result (2026-11-03): stopped after 8 of 60 evaluation trials with no kill**
(sheep 0/4, zombie 0/4; the user: "This policy does not work"). Training key
`f51b12d8…`, $6.98. No bug found; the cause among the bundled changes is not
known. Details in status.md.

**Why:** in every arm so far the agent attacks any mob it sees, and cannot
turn back to a mob that has left the view (the user, from the rollout
videos). The hypothesis: the graph holds information the arms do not use,
because vision reaches the action without passing through it. Experiment 6
forces vision through Qwen's graph and links each graph to the previous
ones. The architecture and the graph change together, for budget (user:
"ideally we would change one at a time"), so a difference from 1–5 cannot be
attributed to either alone.

**Decisions (user, 2026-11-03):**

| Decision | Where it is implemented |
|---|---|
| PyG's `TransformerConv` along Qwen's edges (as E5's arm B), parameter-matched to the other experiments | `fabrics.temporal.TemporalGraphFabric` |
| No base transformer: the DINOv3 patches and CLS go straight into the graph, so the action does not start from a summary of the screen and the patches are not mixed with each other first | `mcgnn.policy` (`NO_ROUTER_ARMS`) |
| No patch → action edge. Patches reach the action only through Qwen's graph | `TemporalGraphFabric` |
| If the patches have no path to the action (Qwen linked vision to nothing), they feed the graph's task node | `TemporalGraphFabric` |
| Only if the graph has no task node: a task node from the task string, linked to the action (the last-case backup) | `TemporalGraphFabric`; the string is `graphs.annotate.task_sentence`, what Qwen is told |
| The current graph and the previous three. A node has a temporal edge to the same node in the next graph, and each graph's action node to the next graph's | `TemporalGraphFabric` |
| Option B, recurrent: a step reads the previous graph's **final** node states, computed earlier in the same window, so its past arrives in one hop and 4 rounds suffice | `TemporalGraphFabric` |
| 4 rounds, as every other arm | `modal_e5.E5_GRAPH_LAYERS` |
| Edge features enter the attention as TransformerConv does: added to the key and to the value; no edge tokens | PyG's `TransformerConv` |
| The temporal stack over the 16 steps' action outputs and the heads are unchanged | `mcgnn.policy` |
| **Command dropout in training: 50% of ticks** (2026-11-03, "let's do the 50%"). On a dropped tick every command node goes (heads and their arguments together), and every edge from a belief into a dropped command goes to the action instead, keeping its word (the user's rule: "all incoming edges to that command node are directly set onto the destination node(s)"). Drawn per window and tick from its own generator; validation and evaluation drop nothing. The tick-level draw and dropping the arguments with their head were the agent's proposal, confirmed by that answer | `graphs.command_drop`, `TrainConfig.command_drop`, `modal_e5.E5_COMMAND_DROP`, `stages.train` |
| Train and evaluate experiment 6 on the user's workspace (2026-11-03, 20:10 UTC) | status.md |
| Qwen may run on an H200 for experiment 6's evaluation (2026-11-03, "I don't mind using an H200"): Modal placed the H100 request on one, and the check refused it. Experiments 1–5a's Qwen ran on H100s; both are Hopper GPUs | `modal_e5.QWEN_EVAL_GPUS`; the device is logged (`QWEN_DEVICE`) |
| Everything else as experiments 1–5: data, sampler, recipe, seed 0, the `full` view's graph table, Qwen, the evaluation | `proposal.EXPERIMENTS["6"]` |

**The agent's interpretations, awaiting the user's review:**

1. **Which past graph.** Step *t* links to step *t − 5*: Qwen answers every
   5 steps, so that step holds the previous graph. Its states already hold
   *t − 10* and *t − 15* in turn. A step with fewer than 5 steps before it in
   the window has no past graph. Evaluation recomputes the 16-step window
   every step (`evaluation.agent`), so it sees the same.
2. **The same node:** the same kind (belief or command), type word and text.
   A node links to every node of the previous graph that matches it.
3. **The CLS token** is one more source beside the 576 patches. It goes
   wherever the patches go (Qwen's vision links, the task-node fallback),
   with a learned edge vector in place of a screen position; it does not
   follow slot links.
4. **The action node** starts from a learned vector. TransformerConv's
   `root_weight` stays on: the action's own state then carries only what
   reached it through the graph.
5. **Temporal edge features:** one learned vector per kind (node → next
   node, action → next action).
6. **The backup task node:** `text_proj(the task sentence's vector)` plus a
   learned vector; its edges to and from the patches and to the action have
   learned vectors. Its vector is embedded as an evaluation embeds a new
   string (`text_embedding.TextVectors`).
7. **Parameter matching:** the whole policy's count matches experiments
   2–5's (about 60.50M). The base transformer's parameters move into the
   fabric's feed-forward width.
8. **The readout fallback stays** (`graphs.assemble`: a node with no path to
   the action gets its own edge to it). So a node Qwen links to vision but
   to nothing else reaches the action in two hops. Not decided; the user
   asked about it on 2026-11-03 and it is unchanged pending an answer.

9. **Several task nodes:** unrouted patches feed every task node of the
   graph. **Backup task nodes have no temporal links** (they are rebuilt from
   the same sentence each step).
10. **Dropout** (the policy's, 0.1, as experiments 1–5's fabrics) on each
    round's conv output and feed-forward output.
11. **The learned vectors** (the action's start, the CLS and fallback edge
    vectors, the backup's, the temporal edges') start at small random values
    (std 0.02, as the policy's learned positions), not zero: a zero input gives
    the weights it meets no gradient.

**Found while building (2026-11-03), raised with the user, not changed:** a
`TransformerConv` attends over a node's incoming edges of one relation, and a
softmax over a single edge is always 1. Every action node has exactly one past
action, so the `past_action → action` relation's query and key weights (about
1.05M parameters per round, 4.2M in all, 7% of the policy) never get a
gradient. The same holds for `past_qwen → qwen` wherever a label occurs once
in the previous graph. The value, edge and root weights of both relations are
used. `tests/test_temporal_fabric.py` asserts exactly this set and no other.

**Measured locally (2026-11-03, CPU, the trained size, a median-sized graph):**
the fabric saves 4.4 GB of activations per 2 windows (arm B: 4.8 GB), so the
default micro-batch of 16 windows fits an H100 as arm B's did; its forward and
backward take about two thirds of arm B's time. The policy has 60,501,562
parameters (experiment 2: 60,500,038). A small policy overfits one batch
(loss 14.3 → 0.14 in 300 steps; chance 13.9).

**Not decided by anyone (data-shaping, awaiting review):** the commands in
the training graphs are still written from the next second's footage (as in
every arm); command dropout weakens that leak on half the ticks but leaves it
on the other half. The past-action attention that gets no gradient (above) is
kept as built: the user did not choose between keeping it and a plain linear
message.

**A side effect for comparisons:** `TrainConfig` gained `command_drop` (0 for
every other arm), so a training key computed now differs from one computed
before it, for every arm. The recorded keys (`proposal.TRAINED`) are unaffected.

## Budget

The quote of 2026-11-03 (status.md), updated for the redesigned fabrics:

| | Estimate | Billed to |
|---|---|---|
| CLS stage over the 3 extractions (once) | about $3.40 | user |
| 9 trainings: 1 (577 tokens) about $9–13; 2, 2a, 3, 3a about $3–4 each; 4 and 4a (JSON) $5–12 each; 5 and 5a about $4–5 each | $42–61 | user |
| graph tables: JSON token vectors and experiment 5's encodings | about $1 | user |
| 6 Qwen evaluations, about $6.10 each, plus Qwen's fetch and image builds (about $0.50) | about $37 | teammate (within $40 of credits) |
| the other 2 Qwen evaluations | about $12.20 | user |
| experiment 1's evaluation (no Qwen) | about $1.80 | user |
| **Total** | **about $97–116** | user about $60–79 (the $30 monthly credits first) |

- **How the split works.** Training runs where the features are (the
  user's Volume, about 190 GB). An evaluation on the teammate's workspace
  needs only the policy and its graph table, which `scripts/copy_to_workspace.py`
  copies and checks for free.
- **Not yet decided:** which 6 evaluations run on the teammate's workspace.
  It does not change the results: the code, images and GPU types are the
  same on both.
- **Checking the estimates.** The first trainings and evaluations are
  compared against these figures before the rest launch (user, 2026-11-03).
- **Experiment 1's training time is the least certain figure.**
  - Its fabric runs in float32, as every fabric does, over 577 tokens with
    MLPs 7,812 wide: about 34 TFLOP per micro-batch, against about 4 for
    experiment 2.
  - Nothing sets TF32, so PyTorch's default applies: full float32 matrix
    multiplies.
  - At 30–50 TFLOP/s on the H100 that is about 1.5–2.5 hours of fabric
    alone, against a 3-hour hard stop.
  - A run stopped there resumes from its last epoch when launched again
    (`stages.train`), at the cost of a relaunch and up to an epoch.
  - Not yet decided: whether to raise its stop or allow TF32 in every
    fabric. TF32 would change every arm's numerics alike.
- **The two workspaces' libraries.**
  - The image installs torch and transformers unpinned, and each workspace
    builds its own image.
  - An evaluation refuses to start if torch, transformers, numpy or PyG
    differ from its training run's (`run_environment.MATCHED_PACKAGES`,
    checked in `modal_app.evaluate`).
  - Pinning them to the versions the first paid run records would prevent
    the refusal rather than catch it. Not yet done.
- **Records.** `scripts/run_inventory.py` reads both workspaces and counts
  a copied record once.

## Commands (after the review and a go-ahead)

```bash
# Once, on the user's workspace: DINOv3's CLS token over the training data:
MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET" \
  uv run modal run --detach src/mcgnn/modal_proposal.py::cls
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
