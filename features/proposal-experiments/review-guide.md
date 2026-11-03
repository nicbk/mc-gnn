# Review Guide: the Architectures and Modules of the Proposal's Experiments

The user reviews every architecture and module before anything runs
(2026-11-03). Part A gives each experiment's architecture: what it reads and
its forward pass, step by step, with the code of each step. Part B lists
every changed file in reading order, with what to check and the test that
pins it. The decisions and the agent's interpretations are in
[index.md](./index.md).

Line numbers are as of the commit that last updated this guide.

# Part A: The Architectures

## What every experiment shares

One policy (`mcgnn/policy.py`, `Policy.forward`, line 244). Per decision step
(5 Hz), with `d` = 512 and 8 attention heads:

1. **Patches in** (line 276): the step's 576 DINOv3 ViT-L patch features
   (an 18 × 32 grid, 1024 each), projected to `d`, plus a learned position
   per patch.
2. **The shared patch transformer** (`TransformerRouter`, line 288): 2
   layers of full self-attention over [summary token, 576 patches]. It
   returns the summary token's output and the 576 patch outputs. The task
   token is the "no task" index for every experiment, so the task reaches
   System 1 only through Qwen's nodes (experiment 1 has none).
3. **The experiment's module** (line 294): `module(patches, summary, graph)`
   returns **one vector per step** (`(d,)`), the action node's output. This
   is the only part that differs between experiments (below). It is built
   by `qwen_fusion.build_fusion` (line 199).
   - **It is the only path to the action heads.** The heads never see the
     576 patch vectors directly, in any experiment.
   - Each module reads the router's patch outputs itself: the graph arms
     through the patch → action edges or attention, experiment 1 through
     its own attention.
4. **Over time** (line 312): a 4-layer causal transformer over the steps' vectors.
5. **The action heads** (line 323): 4 tick queries per step; an
   8,641-way button classifier and a 121-way camera classifier per tick.

**Parameters:**
- Every experiment's module has **36.25M parameters**, within 0.02%:
  E5's graph transformer B, as E5 trained it.
- **Every one of them is used**: the output depends on each
  (`PolicyConfig.used_parameters_only`; tested by
  `test_every_parameter_a_matched_arm_counts_is_used`).
- The plain-transformer, JSON, GAT and patch modules each widen their
  feed-forward layers to reach that count (`matched_ffn_width`, line 178).
- **Rounds:** every module runs **4 rounds**. In the last round only the
  action node is updated, because no later round reads the others.

| Exp | Module | Feed-forward width | Parameters |
|---|---|---|---|
| 1 | patch transformer | 4,464 | 36,252,176 |
| 2, 2a, 3, 3a | plain transformer over nodes | 4,317 | 36,248,075 |
| 4, 4a | plain transformer over JSON tokens | 4,244 | 36,247,052 |
| 5, 5a | GAT | 2,962 | 36,252,414 |

## Experiment 1: a transformer over the patches, no graph

- **Reads:** no graph (view `none`, `graphs/views.py` line 76). It is
  evaluated without Qwen.
- **Module:** `PatchTransformer` (`mcgnn/patch_fusion.py`, line 54).
  1. Tokens:
     - the action token = the router's summary + an action-type vector;
     - the 576 patch tokens = the router's patch outputs + each patch's
       screen-offset feature + a patch-type vector.
  2. Rounds 1–3: full self-attention over all 577 tokens. Then, for each
     token type (action, patches), a residual, LayerNorm and feed-forward.
     **The patches are updated every round.**
  3. Round 4: the action token attends to all 577 tokens and is updated;
     the patches are not (line 105).
  4. Output: **the action token alone**, one `(d,)` vector per step, the
     same shape every module gives the action heads. The 576 updated patch
     vectors stay inside the module.
- **Checks:** `tests/test_qwen_fusion.py::test_experiment_1_updates_the_patches_and_ignores_the_graph`.

## Experiments 2, 2a, 3 and 3a: a plain transformer over Qwen's nodes

- **Reads** (`graphs/views.py`):

  | Exp | View | Nodes |
  |---|---|---|
  | 2 | `full` | every node Qwen wrote: beliefs, command heads and their arguments |
  | 2a | `commands` (line 85) | the command heads and their arguments only |
  | 3 | `full_phrases` (line 78, `_merge_arguments` line 105) | the beliefs, plus one node per command head, its text the head with its arguments ("turn camera right up") |
  | 3a | `phrases` | the merged command nodes only |

- **Node inputs** (`QwenGraphFusion.node_init`, `qwen_fusion.py` line 332):
  each node starts as `text_proj(text vector) + type_proj(type vector) + kind`.
  - The vectors are Qwen3-Embedding-0.6B's L2-normalised final-token states
    of the node's words ("sheep") and type ("object").
  - The kind is belief or command.
- **Module:** `QwenGraphFusion._dense` (line 391).
  1. Tokens: the action node (the router's summary + an action-type vector)
     and the step's Qwen nodes. The 576 patches (router outputs + offset
     feature + patch-type vector) are **fixed keys**, never updated, as in
     every graph arm.
  2. Rounds 1–3: the action node and every Qwen node attend to all of them:
     the action, every node, every patch. **Qwen's edges are not read.**
     Then, for each type (action, Qwen nodes), a residual, LayerNorm and
     feed-forward.
  3. Round 4: the action node alone attends and is updated (line 424).
  4. Output: the action node.

## Experiments 4 and 4a: a plain transformer over the graph as JSON

- **Reads:** the `full` (4) or `commands` (4a) graph, assembled, then
  written as one JSON document (`graphs/json_document.py`):
  - one `[source, edge, target]` triple per edge, for Qwen's edges, the
    screen's and the action's (`document`, line 94);
  - nodes named `"<type>: <text>"`, numbered where two share a label
    (`node_names`, line 73);
  - a real example is in [index.md](./index.md), "Experiment 4's document".
- **Tokens:** the document is split as Qwen3-Embedding's recipe splits a
  text, ending with the `<|endoftext|>` the tokenizer appends (the summary
  token). Each token is one input node, in order (`token_graph`;
  `tensors.build`; `text_embedding.document_tokens`).
- **Token vectors** (user, 2026-11-03): the same recipe as every other arm's
  node vectors, applied at every token: Qwen3-Embedding-0.6B in float32, run
  over the whole document, final hidden state, L2-normalised
  (`text_embedding.Embedder.token_states`).
  - The summary token's vector is exactly the recipe's vector of the
    document. A test checks it against `embed`.
  - One token string has a different vector in each document, so vectors
    are stored per token occurrence (`node_vectors.npy`, written by
    `graphs/json_vectors.py`). A batch looks a node's vector up by its row
    (`qwen_fusion.to_device`).
  - At evaluation, each new tick's document is embedded as it lands
    (`evaluation/live_graphs.py`).
- **Module:** the same `_dense` rounds as experiment 2, with the tokens as
  the nodes. A token starts as `text_proj(its vector)` plus a learned
  embedding of its position in the document (`node_init`; line 410). It has
  no type or kind.

## Experiments 5 and 5a: a four-layer GAT over the environment graph

- **Reads:** the `full` (5) or `commands` (5a) graph, the same nodes as
  experiments 2 and 2a.
- **Edges**, each with its feature (`_edges`, line 365; `graphs/assemble.py`
  line 78):

  | Relation | From → to | Edge feature |
  |---|---|---|
  | `reads` | every patch → action | the patch's screen offset + a learned "reads" vector |
  | `shows` | every patch → each node Qwen linked from the screen | offset + Qwen's edge word |
  | `slot` | the patches under a lettered slot → its object | offset + a learned "slot" vector |
  | `links` | Qwen's own edges between its nodes | Qwen's edge word ("targets", "calls_for", ...) |
  | `to` | command heads, Qwen's action edges and fallbacks → action | "controls", "informs", "readout" |

  The edge words are Qwen3-Embedding vectors projected to `d`. Belief →
  command edges are `links` (in `full`; `commands` has none). Patches are
  fixed sources.
- **Module:** `QwenGraphFusion.forward` (line 336), with one PyTorch
  Geometric `GATConv` per relation and round (line 296): 8 heads of 64,
  edge features in the attention, no self-loops; the relations into a node
  type are summed (`HeteroConv`).
  1. Rounds 1–3: every Qwen node and the action node take the GAT messages
     along their incoming edges, then a residual, LayerNorm and
     feed-forward per type.
  2. Round 4: only the relations into the action (`reads`, `to`), and only
     the action is updated (line 302).
  3. Output: the action node.
- **A property to know:** a GAT weighs an edge's word only through its
  attention score, normalised over a node's incoming edges of one
  relation. A node with a single incoming edge ignores that edge's word.
  This holds for 38% of Qwen's own edges in training.
  - Pinned by `test_the_gat_reads_an_edge_type_only_where_edges_compete`.
  - index.md, interpretation 4.

# Part B: The Changed Files, in Reading Order

## 1. The experiment table

- [`src/mcgnn/proposal.py`](../../src/mcgnn/proposal.py) (new, about 100 lines).
  - **What:** each experiment's arm and view, the evaluation every
    experiment gets, and the registries of trained and evaluated keys.
  - **Check:** the table matches the proposal; `EVALUATION` is 600 ticks,
    sheep and zombie, 30 trials.
  - **Tests:** `tests/test_proposal.py`.

## 2. What each arm reads: the views

- [`src/mcgnn/graphs/views.py`](../../src/mcgnn/graphs/views.py).
  - **What:**
    - `none` (experiment 1) returns no graph;
    - `full_phrases` (experiment 3) is the new `_merge_arguments` at the
      bottom;
    - `full_json` and `commands_json` (experiment 4) are named here and
      applied in step 3.
  - **Check:** the merge rules in `_merge_arguments`' docstring.
  - **Tests:** `tests/test_graph_views.py`, the last four tests.

## 3. The JSON document and its token vectors (experiment 4)

- [`src/mcgnn/graphs/json_document.py`](../../src/mcgnn/graphs/json_document.py) (new).
  - **What:**
    - `node_names` (repeated labels numbered);
    - `document` (the triples);
    - `token_graph` (the tokens as nodes, the summary token kept last).
- [`src/mcgnn/text_embedding.py`](../../src/mcgnn/text_embedding.py).
  - **What:** `document_tokens` and `Embedder.token_states` (the recipe at
    every token).
- [`src/mcgnn/graphs/json_vectors.py`](../../src/mcgnn/graphs/json_vectors.py) (new).
  - **What:** one vector per node row of a JSON table.
- [`src/mcgnn/graphs/tensors.py`](../../src/mcgnn/graphs/tensors.py) (`build`).
  - **What:** four lines apply the JSON form after assembly.
- [`src/mcgnn/graphs/batch.py`](../../src/mcgnn/graphs/batch.py) (`qwen_row`)
  and `qwen_fusion.to_device`.
  - **What:** a JSON node reads its vector by its row.
- `stages/train.py`.
  - **What:** loads `node_vectors.npy` for a JSON view.
- `modal_e5.e5_graphs`.
  - **What:** writes `node_vectors.npy` for a JSON view.
- `modal_e5.e5_train_resources`.
  - **What:** +48 GiB of memory for the JSON arms.
- `evaluation/live_graphs.py`.
  - **What:** embeds each new tick's document.
- **Check:**
  - the document's format;
  - the agent's choices in `json_document`'s docstring;
  - that the vectors are the other arms' recipe.
- **Tests:**
  - `tests/test_json_document.py`, including
    `test_token_vectors_follow_the_recipe_and_the_summary_is_the_recipes_vector`
    (slow, the real model);
  - `tests/test_live_graphs.py::test_a_json_view_episode_reads_each_tokens_vector_over_its_document`.
- **Measured:** `scripts/json_lengths.py`.

## 4. The modules: patch transformer, GAT and JSON (experiments 1, 4 and 5)

- [`src/mcgnn/patch_fusion.py`](../../src/mcgnn/patch_fusion.py) (new).
  - **What:** experiment 1's `PatchTransformer` (Part A).
- [`src/mcgnn/qwen_fusion.py`](../../src/mcgnn/qwen_fusion.py).
  - **What:**
    - the module docstring's new paragraphs;
    - `QWEN_ARMS`, `DENSE_ARMS`, `MATCHED_ARMS`, `PATCH_ARM`;
    - `matched_ffn_width` takes the arm, and measures what one hidden unit
      costs;
    - `build_fusion` builds any arm's module;
    - in `__init__`: `used_only` (docstring), `self.updated`, the `GATConv`
      branch, and the JSON arm's position embedding;
    - in `forward` and `_dense`: the last round updates only the action.
- [`src/mcgnn/policy.py`](../../src/mcgnn/policy.py) and
  [`configs/train.py`](../../src/mcgnn/configs/train.py).
  - **What:** `used_parameters_only`.
    - It is on for every new training.
    - It is off when an E5 checkpoint, saved before the field, is loaded, so
      E5's modules keep the parameters they were trained with.
- **Check:**
  - every module's parameter count and use (Part A);
  - the GAT reads edge words only through attention (index.md,
    interpretation 4).
- **Tests:** `tests/test_qwen_fusion.py`:
  - `test_every_parameter_a_matched_arm_counts_is_used`;
  - `test_the_matched_arms_have_the_graph_transformers_parameter_count`;
  - `test_e5s_modules_are_unchanged_so_their_checkpoints_load`;
  - `test_experiment_1_updates_the_patches_and_ignores_the_graph`;
  - `test_the_gat_reads_an_edge_type_only_where_edges_compete`;
  - `test_the_json_arm_reads_token_order_and_arm_a_does_not`.

## 5. Experiment 1's evaluation without Qwen

- [`src/mcgnn/graphs/live.py`](../../src/mcgnn/graphs/live.py), `no_qwen`.
  - **What:** an empty graph for every tick, and no call to Qwen.
- [`src/mcgnn/stages/evaluate.py`](../../src/mcgnn/stages/evaluate.py).
  - **What:**
    - `NO_QWEN` and `uses_qwen`;
    - `_live_graphs` picks `no_qwen` for the `none` view and token vectors
      for a JSON view.
- [`src/mcgnn/modal_app.py`](../../src/mcgnn/modal_app.py), `evaluate`.
  - **What:** no Qwen function is needed, and no Qwen cost is added, when
    the settings are `NO_QWEN`.
- [`src/mcgnn/modal_e5.py`](../../src/mcgnn/modal_e5.py).
  - **What:**
    - `e5_evaluate` passes `NO_QWEN` for the `none` view;
    - `trained_graphs_key` reads the training run's own table;
    - `split_arm` refuses a JSON view without the JSON arm, and the reverse;
    - `e5_graphs` gives a JSON view's tokens their token vectors;
    - `E5_GRAPH_LAYERS` adds the two new arms at 4.
- **Tests:** in `tests/test_live_graphs.py`:
  - `test_without_qwen_every_tick_holds_an_empty_graph`;
  - `test_evaluation_needs_qwen_for_every_view_but_none`;
  - `test_a_json_view_episode_reads_document_tokens_with_token_vectors`.

## 6. Launching, and the second workspace

- [`src/mcgnn/modal_proposal.py`](../../src/mcgnn/modal_proposal.py) (new, about 60 lines).
  - **What:** `train` and `evaluate`, which call E5's functions with the
    table's settings.
- [`scripts/copy_to_workspace.py`](../../scripts/copy_to_workspace.py) (new).
  - **What:** copies a policy and its graph table to the teammate's Volume
    and checks each file's SHA-256.
  - **Checked for free on 2026-11-03:** run on test 1's run, which was
    copied in October, every file read back as "already there".
- [`scripts/run_inventory.py`](../../scripts/run_inventory.py).
  - **What:** reads both workspaces, and counts a copied record once
    (`mark_copies`).

## 7. What every evaluation keeps (index.md, "What each evaluation records")

- [`src/mcgnn/evaluation/worker.py`](../../src/mcgnn/evaluation/worker.py).
  - **What:**
    - `world_state`: the simulator's report at each step;
    - `_Recording`: the lossless frames, saved on a thread;
    - `serve` waits for the saves before it exits.
- [`src/mcgnn/evaluation/agent.py`](../../src/mcgnn/evaluation/agent.py).
  - **What:** `_choice_stats` and `_tick_action`, logged in `_log_step`. They
    draw no random numbers, so sampling is unchanged.
- [`src/mcgnn/stages/evaluate.py`](../../src/mcgnn/stages/evaluate.py).
  - **What:**
    - every trial gets a frames path;
    - `world.jsonl` is written;
    - `results.jsonl` stays as it was.
- **Tests:**
  - `tests/test_worker_recording.py`;
  - the coordinator test in `tests/test_live_graphs.py`
    (`test_evaluation_steps_slots_in_lockstep_and_logs_every_tick`).

## End-to-end check

`tests/test_train.py::test_e5_arms_train_on_annotated_clips_only_without_a_task_token`
trains every arm and view of the table on synthetic features on the CPU.
It is marked slow; run it with `pytest -m slow tests/test_train.py -k e5_arms`.
