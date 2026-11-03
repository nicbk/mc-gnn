# Review Guide: the Architectures and Modules of the Proposal's Experiments

The user reviews every architecture and module before anything runs
(2026-11-03).
- **Part A** gives each experiment's architecture: what it reads and its
  forward pass, step by step, with the code of each step.
- **Part B** lists every changed file in reading order, with what to check
  and the test that pins it.

The decisions and the agent's interpretations are in
[index.md](./index.md). Line numbers are as of the commit that last updated
this guide.

# Part A: The Architectures

## What every experiment shares

One policy (`mcgnn/policy.py`, `Policy.forward`, line 247). Per decision step
(5 Hz, 4 game ticks), with `d` = 512 and 8 attention heads:

1. **Inputs:** DINOv3's CLS token and its 576 patch tokens for the step's
   frame (1024 each), the CLS first (line 280).
2. **Projection:** both through one linear layer to `d`. The patches get a
   learned position each, the CLS a learned CLS position (line 296).
3. **The base transformer** (`TransformerRouter`, line 300):
   - 2 layers of `torch.nn.TransformerEncoderLayer` over [CLS, 576 patches];
   - pre-norm, ReLU, dropout 0.1, feed-forward 2,048;
   - it returns the CLS output and 576 contextualized patches.
4. **The experiment's fabric** (line 306): `fabric(patches, cls_output, graph)`.
   - It returns **one vector per step**, the action token's final state.
   - This is the only part that differs between experiments.
   - The action head never sees the patches directly: each fabric reads them
     itself.
5. **The action head** (lines 324–335):
   - a 4-layer causal `TransformerEncoder` over the window's 16 steps: each
     step sees itself and earlier steps;
   - then, per tick, an 8,641-way button classifier and a 121-way camera
     classifier (the "joint" head).

**Every fabric** is built from PyTorch Geometric's `GPSConv`
(`fabrics/layer.py`, `BiasedGPSConv`, line 58). A round:
1. an optional local message-passing conv, with residual and LayerNorm;
2. global multi-head attention over the graph's tokens, with residual and
   LayerNorm. An optional per-head bias is added to the scores; that is the
   one addition to PyG's code (line 99);
3. the sum of the two, then the MLP (Linear, ReLU, Dropout, Linear,
   Dropout), with residual and LayerNorm.

Its settings:
- **LayerNorm:** per token, PyG's `LayerNorm(mode="node")`.
- **MLP width:** matched (below).
- **Dropout:** 0.1.
- **No local conv, no local norm:** where there is no local conv, the local
  norm is not built either.

**Parameters:** every fabric has E5's graph transformer B's count
(36,250,624) within 0.01%. All of them are used (`fabrics/__init__.py`,
`matched_width`, line 56):

| Exp | Fabric | MLP width | Parameters |
|---|---|---|---|
| 1 | `gps_patches` | 7,812 | 36,248,592 |
| 2, 2a, 3, 3a | `gps_graph` | 6,530 | 36,251,144 |
| 4, 4a | `gps_json` | 6,403 | 36,251,660 |
| 5, 5a | `gps_structure` | 5,688 | 36,249,024 |

## Experiment 1: GPS over the patches, no graph

`fabrics/patches.py`, `PatchFabric` (line 32). Reads no graph (view `none`);
evaluated without Qwen.

1. **Tokens:**
   - the action token = the base transformer's CLS output + a learned
     action vector;
   - the 576 patch tokens = the contextualized patches + their screen offset
     + a learned patch vector.
2. **4 rounds** of `BiasedGPSConv`, with no local conv and no bias (line 61):
   global attention over all 577 tokens, so **every token is updated**.
3. **Output:** the action token.

## Experiments 2, 2a, 3, 3a: GPS over the graph's tokens, no connectivity

`fabrics/graph.py`, `GraphFabric` in mode `graph` (line 83).

**What each reads** (`graphs/views.py`):

| Exp | View | Qwen's nodes |
|---|---|---|
| 2 | `full` | every node Qwen wrote: beliefs, command heads, their arguments |
| 2a | `commands` | command heads and arguments only |
| 3 | `full_phrases` | the beliefs, plus one node per command head with its arguments in its text |
| 3a | `phrases` | the merged command nodes only |

**The tokens**, per step (`_tokens`, line 158; placed by `fabrics/tokens.py`,
`place`, line 44):

| Token | Starting vector |
|---|---|
| action | the CLS output + a learned action vector |
| screen | the mean of the contextualized patches + a learned screen vector |
| each Qwen node | `text_proj(its words) + type_proj(its type word) + kind` (belief or command) |
| each edge (Qwen's edges, the screen's edges, slot links, the edges into the action) | `text_proj(its word) + kind(edge)`; a slot link: a learned slot vector + `kind(edge)` |

The words are frozen Qwen3-Embedding vectors.
- **No positional encoding**, so the tokens are a set and their order
  cannot matter.
- **No token says which nodes an edge joins.**

**4 rounds** (lines 153–154), each:
1. `BiasedGPSConv`: global attention over the step's tokens, no local conv,
   no bias, then the MLP;
2. `PatchReader` (`fabrics/layer.py`, line 112): the tokens read the 576
   patches (contextualized + offset + patch vector) by pre-norm
   cross-attention. The patches are memory, never updated.

**Output:** the action token (line 155).

## Experiments 4, 4a: GPS over the graph as a JSON document

`GraphFabric` in mode `json`.

- **Reads:** the `full` (4) or `commands` (4a) graph, written as a JSON list
  of `[source, edge, target]` triples (`graphs/json_document.py`), split by
  Qwen3-Embedding's tokenizer, ending with `<|endoftext|>`.
- **Tokens:**
  - the action token, as above;
  - one token per document token: `text_proj(its vector) + position
    embedding`.
  - Each token's vector is Qwen3-Embedding's final hidden state over the whole
    document, L2-normalised (`text_embedding.Embedder.token_states`).
  - No screen token, no type, no kind.
- **Rounds and output:** as experiments 2–3a.

## Experiments 5, 5a: experiment 2's graph transformer, told the structure

`GraphFabric` in mode `structure`.
- **The same tokens and the same rounds as experiments 2 and 2a**, so the
  contrast with them is the structure, at the same parameter count. The
  one other difference follows from that count: 5's MLPs are narrower
  (5,688 against 6,530), because the structure's parameters are counted.
- It reads tables built with the encodings (`structure=True`).

**What is added:**

1. **Structural encodings on each token** (line 146):
   - **Random walk:** return probabilities at even steps 2–32 (16 values).
   - **Laplacian:** the 8 lowest non-trivial eigenvectors (sign-flipped at
     random in training) and their eigenvalues (16 values).
   - **Combination:** the 32 values are concatenated, passed through an MLP
     (Linear, ReLU, Linear) to 512, and added to the token's vector.
   - **Where computed:** `graphs/structure.py`, `encode` (line 108), on the
     token graph: each edge token joined to its source and its target.
2. **The local conv** in every round: PyG's `GINEConv` (line 120) on the
   token graph, both directions, its edge feature a learned vector per
   direction (`_local_edges`, line 274).
3. **A self-attention bias** per head (`_pair_bias`, line 211), the same in
   every round:
   - by the two tokens' shortest-path distance (0–8, longer, unreachable);
   - by direction (a node and its edge token);
   - Graphormer's path encoding: the edge tokens on their shortest path,
     one learned weight per hop, averaged.
4. **A patch-reading bias** per head (`_read_bias`, line 229):
   - by each token's distance to the screen;
   - plus a learned bias between a slot's object, and its slot link, and the
     patches under the slot.

**Known answer** (`tests/test_fabrics.py`,
`test_only_experiment_5_can_tell_which_subgoal_targets_which_object`):
"attack → sheep, avoid → zombie" against the swapped wiring. Experiment 2's
fabric gives identical outputs for the two; experiment 5's does not.

# Part B: The Changed Files, in Reading Order

## 1. The experiment table

- [`src/mcgnn/proposal.py`](../../src/mcgnn/proposal.py).
  - **What:** each experiment's fabric and view, the evaluation settings,
    and the registries of trained and evaluated keys.
  - **Tests:** `tests/test_proposal.py`.

## 2. The CLS token

- [`src/mcgnn/features/cls.py`](../../src/mcgnn/features/cls.py).
  - **What:** the CLS and patches from one DINOv3 forward pass.
- [`src/mcgnn/stages/cls_extract.py`](../../src/mcgnn/stages/cls_extract.py).
  - **What:** the extraction's shards re-encoded in the same order. The
    stage checks the clips, step counts and re-encoded patches against the
    cache before it stores the CLS.
- [`src/mcgnn/modal_proposal.py`](../../src/mcgnn/modal_proposal.py).
  - **What:** `cls_shard`, `extract_cls` and the `cls` command.
- `stages/train.py` (`load`, `_gather`).
  - **What:** the CLS put before the patches as token 0.
- `policy.py`.
  - **What:** `cls_token`.
- `evaluation/agent.py`.
  - **What:** the live CLS.
- `modal_app.py`.
  - **What:** `cls_key`, and `train`'s `cls_keys`.
- **Unchanged on purpose:** `features/encoders.py` and `stages/extract.py`.
  The cached features' keys are recomputed from them, and are checked to be
  unchanged.
- **Tests:** `tests/test_cls_token.py`.

## 3. The views and the JSON document

- [`src/mcgnn/graphs/views.py`](../../src/mcgnn/graphs/views.py).
  - **What:** `none`, `full_phrases`, and the JSON views.
- [`src/mcgnn/graphs/json_document.py`](../../src/mcgnn/graphs/json_document.py),
  [`graphs/json_vectors.py`](../../src/mcgnn/graphs/json_vectors.py) and
  `text_embedding.py` (`document_tokens`, `Embedder.token_states`).
- **Tests:** `tests/test_graph_views.py`, `tests/test_json_document.py`.

## 4. The token graph and its encodings

- [`src/mcgnn/graphs/structure.py`](../../src/mcgnn/graphs/structure.py).
  - **What:** the token order, `incidence`, `encode`.
- `graphs/tensors.py` (`build(..., structure)`, `add_structure`).
  - **What:** the encodings stored per tick.
- `graphs/batch.py` (`slot_link`, the encodings per graph).
- `fabrics/inputs.py`.
  - **What:** the same on the device, sliced for micro-batches.
- **Tests:** `tests/test_fabrics.py::test_the_token_graph_encodings_have_known_values`,
  `::test_a_micro_batch_slice_equals_collating_its_steps_alone`.

## 5. The fabrics

- [`src/mcgnn/fabrics/__init__.py`](../../src/mcgnn/fabrics/__init__.py).
  - **What:** the builder and the parameter matching.
- [`fabrics/layer.py`](../../src/mcgnn/fabrics/layer.py).
  - **What:** `BiasedGPSConv` and `PatchReader`.
- [`fabrics/tokens.py`](../../src/mcgnn/fabrics/tokens.py),
  [`fabrics/patches.py`](../../src/mcgnn/fabrics/patches.py) and
  [`fabrics/graph.py`](../../src/mcgnn/fabrics/graph.py).
- `qwen_fusion.py`.
  - **What:** E5's arms exactly as trained (checked by
    `test_e5s_modules_are_unchanged_so_their_checkpoints_load`), plus
    `build_fusion`, the arm names, and the fabric inputs in `to_device`.
- **Tests:** `tests/test_fabrics.py`:
  - shapes;
  - matched counts;
  - every parameter used;
  - the wiring known answer;
  - order invariance;
  - sign flips;
  - experiment 1 reads no graph.

## 6. Launching, evaluation and the second workspace

- `modal_e5.py`.
  - **What:**
    - `split_arm`'s pairing rules;
    - `reads_structure`;
    - `_view_graphs(view, structure)`;
    - `e5_graphs(..., structure)`;
    - `e5_config`'s `cls_token`;
    - `e5_train`'s CLS keys and per-arm memory;
    - `e5_evaluate`'s no-Qwen path.
- `stages/evaluate.py`, `graphs/live.py` and `evaluation/live_graphs.py`.
  - **What:** no Qwen for experiment 1; live JSON vectors; live encodings.
- [`scripts/copy_to_workspace.py`](../../scripts/copy_to_workspace.py) and
  `scripts/run_inventory.py`.
- **Tests:** `tests/test_live_graphs.py`. Its coordinator test runs E5's arm
  C and experiment 5's fabric, with the CLS and the encodings.

## 7. What every evaluation keeps

- `evaluation/worker.py`.
  - **What:** `world_state`, `_Recording`.
- `evaluation/agent.py`.
  - **What:** `_choice_stats`, `_tick_action`.
- **Tests:** `tests/test_worker_recording.py`.

## End-to-end check

`tests/test_train.py::test_e5_arms_train_on_annotated_clips_only_without_a_task_token`
(slow) trains E5's three arms and every arm and view of the table on
synthetic features on the CPU:
- the fabrics with the CLS token;
- experiment 5 on a table with encodings.

Run it with `pytest -m slow tests/test_train.py -k e5_arms`.
