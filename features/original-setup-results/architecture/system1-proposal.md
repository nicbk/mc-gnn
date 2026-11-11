# System 1 in the Proposal Experiments: the GPS Fabrics (1–7)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/` (`__init__.py`, `layer.py`,
`patches.py`, `graph.py`, `tokens.py`, `temporal.py`, `dual.py`), `src/mcgnn/graphs/structure.py`,
`src/mcgnn/graphs/json_document.py`, `src/mcgnn/graphs/command_drop.py`. Canonical design:
[../../proposal-experiments/index.md](../../proposal-experiments/index.md).

- **The trunk:** as in [system1-e5.md](./system1-e5.md), with two exceptions.
  - The base transformer's first token is **DINOv3's CLS** (user, 2026-11-03).
  - Experiments 6 and 7 have **no base transformer**: their fabric reads the projected CLS and
    patches directly and takes over the base transformer's parameter budget.
- **Graph tables:** the same as E5's, from the same 66,653-tick annotation, with no Qwen
  re-run.
- **Training recipe:** the same as E5's, except that this code includes the loss fix
  `3b72750`, plus fabric dropout 0.1.

## The shared building blocks (`fabrics/layer.py`)

- **`BiasedGPSConv`**, one round: PyG 2.8.0's `GPSConv` (Rampášek et al., NeurIPS 2022), plus
  an optional additive per-head attention bias (Graphormer).
  1. optional local message passing along edges, then residual + norm (experiment 5 only:
     `GINEConv`);
  2. global multi-head attention (8 heads) over all of a step graph's tokens, then residual +
     norm;
  3. the sum of the two, then an MLP (`Linear → ReLU → Dropout → Linear → Dropout`), then
     residual + norm.
  - **Differences from GPSConv's defaults** (the agent's interpretation 4, awaiting review):
    - per-token LayerNorm (`mode="node"`) instead of batch norm, so a batch's steps are not
      mixed;
    - the MLP's width is set for parameter matching;
    - no unused local norm.
- **`PatchReader`:**
  - `x + Dropout(MHA(LayerNorm(x), patches, patches))`, a cross-attention from the graph
    tokens to the step's 576 patches, with an optional per-head bias;
  - the patches are memory, never updated (memory = router output + `offset_proj(offset)` +
    learned patch vector).
- **Rounds:** 4 in every fabric.
- **Parameter matching** (user, 2026-11-03: "matched, none wasted"):
  - each fabric's MLP width is set so the fabric has the parameter count of **E5's B as
    trained, 36,250,624**;
  - 6 and 7 are matched to that plus the removed base transformer's 6,304,768.

| Experiment | Fabric | MLP width (current code) | Fabric parameters | Policy parameters |
|---|---|---|---|---|
| 1 | `gps_patches` | 7,813 | 36,248,596 | 60,497,486 |
| 2, 2a, 3, 3a | `gps_graph` | 6,531 | 36,251,148 | 60,500,038 |
| 4 | `gps_json` | 6,404 | 36,251,664 | 60,500,554 |
| 5, 5a | `gps_structure` | 5,688 | 36,249,024 | 60,497,914 |
| 6 | `tconv_temporal` | 512 (feed-forward) | 42,557,440 | 60,501,562 |
| 7 | `gps_dual` | 5,001 (graph part); 2,048 (vision part) | 42,555,300 | 60,499,422 |

- The proposal's design document records widths of 7,812, 6,530 and 6,403 for the first three
  rows, one unit below the current code's (one hidden unit is about 1,000 parameters).

## Experiment 1: patches only, no graph (`gps_patches`, view `none`)

- **Tokens:**
  - the action: the base transformer's CLS-position output + a learned vector;
  - the 576 patch outputs, each + `offset_proj(offset)` + a learned patch vector.
- **Each round:** `BiasedGPSConv` with no local conv, so global attention over all 577 tokens;
  every token is updated.
- **Output:** the action token.
- **No task signal at all:** it cannot tell the sheep task from the zombie task. It is
  evaluated without Qwen (the agent's interpretation 1).
- 577 tokens per round, against about 33 in experiment 2.

## Experiments 2, 2a, 3, 3a: graph tokens with no connectivity (`gps_graph`)

- **Tokens per step**, in order (`fabrics/tokens.py`):

  | Position | Token | Starting vector |
  |---|---|---|
  | 0 | action | CLS-position output + learned action vector |
  | 1 | screen | mean of the step's 576 patch outputs + learned screen vector |
  | 2 … 1+n | Qwen's n nodes | `text_proj(text) + type_proj(type word) + kind(belief/command)` |
  | then | one token per edge: Qwen's edges, the screen's edges, slot links, the edges into the action | `text_proj(edge word) + kind(edge)`; a slot link (no word): a learned vector + kind(edge) |

- **No connectivity and no positional encoding:**
  - an edge token carries its word, but not which nodes it joins;
  - the tokens form an unordered set (user, 2026-11-03).
  - **A test checks this** (`tests/test_fabrics.py`): "attack → sheep, avoid → zombie" against
    the swapped wiring gives identical outputs here.
- **Each round:** `BiasedGPSConv`, global attention with no local conv, then `PatchReader`
  (the tokens read the patches).
- **Output:** the action token's final state.
- **Views:**
  - **2:** `full`;
  - **2a:** `commands`;
  - **3:** `full_phrases` (beliefs kept, each head merged with its arguments);
  - **3a:** `phrases`.

## Experiment 4 (4a not run): the graph as a JSON document (`gps_json`)

- **Document** (`graphs/json_document.py`):
  - a JSON list of `[source, edge, target]` triples covering Qwen's edges, the screen's edges
    (from `"screen"`) and the edges into `"action"`;
  - each node is written `"<type>: <text>"`; repeated labels are numbered (`#2`; user,
    2026-11-03);
  - slot links are **not** written: that difference from experiment 2 is still open,
    awaiting the user;
  - mean 259 tokens, maximum 989 over the training ticks.
- **Example** (training clip `6xx-048017`, step 10, abridged):

  ```
  ["task: kill sheep", "has_part", "subgoal: attack sheep"]
  ["subgoal: attack sheep", "targets", "object: sheep"]
  ["direction: right", "direction_of", "command: turn camera"]
  ["screen", "shows", "object: sheep"]
  ["command: turn camera", "controls", "action"]
  ```

- **Tokens:**
  - the action (as experiment 2's);
  - the document's tokens: `text_proj(Qwen3-Embedding contextual state)` + a learned position
    (2,048 positions; a longer document is cut, keeping `<|endoftext|>`);
  - no screen token, no type or kind.
- **Each round:** as in experiment 2 (global attention, then `PatchReader`).

## Experiments 5, 5a: the same tokens, told the structure (`gps_structure`)

Identical to experiment 2 (same tokens, same tables and vectors), with these additions
(user, 2026-11-03: "a graph transformer, the same as 2's, told the structure. A GAT is not used").

- **The token graph:** all of the following are computed on the graph in which each edge token
  is joined to its source and its target, the screen vertex included.
- **Local conv:** PyG `GINEConv` (Hu et al., ICLR 2020) in every round.
  - Its MLP is `Linear(512→512) → ReLU → Linear(512→512)`.
  - It runs along the token graph in both directions, with a learned edge feature for each of
    the 4 directions.
- **Per-token encodings:**
  - random-walk return probabilities (PyG `AddRandomWalkPE`, steps 2, 4, …, 32, i.e. 16
    values; the token graph is bipartite);
  - 8 Laplacian eigenvectors of the symmetric normalised Laplacian with the smallest non-zero
    eigenvalues, and those 8 eigenvalues;
  - these 32 values are mapped by `Linear → ReLU → Linear` to 512 and added to the token;
  - the eigenvector signs are flipped at random per graph in training.
- **Attention bias**, per head, the same in all 4 rounds (Graphormer, Ying et al., NeurIPS 2021):
  - shortest-path distance (buckets 0–8, longer, unreachable);
  - direction (a node and its edge token: 5 cases);
  - path encoding: the edge tokens on the shortest path, up to 4, with a learned weight per hop
    and head, averaged.
- **Bias on reading the patches:**
  - per head, by the token's distance to the screen;
  - plus a learned bias between a slot's object (and its slot link) and the patches under that
    slot.
- **Width:** the MLP is narrower (5,688) so that the structure's parameters keep the count
  matched.
- **Views:** 5 reads `full`, 5a reads `commands`.

## Experiment 6: Qwen's graphs over time, the only route from vision (`tconv_temporal`)

Decided 2026-11-03, after the results of 1–5 (proposal-experiments/index.md, "Experiment 6").

- **No base transformer, no vision skip:**
  - the projected patches and the CLS are sources;
  - the action node starts from a learned vector;
  - nothing about the screen reaches the action except through Qwen's graph.
- **Each round, as in E5's B:**
  - one PyG `TransformerConv` per relation (8 heads), summed per node type;
  - then `LayerNorm(x + out)` and a GELU feed-forward with its own residual;
  - dropout 0.1.
- **The seven relations:**
  - `shows` (patches and CLS → nodes Qwen linked from vision);
  - `slot`;
  - `fallback` (patches with no path to the action → the task node);
  - `links` (Qwen's edges);
  - `to` (heads, `informs`, `readout`, and a backup task node → action);
  - `then` ×2 (the previous graph's same node → node; the previous action → action).
- **Recurrent over the window (user's option B):**
  - step t links to step t−5 (Qwen's previous graph) and reads that step's final states;
  - steps run in groups in order, so 4 rounds reach three graphs back.
  - "The same node" means the same kind, type word and text.
- **Backup task node:** in a step with no valid graph, the task sentence's vector + a learned
  vector, linked to the action.
- **Command dropout in training** (user, 2026-11-03; `graphs/command_drop.py`):
  - on half the ticks, every command node and its edges are removed;
  - a belief's edge into a removed command becomes an edge to the action, so the policy must
    also act from beliefs and vision;
  - nothing is dropped at validation or evaluation.
- **Evaluation:** stopped after 8 trials (0/8).

## Experiment 7: a vision subsystem plus a beliefs-only graph subsystem (`gps_dual`)

Decided 2026-11-04 (proposal-experiments/index.md, "Experiment 7"). No base transformer.

- **Vision subsystem:**
  - experiment 1's fabric over the projected CLS and the 576 projected patches;
  - the vision action starts from the CLS + a learned vector;
  - 4 GPS rounds, all 577 tokens updated;
  - MLP width 2,048 (fixed, the base transformer's).
- **Graph subsystem** over the `beliefs` view (no commands):
  - **tokens:** action, screen, belief nodes, edge tokens (as experiment 2's, in 496
    channels), with **16 random-walk encodings concatenated** in their own channels:
    `[feature (496); RWSE (16)]`. No Laplacian, no biases, no local conv.
  - **The action and screen** start from learned vectors (no screen content).
  - **Each round:**
    - first, the nodes Qwen linked from vision read the vision subsystem's final 577 tokens by
      cross-attention, and a slot's object reads the patches under its slot;
    - no other token reads vision;
    - then a GPS round with no local conv;
    - reading before the attention is the agent's choice.
  - **MLP width:** 5,001 (matched).
- **Step vector:** the vision action plus the graph action, unweighted.

## Evaluation of every proposal arm

The harness, worlds and Qwen settings are E5's (system2.md):

- 30 trials each of kill sheep and kill zombie (zombie held out of training);
- a different world per trial, the same worlds for every arm;
- 600 ticks;
- no command history;
- 8 simulators;
- every trial on video.

Experiment 1 runs without Qwen. Results:
[../proposal-experiments.md](../proposal-experiments.md).
