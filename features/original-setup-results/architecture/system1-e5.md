# System 1: the Shared Trunk, and E5's Arms A, B, Test 1 and Test 2

Parent: [index.md](./index.md). Code: `src/mcgnn/policy.py` (trunk), `src/mcgnn/qwen_fusion.py`
(E5's arms, kept as trained), `src/mcgnn/configs/train.py`, `src/mcgnn/modal_e5.py`
(`e5_config`).

- **Shapes:** `B` windows, `S` = 16 steps per window, `G = B·S` step graphs, `Q` Qwen nodes in
  a batch, `d` = 512.

## The trunk (every arm, E5 and proposal)

| Stage | What it does | Shapes / sizes |
|---|---|---|
| Visual features | frozen DINOv3 ViT-L/16 at 512×288; 18×32 patch grid; int8 cache | `(B, S, 576, 1024)` (proposal: `(B, S, 1+576, 1024)`, CLS first) |
| Projection | `Linear(1024 → 512)` + learned spatial position per patch | `(B, S, 576, 512)` |
| First token | **E5:** a learned "no task" embedding (task vocabulary of 1: the task reaches E5's policies only through Qwen's nodes). **Proposal:** the CLS through the same projection + a learned position | `(B, S, 1, 512)` |
| Base transformer ("router") | 2 layers, pre-norm `nn.TransformerEncoderLayer`, 8 heads, FFN 2,048, dropout 0.1, over [first token; 576 patches] per step | 6,304,768 parameters |
| Graph module ("fusion"/"fabric") | reads the router's 576 patch outputs, its first-token output (the "summary") and the step's Qwen graph, and returns **one step vector**. Runs in float32 (PyG's scatter is not autocast-safe) | `(G, 576, 512)`, `(G, 512)` → `(G, 512)` |
| Temporal transformer | + learned temporal position (max 32 steps); 4 layers, as the router; **causal mask** | `(B, S, 512)` |
| Heads | 4 learned tick queries added to each step's output, LayerNorm; `Linear(512 → 8,641)` buttons and `Linear(512 → 121)` joint camera, per tick | `(B, S, 4, 8641)`, `(B, S, 4, 121)` |

- **Loss** (`policy.bc_loss`):
  - button cross-entropy over valid ticks;
  - camera cross-entropy only on ticks where the camera moved, as in VPT.
- **Acting:**
  - each step's 4 ticks (20 Hz) are sampled at temperature 1.0 (`configs/evaluate.py`);
  - the camera moves only when the sampled button class turns it on (VPT's meta-action).
  - At evaluation the policy reads the last 16 steps, the training window.

## E5's graph module: shared parts (`QwenGraphFusion`)

- **Initial node vectors:**
  - Qwen node: `text_proj(text) + type_proj(type word) + kind_embed(kind)`;
    - `text_proj` and `type_proj` are `Linear(1024 → 512)` on the frozen Qwen3-Embedding
      vectors;
    - kind is belief or command, a 2-entry embedding;
  - action node: the router's summary;
  - patches: the router's 576 outputs. **Patches are sources only, never updated.**
- **Rounds:** 4 (user, 2026-10-15). 4 is the smallest depth that reaches about 99% of nodes,
  ticks, task nodes and patch routes (`scripts/graph_reach.py`).
- **Update rule after each round's mixing**, for Qwen nodes and the action separately:
  `h = LayerNorm(x + out)`, then `x = h + FFN(h)`, where
  `FFN = LayerNorm → Linear(512 → W) → GELU → Linear(W → 512)`.
- **Dropout:** none in E5's graph modules (as trained).
- **Output:** the action node's final state is the step vector.

## Arm B: graph transformer along Qwen's edges (`qwen_transformer`)

- **Each round:** PyG `HeteroConv` with one `TransformerConv` per relation, summed per
  destination type.
  - Each `TransformerConv` has 8 heads of 64 channels, concatenated; `edge_dim` 512;
    `root_weight` on (PyG default).
  - Attention for each relation is a softmax over a node's incoming edges of that relation.
- **The five relations:**

| Relation | Edges | Edge feature (added to key and value) |
|---|---|---|
| patch → action (`reads`) | all 576 patches | `offset_proj(offset)` + learned `reads` vector |
| patch → Qwen (`shows`) | all patches → each node Qwen linked from `vision` | `offset_proj(offset)` + `edge_proj(Qwen's edge word)` |
| patch → Qwen (`slot`) | the patches under a lettered slot → its object | `offset_proj(offset)` + learned `slot` vector |
| Qwen → Qwen (`links`) | Qwen's edges | `edge_proj(edge word)` |
| Qwen → action (`to`) | `controls`, `informs`, `readout` | `edge_proj(edge word)` |

- **Sizes:**
  - `offset_proj`: `Linear(2 → 512)`; `edge_proj`: `Linear(1024 → 512)`;
  - FFN width `W` = 1,024 (2d);
  - **36,250,624 parameters** in the module; the policy has 60,499,514.

## Arm A: full attention over the same nodes (`qwen_dense`), the non-GNN baseline

- **The user's definition:**
  - "over the same nodes" (2026-10-13);
  - "all other variables/architecture decisions kept equivalent to arm B other than using
    fully connected transformer" (2026-10-15).
- **Each round:** one `nn.MultiheadAttention` with 8 heads.
  - **Queries:** the action node and the step's Qwen nodes, padded per graph.
  - **Keys and values:** those same queries, plus the 576 patches.
    - Each patch carries `router output + offset_proj(offset) + learned patch vector`, the same
      offset features that B puts on its patch edges.
    - The patches stay fixed.
  - The action gets a learned type vector.
- **Not read:**
  - Qwen's edges and their words;
  - the "vision" routing;
  - the slot links.
  - A sees what Qwen wrote, but not how Qwen connected it.
- **The same LayerNorm and FFN update as B.** The FFN width is widened to `W` = 3,713 so the
  module matches B's count (user, 2026-10-15; `matched_ffn_width`).
- **Sizes:** **36,248,584 parameters** in the module; the policy has 60,497,474.

## Structure test 1: A's module over command phrases (`qwen_dense:phrases`)

- **Module:** arm A's (full attention, the same widths).
- **Input:** the `phrases` view (system2.md).
  - Qwen's nodes are one node per command head, whose text is the head plus its arguments,
    embedded as one text.
  - Beliefs, the task node included, are removed.
- Because A ignores edges, the module attends over: the action node, the phrase nodes and the
  576 patches.
- **What it tests (user, 2026-10-15):** if it matches B, the commands are enough and Qwen is
  only steering.

## Structure test 2: B's module over the command subgraph (`qwen_transformer:commands`)

- **Module:** arm B's (TransformerConv along the edges).
- **Input:** the `commands` view.
  - Nodes: command heads plus their direction and manner nodes, joined by `direction_of` and
    `manner_of`.
  - Every patch → each head (`shows`, or Qwen's word where it drew one).
  - Each head → action (`controls`).
  - Beliefs removed.
- **What it tests:** whether keeping the arguments as separate nodes, with edges, recovers B's
  results, if test 1 does not.

## Training (all four; e5.md)

- **Recipe:**
  - 12 epochs, batch 64 windows of 16 steps (3.2 s, random crops), AdamW,
    weight decay 0.04;
  - lr 3e-4, linear warmup 100 steps, then cosine decay to 10% of the peak, gradient clip 1.0;
  - seed 0, one H100 each;
  - before the loss fix `3b72750`.
- **Data:** zombie clips held out. The view's graph table is built from the same 66,653-tick
  annotation.
