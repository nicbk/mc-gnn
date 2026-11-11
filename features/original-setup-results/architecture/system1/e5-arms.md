# E5's Graph Modules: A, B, Test 1, Test 2

Parent: [index.md](./index.md). Code: `src/mcgnn/qwen_fusion.py` (`QwenGraphFusion`, kept as
trained), `src/mcgnn/graphs/assemble.py`, `src/mcgnn/graphs/batch.py` (`vision_edges`).

- **Training commits:**
  - B: `73bc10c` (2026-10-15);
  - A: `b7d784b` (2026-10-15), the commit that made A "B's rounds with full attention";
  - tests 1 and 2: `b331f01`.
- **Not used:** E5's arm C (`qwen_gcn`) was never evaluated, so it is not described here.

## What every E5 module receives, per step

| Input | Shape | What it is |
|---|---|---|
| `patches` | `(G, 576, 512)` | the base transformer's patch outputs |
| `summary` | `(G, 512)` | the base transformer's first-token output (the constant "no task" token after mixing with the patches) |
| Qwen nodes | `Q` nodes | text, type word and kind (belief / command) of every node of the step's held graph; the arm's view applied first |
| Edges | lists | the assembled graph's edges (`assemble.py`, table in [../system2.md](../system2.md)) |

## The parts all four share

- **Initial Qwen node vector:**
  `x_q = text_proj(e(text)) + type_proj(e(type word)) + kind_embed(kind)`.
  - `e(·)` is the frozen Qwen3-Embedding-0.6B vector (1024-d, L2-normalised).
  - `text_proj` and `type_proj` are each `Linear(1024 → 512)`; `kind_embed` has 2 entries.
- **Initial action node:** `x_a = summary`.
- **Patches:** fixed sources. They are never updated and never receive messages.
- **Patch offset:** `o_p = offset_proj([dy, dx])`, where `offset_proj = Linear(2 → 512)` and
  `[dy, dx]` is the patch centre's offset from the frame centre, in [-1, 1].
- **Four rounds.** In each round, after the arm's mixing gives `m_t` for each updated node
  `x_t` (the Qwen nodes and the action, each with its own LayerNorm and FFN per round):

  ```
  h   = LayerNorm(x_t + m_t)
  x_t = h + FFN(h),   FFN = LayerNorm → Linear(512 → W) → GELU → Linear(W → 512)
  ```

- **Dropout:** none anywhere in the module.
- **Output:** the action node's final state, the step vector.

## Arm B: graph transformer along Qwen's edges (`qwen_transformer`)

- **Each round** is a PyG `HeteroConv` with one `TransformerConv` per relation (`aggr="sum"`).
- **Each `TransformerConv`:**
  - `in_channels = (512, 512)`, `out_channels = 64`, `heads = 8`, `concat=True`;
  - `edge_dim = 512`, `root_weight=True`, `beta=False`, no attention dropout.
  - Per destination node `i` and head, with `N_r(i)` the incoming edges of relation `r`
    (PyG 2.8.0 source):

    ```
    α_ij  = softmax_{j ∈ N_r(i)} ( (W3 x_i)·(W4 x_j + W6 e_ij) / √64 )
    out_i = W1 x_i + Σ_{j ∈ N_r(i)} α_ij (W2 x_j + W6 e_ij)
    ```

  - **The message `m_t`** is the sum over the relations that end at the node's type:
    - Qwen nodes: `shows` + `slot` + `links`;
    - action: `reads` + `to`.
    - Each relation adds its own root term `W1 x_i`, even where the node has no edges of
      that relation.

- **The five relations and their edge features `e_ij`:**

| Relation | Edges per step | `e_ij` |
|---|---|---|
| `patch → action` (`reads`) | all 576 patches | `o_p + v_reads` (learned) |
| `patch → qwen` (`shows`) | all 576 patches → each node Qwen linked from `vision` | `o_p + edge_proj(e(Qwen's edge word))` |
| `patch → qwen` (`slot`) | the patches under a lettered slot (≥ 20% overlap) → the slot's object | `o_p + v_slot` (learned) |
| `qwen → qwen` (`links`) | Qwen's own edges, directed as assembled | `edge_proj(e(edge word))` |
| `qwen → action` (`to`) | command heads (`controls`), Qwen's `informs` edges, the `readout` fallback | `edge_proj(e(edge word))` |

- `edge_proj = Linear(1024 → 512)`.
- **What the structure decides:**
  - which patches a node attends to: all 576 for a node Qwen linked to vision, the slot's own
    patches, or none;
  - which nodes reach which: along Qwen's edges, in their direction.
  - In 4 rounds, information travels at most 4 edges toward the action.
- **Width:** FFN `W` = 1,024 (2d).
- **Parameters:**

| Part | Parameters |
|---|---|
| 4 rounds × 5 `TransformerConv` | 26,255,360 (1,312,768 each) |
| FFNs (2 node types × 4 rounds) | 8,409,088 |
| `text_proj`, `type_proj`, `edge_proj` | 524,800 each |
| LayerNorms | 8,192 |
| `offset_proj`, `kind_embed`, edge vectors | 3,584 |
| **module** | **36,250,624** |

## Arm A: full attention over the same nodes (`qwen_dense`), the non-GNN baseline

- **The user's definition:**
  - "over the same nodes" (2026-10-13);
  - "all other variables/architecture decisions kept equivalent to arm B other than using
    fully connected transformer" (2026-10-15).
- **Each round:** one `nn.MultiheadAttention(512, 8)`, with no dropout and with in-projection
  bias.
  - **Queries:** `[x_a; x_q1 … x_qn]` (the action, then the step's Qwen nodes, padded to the
    batch's largest graph).
  - **Keys and values:** the queries, followed by the 576 fixed patch tokens
    `patch_p + o_p + v_patch` (`v_patch` learned), the same offset features that B puts on
    its patch edges.
  - The action query also gets a learned `v_action` added to its start.
  - **Mask:** padding keys only. Every real node attends to every node and every patch.
  - `m_t` is the attention output at the node's position; the same LayerNorm and FFN update as
    B follows.
- **What A never reads:**
  - Qwen's edges and their words;
  - which nodes Qwen linked to vision;
  - the slot links.
  - It sees what Qwen wrote, but not how Qwen connected it.
- **Width:** FFN `W` = **3,713**, widened so the module matches B's count
  (`matched_ffn_width`: each hidden unit of the 2 node types' FFNs over 4 rounds costs
  2·(2·512 + 1)·4 parameters).
- **Parameters:**

| Part | Parameters |
|---|---|
| 4 rounds × `MultiheadAttention` | 4,202,496 |
| FFNs (W = 3,713) | 30,458,888 |
| `text_proj`, `type_proj` | 524,800 each |
| LayerNorms, `offset_proj`, `kind_embed`, patch and action vectors | 11,776 |
| **built but never used:** `edge_proj`, `reads` and `slot` vectors | 525,824 |
| **module** | **36,248,584** (35,722,760 used) |

## Structure test 1: A's module over command phrases (`qwen_dense:phrases`)

- **The module** is A's exactly, with FFN width 3,713 and the same parameter count.
- **The view is `phrases`:**
  - the Qwen nodes are one node per command head, whose text is the head and its arguments in
    the vocabulary's order ("turn camera left fast"), type word "command", kind command;
  - every belief is removed, **the task node included**.
- **What attends:** the action and the phrase nodes, over the action, the phrases and the 576
  patches. As in A, edges are not read.
- **What it tests** (user, 2026-10-15): "If it matches B, the commands are enough and Qwen is
  only steering".

## Structure test 2: B's module over the command subgraph (`qwen_transformer:commands`)

- **The module** is B's exactly.
- **The view is `commands`:**
  - nodes: the command heads and their direction and manner nodes;
  - edges: `direction_of` and `manner_of` (argument → head); every patch → each head
    (`shows`, or Qwen's own word where it drew a screen edge to that head); each head →
    action (`controls`);
  - no beliefs, so no task node; arguments reach the action through their head.
- **What it tests:** whether separate argument nodes and edges recover B's result, if test 1
  falls short of B.
- **Agent's choices in the views**, awaiting review (`graphs/views.py`):
  - only heads get the screen edge;
  - the argument order in a phrase;
  - a head keeps its slot letter.
