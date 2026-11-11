# The Proposal's Shared Blocks: `BiasedGPSConv`, `PatchReader`, Parameter Matching

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/layer.py`, `src/mcgnn/fabrics/__init__.py`,
`src/mcgnn/fabrics/tokens.py`.

- **Decided** (user, 2026-11-03; proposal-experiments/index.md, "Decisions"):
  - "Use PyG for every experiment: PyG's `GPSConv` in every fabric";
  - parameter counts "matched between all experiments; no parameter wasted".
- **Dropout:** 0.1 everywhere in these blocks (the policy's dropout), unlike E5's modules.

## `BiasedGPSConv`: one round of experiments 1–5 and 7

- **What it is:** PyG 2.8.0's `GPSConv.forward` (Rampášek et al., NeurIPS 2022), copied with
  one addition, an optional per-head additive attention bias (Graphormer style).
- **Without a bias, it computes what `GPSConv` computes.**
- For the flat tokens `x (N, 512)` of a batch's step graphs, sorted by graph:

  ```
  # 1. local message passing (experiment 5 only: GINEConv; absent elsewhere)
  h_local = LN1( Dropout(conv(x, edges, edge_attr)) + x )

  # 2. global attention over each graph's own tokens
  H       = to_dense_batch(x)                                   # (G, T_max, 512), padded
  h_attn  = MultiheadAttention(H, H, H, key_padding_mask, attn_mask = bias)   # 8 heads, dropout 0.1
  h_glob  = LN2( Dropout(h_attn) + x )

  # 3. combine and MLP
  out     = h_local + h_glob            # (h_glob alone where there is no local conv)
  x'      = LN3( out + MLP(out) ),   MLP = Linear(512 → W) → ReLU → Dropout → Linear(W → 512) → Dropout
  ```

- **Changes from `GPSConv`'s defaults** (agent's interpretation 4, awaiting review):
  - **LayerNorm per token** (PyG `LayerNorm`, `mode="node"`) instead of batch norm, which would
    mix the statistics of a batch's steps;
  - the MLP has the same layers as GPSConv's, but its width `W` is set by matching
    (GPSConv's own is 2·512);
  - with no local conv, `LN1` is not built.
- **Global attention is within one step's graph:** tokens of different steps never attend to
  each other. The temporal transformer, after the module, mixes steps.

## `PatchReader`: graph tokens reading the patches (experiments 2–5, 7)

```
x' = x + Dropout( MultiheadAttention( LN(x), K = V = memory, attn_mask = bias ) )
memory = patch outputs + offset_proj([dy, dx]) + v_patch       # (G, 576, 512), never updated
```

- Pre-norm cross-attention (PyTorch `nn.MultiheadAttention`, 8 heads, dropout 0.1), one per
  round, after the GPS round.
- **Experiments 2–4:** no bias, so **every token**, including the action, the screen and every
  edge token, reads all 576 patches every round.
- **Experiment 5:** a learned bias (see [exp5-structure.md](./exp5-structure.md)).
- **Experiment 7:** a mask restricting who reads (see [exp7-dual.md](./exp7-dual.md)).
- GPSConv has no cross-attention of its own, hence the separate block.

## Token layout per step (`fabrics/tokens.py`, `graphs/structure.py`)

| Local position | Token |
|---|---|
| 0 | the action (its final state is the step vector) |
| 1 | the screen (experiments 2, 3, 5, 7; not 4) |
| 2 … 1+n | Qwen's n nodes, in the table's order |
| then | one **edge token** per edge, in groups: Qwen's edges, the screen's edges to nodes, slot links, the edges into the action |

The batch is flattened graph by graph, then by local position: the layout PyG's
`to_dense_batch` takes.

## Parameter matching (`fabrics.matched_width`)

- **Method:**
  - build the fabric at MLP widths 1 and 2 on the meta device;
  - the count is linear in the width, so solve for the width that reaches the target, within
    one hidden unit per round.
- **Target:**
  - E5's B module as trained: `QwenGraphFusion(512, 8, 4, "qwen_transformer")` =
    **36,250,624**;
  - plus `extra` = the base transformer's 6,304,768 for experiments 6 and 7, which have none.

| Fabric | Width (trained = current code) | Fabric parameters | Difference from target |
|---|---|---|---|
| `gps_patches` (1) | 7,813 | 36,248,596 | −2,028 |
| `gps_graph` (2, 2a, 3, 3a) | 6,531 | 36,251,148 | +524 |
| `gps_json` (4) | 6,404 | 36,251,664 | +1,040 |
| `gps_structure` (5, 5a) | 5,688 | 36,249,024 | −1,600 |
| `tconv_temporal` (6) | 512 (FFN) | 42,557,440 | +2,048 |
| `gps_dual` (7) | 5,001 (graph part) | 42,555,300 | −92 |

- **The widths in the canonical design are off by one.** proposal-experiments/index.md,
  interpretation 6, records 7,812, 6,530 and 6,403 for the first three rows. Building the
  policy at each arm's training commit gives the widths above, which equal today's.
