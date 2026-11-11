# Experiment 6: Qwen's Graphs over Time as Vision's Only Route (`tconv_temporal`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/temporal.py`,
`src/mcgnn/graphs/command_drop.py`, `src/mcgnn/policy.py` (`NO_ROUTER_ARMS`).

- **Trained at:** `d932644`.
- **Design:** proposal-experiments/index.md, "Experiment 6", decided 2026-11-03 after the
  results of 1–5.
- **Experiment:** "a graph transformer along Qwen's edges with no base transformer and no
  vision skip: the patches reach the action only through Qwen's graph, which is linked to the
  previous three" (`proposal.EXPERIMENTS["6"]`).

## What it reads

- **No base transformer.** The fabric's **sources**, never updated, are:
  - each step's 576 projected DINOv3 patches (`Linear(1024 → 512)` + spatial position);
  - its projected CLS (+ `cls_pos`).
- **The action node starts from a learned vector** `v_action_start`, the same for every step.
  So nothing about the screen reaches the action except through Qwen's nodes.
- **Qwen node start:** `text_proj(e(text)) + type_proj(e(type word)) + kind_embed(kind)`, as in
  E5.

## Relations, one `TransformerConv` each (8 heads × 64, `edge_dim` 512, `root_weight` on)

| Relation | Edges | Edge feature |
|---|---|---|
| `source → qwen` (`shows`) | every patch and the step's CLS → each node Qwen linked from vision | patch: `offset + edge_proj(e(word))`; CLS: `v_cls + edge_proj(e(word))` |
| `source → qwen` (`slot`) | patches under a lettered slot → its object | `offset + v_slot` |
| `source → qwen` (`fallback`) | in a step with **no** vision link: every patch not under a slot, and the CLS → the task node(s) | `offset + v_fallback` (CLS: `v_cls + v_fallback`) |
| `qwen → qwen` (`links`) | Qwen's edges | `edge_proj(e(word))` |
| `qwen → action` (`to`) | heads (`controls`), `informs`, `readout`; the backup task node | `edge_proj(e(word))`; backup: `v_backup_edge` |
| `past_qwen → qwen` (`then`) | the previous graph's final state of **the same node** (same kind, type word and text; every match) → the node | `v_then` |
| `past_action → action` (`then`) | the previous graph's final action → the action | `v_then_action` |

- **Backup task node:** only in a step whose graph has no task node (an invalid Qwen answer).
  It starts as `text_proj(e(task sentence)) + v_backup_node` and is linked to the action.
  - The unrouted patches feed it.
  - It has no temporal links.
- **Learned vectors:** all start from N(0, 0.02²), not zero, since a zero input would give the
  weights it meets no gradient.

## Recurrence over the window (the user's "option B", 2026-11-03)

- **The link:** step `t` links to step `t − 5` (Qwen's previous graph, since graphs are held 5
  steps) and reads that step's **final** states, already computed.
- **The order:** the window's 16 steps run in groups `t // 5` (0–4, 5–9, 10–14, 15), in order;
  each group's 4 rounds run after the previous group's.
- **Reach:** the past arrives in one hop and carries its own past, so 4 rounds reach the action
  from three graphs back.
- **The first group** of a window has no past.

## Each round (as E5's B)

```
m_t = Σ_relations into t  TransformerConv_r(x)                 # HeteroConv, aggr = sum; every relation always present
h   = LayerNorm(x_t + Dropout(m_t))
x_t = h + Dropout(FFN(h)),  FFN = LayerNorm → Linear(512 → 512) → GELU → Linear(512 → 512)
```

- **Updated:** Qwen nodes and the action. Sources and past states are not updated.
- **Dropout:** 0.1.
- **Output:** the action's final state.
- **Width:** most of the matched budget goes into the 7 relations' convs, so the FFN width
  that matches is 512.

## Command dropout in training (user, 2026-11-03)

- **Why:** training commands are hindsight. Dropping them on half the ticks makes the policy
  also learn to act from beliefs and vision.
- **The rule** (`command_drop.py`), on a dropped tick (probability 0.5, one draw per window and
  tick, from the trainer's own generator):
  - every command node (heads and arguments) and its edges are removed;
  - a belief's edge into a removed command becomes an edge from that belief to the action,
    keeping its word.
- **Not applied** at validation or evaluation.

## Known properties (recorded; the user kept them as built)

- **About 4.2M parameters get no gradient** (7% of the policy, 1.05M per round): the query and
  key weights of `past_action → action`.
  - A softmax over a node's single incoming edge is always 1.
  - The same holds for `past_qwen → qwen` wherever a label occurs once in the previous graph.
  - The value, edge and root weights are used. `tests/test_temporal_fabric.py` asserts this
    exact set.
- **Not one change:** it changed the architecture and the graph input (command dropout)
  together, for budget.

## Parameters

| Part | Parameters |
|---|---|
| 4 rounds × 7 `TransformerConv` | 36,757,504 |
| FFNs (W = 512) | 4,210,688 |
| `text_proj`, `type_proj`, `edge_proj` | 524,800 each |
| LayerNorms | 8,192 |
| `offset_proj`, `kind_embed`, 8 learned vectors | 6,656 |
| **fabric** | **42,557,440** (= B's target + the base transformer's 6,304,768 + 2,048) |
