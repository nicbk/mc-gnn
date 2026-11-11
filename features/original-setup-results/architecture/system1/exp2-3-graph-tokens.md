# Experiments 2, 2a, 3, 3a: the Graph as a Set of Tokens, No Connectivity (`gps_graph`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/graph.py` (mode `graph`),
`src/mcgnn/fabrics/tokens.py`.

- **Trained at:** `316179d` (2, 2a) and `fb542cd` (3, 3a).
- **Experiment 2:** "a fully connected transformer over the graph's nodes and edges, without
  their connectivity" (`proposal.EXPERIMENTS`).
- **Decided:** "the graph's nodes **and edges** as tokens, no connectivity, no positional
  encoding (so no order)" (user, 2026-11-03).
- **The token construction** below is the agent's interpretation 4, awaiting review.

## Tokens per step and their starting vectors

| Token | Starting vector |
|---|---|
| action (position 0) | `summary + v_action` (the CLS-position output of the base transformer) |
| screen (position 1) | `mean_p(patch_out_p) + v_screen` |
| Qwen node | `text_proj(e(text)) + type_proj(e(type word)) + kind_embed(belief or command)` |
| edge token, for each of Qwen's edges, screen → node edges, node → action edges | `text_proj(e(edge word)) + kind_embed(edge)` |
| edge token for a slot link (no word) | `v_slot + kind_embed(edge)` |

- `e(·)`: frozen Qwen3-Embedding-0.6B (1024-d).
- `text_proj` and `type_proj`: `Linear(1024 → 512)`; `text_proj` is shared by node texts and
  edge words. `kind_embed`: 3 entries.
- **Edges are tokens, not connections.**
  - An edge token carries its word, but nothing says which two nodes it joins.
  - Tokens have no positional encoding, so the graph is an unordered set.
  - **A test locks this in** (`tests/test_fabrics.py`): "attack → sheep, avoid → zombie" and
    the swapped wiring give identical outputs.

## Computation per step

```
4 × {
    x = BiasedGPSConv(x)            # no local conv, no bias: global attention over the step's tokens + MLP (W = 6,531)
    x = PatchReader(x, memory)       # every token reads all 576 patches; patches not updated
}
step vector = x[action]
```

- **Unlike E5's B, vision enters every token every round** through `PatchReader`, whatever
  Qwen linked to vision.

## The four arms, which differ only in the view (`graphs/views.py`)

| Exp | View | Tokens hold |
|---|---|---|
| 2 | `full` | every belief (with the task) and every command node; all their edges |
| 2a | `commands` | command heads and argument nodes; argument edges, screen → head, head → action; no beliefs, no task node |
| 3 | `full_phrases` | every belief; each command head merged with its arguments into one phrase node; edges that touched an argument move to its head |
| 3a | `phrases` | one phrase node per command; screen → phrase, phrase → action; no beliefs, no task node |

- The merging in 3 is the agent's interpretation 2, awaiting review.

## Parameters

| Part | Parameters |
|---|---|
| 4 × global attention | 4,202,496 |
| 4 × MLP (W = 6,531) | 26,779,148 |
| 4 × `PatchReader` | 4,206,592 |
| `text_proj`, `type_proj` | 524,800 each |
| LayerNorms | 8,192 |
| `kind_embed`, `offset_proj`, learned vectors | 5,120 |
| **fabric** | **36,251,148** |
