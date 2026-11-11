# Experiment 4: the Graph as One JSON Document, Read Token by Token (`gps_json`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/graph.py` (mode `json`),
`src/mcgnn/graphs/json_document.py`, `src/mcgnn/text_embedding.py` (`token_states`).

- **Trained at:** `d178bb3`.
- **Experiment:** "a fully connected transformer over the graph written as one JSON document".
- **Experiment 4a** (the commands-only view) was **not run**.

## The document (agent's interpretation 3, awaiting review; two points decided by the user)

- **Contents:** a JSON list of `[source, edge, target]` triples covering the assembled graph:
  - Qwen's edges among its own nodes;
  - the screen's edges, from `"screen"`;
  - the edges into `"action"` (`controls`, `informs`, `readout`).
  - Every node has an edge to the action, so every node appears at least once.
- **Node names:**
  - each node is written `"<type>: <text>"`;
  - labels repeated within a tick are numbered (`"command: click #2"`; user, 2026-11-03). This
    happens in 7.0% of training ticks.
- **Slot links are not written.** The difference from experiment 2, which reads one token per
  slot link, is an open point awaiting the user.
- **Length:** mean 259 tokens, maximum 989 over the training ticks.

## Tokens and their starting vectors

- **Document tokens:**
  - the document is split by Qwen3-Embedding's tokenizer, which appends `<|endoftext|>`;
  - a token's vector is its **final hidden state over the whole document**, L2-normalised
    (user, 2026-11-03);
  - the `<|endoftext|>` token's vector equals the recipe's vector of the whole document.
- **Starting vector:** `x_k = text_proj(state_k) + position(k)`.
  - `position` is learned, with 2,048 entries; a longer document is cut, keeping
    `<|endoftext|>` last.
  - Tokens have no type or kind.
- **The action** (position 0): `summary + v_action`.
- **No screen token.**
- **Vectors:** computed once for the training table (`node_vectors.npy`, about 35 GB) and live
  at evaluation.

## Computation per step

The same as experiment 2: 4 × {`BiasedGPSConv` (no local conv, no bias; W = 6,404), then
`PatchReader` over all 576 patches}; the output is the action's final state.

## Parameters

| Part | Parameters |
|---|---|
| 4 × global attention | 4,202,496 |
| 4 × MLP (W = 6,404) | 26,258,448 |
| 4 × `PatchReader` | 4,206,592 |
| `position` (2,048 × 512) | 1,048,576 |
| `text_proj` | 524,800 |
| LayerNorms, `offset_proj`, vectors | 10,752 |
| **fabric** | **36,251,664** |
