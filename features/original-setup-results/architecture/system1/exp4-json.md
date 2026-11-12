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
  - a token's vector `state_k` is its final-layer hidden state in Qwen3-Embedding-0.6B,
    L2-normalised (user, 2026-11-03);
  - **the embedder is a causal decoder** (`Qwen3ForCausalLM`; rotary positions,
    `rope_theta` 1,000,000), so `state_k` depends only on tokens 0 … k, not on the rest of the
    document;
    - only the final `<|endoftext|>` vector has seen the whole document, which is why it equals
      the recipe's vector of the document;
    - the code docstrings and the canonical design describe the states as "over the whole
      document". That holds only for the last token (corrected here 2026-11-12).
- **Starting vector:** `x_k = text_proj(state_k) + position(k)`.
  - `position` is a learned `nn.Embedding(2,048, 512)`, indexed by the token's place in the
    document, starting at 0;
  - a longer document is cut, keeping `<|endoftext|>` last;
  - tokens have no type or kind;
  - there are no graph positional or structural encodings.
- **Positional information, then, comes from two places:**
  - the learned position in System 1;
  - the order the embedder's rotary positions and causal attention build into each state.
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
