# How System 1 Differs Between E5 (A, B, Tests 1–2) and the Proposal Experiments (1–7)

Parent: [index.md](./index.md). Sources:
- the per-arm files in this folder;
- `src/mcgnn/policy.py`, `src/mcgnn/modal_e5.py` (`e5_config`), `src/mcgnn/proposal.py`
  (docstring: everything but the arm is "unchanged from E5's runs").

## 1. Identical in every arm of both units

| Part | Setting |
|---|---|
| Visual features | the same cached DINOv3 ViT-L/16 patch tokens (extracts `b9ddf4c6…`, `812311e6…`, `5f1cae0f…`), 576 × 1024 per step |
| Projection | `Linear(1024 → 512)` + learned spatial position per patch |
| Base transformer, where present | 2 pre-norm encoder layers, d 512, 8 heads, FFN 2,048, ReLU, dropout 0.1 |
| Temporal transformer | 4 layers of the same kind, causal over the 16-step window, learned temporal positions |
| Heads | 4 learned tick queries + LayerNorm; `Linear(512 → 8,641)` buttons, `Linear(512 → 121)` camera |
| Graph module size | d 512, 8 heads, 4 rounds; computed in float32 |
| Qwen's graphs | the same 66,653-tick annotation (Qwen3.5-9B, same prompts); the same assembly into patch, Qwen and action nodes; the same text embedder (Qwen3-Embedding-0.6B) |
| Training data | 10,119 / 1,390 clips, split by player; zombie clips excluded |
| Optimiser and schedule | AdamW 3e-4, weight decay 0.04, warmup 100, cosine to 10%, clip 1.0, 12 epochs, batch 64, 16-step windows, seed 0 |
| Evaluation | the same harness and worlds; Qwen live with no command history; 30 trials per task; 600 ticks |

## 2. Differences in the trunk

| | E5 (A, B, tests) | Proposal |
|---|---|---|
| **First token of the base transformer** | `task_embed(0)`: one learned vector, the same at every step and every task (task vocabulary of 1). Carries no information about the frame or the task | **DINOv3's CLS token** of the step's frame, through the patches' projection, plus a learned position. Carries a global summary of the frame, but not the task |
| CLS features | not read | a separate stage re-ran the same encoder over the same frames and kept the CLS; the cached patches were checked identical and left unchanged. At evaluation the CLS is computed live |
| **Base transformer present** | yes, in all four | yes in 1–5a; **absent in 6 and 7**, whose graph modules read the projected patches and the projected CLS directly |
| What the graph module receives | router patch outputs `(G, 576, 512)` + router summary `(G, 512)` (the constant token after mixing with the patches) | 1–5a: the same two, the summary now at the CLS position. 6, 7: projected patches + projected CLS |
| Where the task reaches the policy | only through Qwen's nodes (none in the command-only views) | the same: the CLS is not a task signal. Experiment 1 has no Qwen, so no task signal at all |

## 3. Differences in the graph module

### The module families

| | E5 | Proposal |
|---|---|---|
| Building block | A: `nn.MultiheadAttention`. B: PyG `TransformerConv`, one per relation, combined with `HeteroConv` | 1–5a, 7: PyG `GPSConv` (`BiasedGPSConv`) + a cross-attention `PatchReader`. 6: PyG `TransformerConv` per relation, as B |
| Update after mixing | `LayerNorm(x + m)`, then `x + FFN(x)`, FFN = LN → Linear → **GELU** → Linear (B: width 1,024; A: 3,713) | GPS: `LN(x + attn)`, then `LN(out + MLP(out))`, MLP = Linear → **ReLU** → Dropout → Linear → Dropout (width by matching). 6: as B, width 512 |
| Norm placement | post-norm on the residual, plus a pre-norm inside the FFN | post-norm after each part (PyG's GPSConv layout), per-token LayerNorm |
| **Dropout** | **none** | **0.1** on attention weights, MLP and residual branches |
| Which nodes are updated | Qwen nodes and the action; patches never | 1: all 577 tokens, patches included. 2–5a: all graph tokens (nodes, edge tokens, screen, action); patches never. 6: Qwen nodes and the action. 7: the vision part updates all 577 tokens; the graph part its own tokens |
| Edges | B: messages along typed, directed edges. A: edges not read at all | 2–4: edges become tokens carrying their word, with no connectivity. 5: connectivity given through GINE, encodings and attention biases. 6: along edges, as B. 7: edge tokens plus random-walk encodings |
| Edge-type information | B: `edge_proj(word)` on keys and values; patch edges add the screen offset | 2–5, 7: an edge token `text_proj(word) + kind(edge)` (`text_proj` shared with node texts); 6: as B |
| How vision enters | B: only along Qwen's edges (all patches → the action; all patches → nodes Qwen linked to vision; slot patches → the slot's object). A: every query attends to all 576 patches | 2–5: **every token reads all 576 patches every round** (`PatchReader`), whatever Qwen linked (5 adds a learned bias). 6: only along Qwen's vision links, a fallback to the task node, and slots; **no direct patch → action edge**. 7: a separate vision subsystem, plus only Qwen-linked nodes and slot objects read it |
| Extra tokens | none: the action node and Qwen's nodes | a **screen** token (mean of the patches + a learned vector; not in 1, 4, 6), and **one token per edge** (2, 3, 5, 7) |
| Temporal links inside the module | none | 6 only: each step links to the same nodes and to the action of step t − 5 |
| Output | the action node's final state | the action token's final state; 7: the vision action plus the graph action |

### Parameter matching

- **E5:**
  - A's FFN is widened to match B: 36,248,584 against 36,250,624.
  - **525,824 of A's parameters are built but never used** (`edge_proj` and two edge vectors).
- **Proposal:**
  - every module's MLP width is set to match **E5's B as trained (36,250,624)**;
  - 6 and 7 are also given the removed base transformer's 6,304,768.
- **Both:** every policy is between 60,497,474 and 60,501,562 parameters.

## 4. Each E5 arm's nearest proposal counterpart

| E5 arm | Graph view | Proposal arm with the same view | What else differs |
|---|---|---|---|
| A (full attention over nodes + patches, edges ignored) | `full` | **2** (GPS over node and edge tokens, no connectivity) | 2 reads edge words as tokens, adds a screen token, updates every token, reads the patches by cross-attention instead of as keys and values; plus everything in §2, §3 and §5 |
| B (TransformerConv along edges) | `full` | **5** (GPS told the structure) as the "structure" arm; **6** (TransformerConv along edges, no base transformer) as the closest mechanism | 5: structure through GINE, encodings and biases, not message passing restricted to edges. 6: no base transformer, no direct vision → action, temporal links, command dropout |
| test 1 (A over phrases) | `phrases` | **3a** | as A against 2 |
| test 2 (B over commands) | `commands` | **2a** (no connectivity), **5a** (structure) | as B against 5 |

- **Shared graph tables:** experiments 2, 2a and 3a read **the same graph tables** E5 trained on.
- **Rebuilt tables:** 5's and 5a's were rebuilt with the encodings and checked equal in every
  other array.

## 5. Differences in training

| | E5 | Proposal |
|---|---|---|
| Training code | before the loss fix `3b72750` (2026-10-15): camera loss averaged per window across micro-batches | after it: buttons and camera each averaged over the effective batch |
| Training commits | B `73bc10c`; A `b7d784b`; tests `b331f01` | `316179d`, `d178bb3`, `fb542cd`, `d932644`, `b10cb8b` (index.md) |
| Micro-batch | 16 | 16, except 1 (4), 4 and 7 (8); the effective batch is 64 in every arm |
| Command dropout | none | experiment 6 only: 0.5 of training ticks lose their commands |
| GPU | H100 | H100; 1 and 5 on H200 |

## 6. Consequences for comparing E5 with the proposal

**No E5 arm and proposal arm differ in only one thing.** Even the closest pairs (A against 2,
test 1 against 3a) differ in all of the following at once:

- the first token (constant against CLS);
- the graph module;
- dropout;
- the loss fix.

So a difference in results between the two units cannot be attributed to the graph module
alone. Within each unit the arms share everything but the module and view, so comparisons
inside a unit are clean in that sense, and still one seed per arm.
