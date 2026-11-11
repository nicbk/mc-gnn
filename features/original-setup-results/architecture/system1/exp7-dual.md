# Experiment 7: a Vision Subsystem and a Beliefs-Only Graph Subsystem (`gps_dual`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/dual.py`, `src/mcgnn/fabrics/patches.py`,
`src/mcgnn/graphs/views.py` (`beliefs`).

- **Trained at:** `b10cb8b`.
- **Design:** proposal-experiments/index.md, "Experiment 7", decided 2026-11-04.
- **Experiment:** "a vision subsystem (experiment 1's GPS over the CLS and patches) and a graph
  subsystem over Qwen's beliefs with no command, its tokens' random-walk encodings in their own
  channels; their action nodes summed".
- **No base transformer:** as in experiment 6, both subsystems read the projected DINOv3 tokens
  directly.

## Vision subsystem: experiment 1's fabric

```
v_action_0 = CLS_proj + v_action
patch_p    = patch_proj_p + offset_proj([dy, dx]_p) + v_patch
4 × BiasedGPSConv over all 577 tokens            # no local conv, no bias, MLP width 2,048 (fixed: the base transformer's)
→ vision tokens V (577, 512): row 0 the vision action, rows 1–576 the patches
```

## Graph subsystem over the `beliefs` view

- **The view:** Qwen's belief graph with every command removed, including belief nodes Qwen
  typed as a command, direction or manner. Qwen still answers the command call at evaluation,
  and the view drops it.
- **Tokens:** the same layout as experiment 2's (action, screen, belief nodes, edge tokens),
  with starting vectors in **496 channels**, plus the **16 random-walk return probabilities**
  (on the token graph, as in experiment 5) concatenated in their own channels:

  ```
  x_i = [ f_i (496) ; rwse_i (16) ]
  ```

  | Token | `f_i` (496 channels) |
  |---|---|
  | action | `v_action_start`, learned (no screen content) |
  | screen | `v_screen_start`, learned (no screen content) |
  | belief node | `text_proj(e(text)) + type_proj(e(type word)) + kind_embed(belief)` |
  | edge token | `text_proj(e(word)) + kind_embed(edge)`; a slot link: `v_slot + kind_embed(edge)` |

  - There is no Laplacian, no attention bias and no local conv.
- **Reading vision, as the graph says:**
  - at the start of each round, **only** nodes Qwen linked from vision read `V` by
    cross-attention (`PatchReader`; all 577 rows: the vision action and the patches);
  - a slot's object reads only the patches under its slot;
  - every other (token, row) pair is masked to −∞;
  - a token that may read nothing keeps its state.
  - The graph action, the screen and the edge tokens see vision only through those nodes.
  - Reading **before** each round's attention is the agent's choice: read after it, the last
    round's reading could not reach the graph action.

  ```
  4 × {
      x = where(reads, PatchReader(x, V, mask), x)
      x = BiasedGPSConv(x)                 # no local conv, no bias; MLP width 5,001 (matched)
  }
  ```

## The step vector

```
step vector = V[0] (vision action) + x[graph action]          # unweighted sum
```

## Parameters

| Part | Parameters |
|---|---|
| Vision: 4 × attention + 4 × MLP (2,048) + norms + vectors | 12,612,096 |
| Graph: 4 × attention | 4,202,496 |
| Graph: 4 × MLP (W = 5,001) | 20,506,148 |
| Graph: 4 × `PatchReader` | 4,206,592 |
| Graph: `text_proj`, `type_proj` (1024 → 496) | 508,400 each |
| Graph: LayerNorms, `kind_embed`, learned vectors | 11,168 |
| **fabric** | **42,555,300** |
