# Architecture of the Original Setup (E5 and the Proposal Experiments)

Parent: [../index.md](../index.md). **Kind:** a technical specification for the report's
methodology. It holds facts with sources and is not report prose.

- **Source:** the code at `main` on 2026-11-11.
  - E5's modules are kept exactly as trained, so their checkpoints still load
    (`src/mcgnn/qwen_fusion.py`, docstring).
  - The proposal's modules are in `src/mcgnn/fabrics/`.
- **Parameter counts:** computed 2026-11-11 by building each policy from the current code at
  the trained size.

## The arms covered

| Label | Unit | `fusion` arm | Graph view | File |
|---|---|---|---|---|
| A | E5 | `qwen_dense` | `full` | [system1/e5-arms.md](./system1/e5-arms.md) |
| B | E5 | `qwen_transformer` | `full` | [system1/e5-arms.md](./system1/e5-arms.md) |
| test 1 | E5 | `qwen_dense` | `phrases` | [system1/e5-arms.md](./system1/e5-arms.md) |
| test 2 | E5 | `qwen_transformer` | `commands` | [system1/e5-arms.md](./system1/e5-arms.md) |
| 1 | proposal | `gps_patches` | `none` (no Qwen) | [system1/exp1-patches.md](./system1/exp1-patches.md) |
| 2, 2a | proposal | `gps_graph` | `full`, `commands` | [system1/exp2-3-graph-tokens.md](./system1/exp2-3-graph-tokens.md) |
| 3, 3a | proposal | `gps_graph` | `full_phrases`, `phrases` | [system1/exp2-3-graph-tokens.md](./system1/exp2-3-graph-tokens.md) |
| 4 (4a not run) | proposal | `gps_json` | `full_json` (`commands_json`) | [system1/exp4-json.md](./system1/exp4-json.md) |
| 5, 5a | proposal | `gps_structure` | `full`, `commands` | [system1/exp5-structure.md](./system1/exp5-structure.md) |
| 6 | proposal | `tconv_temporal` | `full`, plus command dropout | [system1/exp6-temporal.md](./system1/exp6-temporal.md) |
| 7 | proposal | `gps_dual` | `beliefs` | [system1/exp7-dual.md](./system1/exp7-dual.md) |

The mapping of experiments to arms and views is in `src/mcgnn/proposal.py`, `EXPERIMENTS`.

- Arm C of E5 (`qwen_gcn`) was never evaluated, so it is not described here.

## The two systems in one decision step

```
              every 1 s (5 decision steps)                       every decision step (5 Hz)
 frames ──► System 2: frozen Qwen3.5-9B ──► graph (held 5 steps) ──┐
            belief call + command call                             │
                                                                   ▼
 frame ──► frozen DINOv3 ViT-L/16 ──► 576 patch tokens (+ CLS) ──► System 1 (trained policy)
                                                                   projection → base transformer
                                                                   → fabric (reads the graph)
                                                                   → causal temporal transformer
                                                                   → action heads (4 ticks, 20 Hz)
```

- [system2.md](./system2.md) — System 2 (Qwen):
  - what it sees and writes, and how;
  - how its answer becomes System 1's graph;
  - the views;
  - text features.
  - These are shared by E5 and the proposal, except views that exist only in the proposal.
- [qwen-prompts.md](./qwen-prompts.md) — Qwen's three prompts, verbatim, and the tick-by-tick
  workflow in training and evaluation.
- [system1/](./system1/index.md) — System 1: every architecture trained, checked against the
  code that trained it; the shared trunk, E5's four arms, and one file per proposal fabric.

## E5 against the proposal: what changed in System 1

| | E5 (A, B, tests 1, 2) | Proposal (1–7) |
|---|---|---|
| Base transformer's first token | a learned constant ("no task", vocabulary of 1) | DINOv3's CLS token, through the patches' projection, plus a learned position |
| Graph module | A: `nn.MultiheadAttention`; B: PyG `TransformerConv` per relation (`HeteroConv`) | PyG `GPSConv` (1–5, 7), or PyG `TransformerConv` (6) |
| Graph's edges | B: message passing along them; A: ignored | 2–4: edges become tokens with no connectivity; 5: connectivity given (GINE, encodings, biases); 6: along them, as B; 7: edges as tokens plus random-walk encodings |
| Patches | sources only (B: edges into nodes; A: keys and values) | read by cross-attention after every round (2–5); updated tokens (1, 7's vision part); sources (6) |
| Dropout in the graph module | none | 0.1 |
| Graph-module parameters | A matched to B (36.25M) | each matched to E5's B as trained (36,250,624); 6 and 7 also absorb the removed base transformer's 6,304,768 |
| Training-loss fix `3b72750` | not included (trained before it) | included |

## Decided by the user and the agent's interpretations

- Mechanisms the user decided are marked "user" with a date in the canonical designs:
  - [../../system2-graph/e5-spec.md](../../system2-graph/e5-spec.md);
  - [../../proposal-experiments/index.md](../../proposal-experiments/index.md), "Decisions"
    and "Experiment 6/7".
- Several details are **the agent's choices, still recorded as awaiting the user's review**.
  The files here mark them "(agent's choice)". If the report states one as a design decision,
  check it first.
