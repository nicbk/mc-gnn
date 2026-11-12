# System 1: Every Architecture Trained in E5 and the Proposal Experiments

Parent: [../index.md](../index.md). **Kind:** a technical specification for the report's
methodology, with facts and sources. It is not report prose.

## How this was checked (2026-11-11)

- **The code that trained each arm:** every training record stores a hash of the package
  source (`runs.code_tree_hash`). I matched each hash to a git commit by hashing every commit's
  `src/mcgnn` tree.

  | Arm | Trained at commit | Date |
  |---|---|---|
  | E5 B | `73bc10c` | 2026-10-15 |
  | E5 A | `b7d784b` | 2026-10-15 |
  | E5 tests 1, 2 | `b331f01` | 2026-10-15 |
  | 1, 2, 2a, 5, 5a | `316179d` | 2026-11-03 |
  | 4 | `d178bb3` | 2026-11-03 |
  | 3, 3a | `fb542cd` | 2026-11-03 |
  | 6 | `d932644` | 2026-11-03 |
  | 7 | `b10cb8b` | 2026-11-04 |

- **The modules at those commits equal today's:**
  - every arm's policy, built at its training commit, has the same parameter count as today's
    code;
  - the diffs to `main` in the modules each arm uses only add code for later arms (6, 7) or
    refactor without changing the computation. E5's B forward pass and edge assembly are
    unchanged since `73bc10c`.
  - The descriptions here therefore read the current code
    (`src/mcgnn/policy.py`, `src/mcgnn/qwen_fusion.py`, `src/mcgnn/fabrics/`).
- **Library:** PyTorch Geometric **2.8.0** (`pyproject.toml`). The formulas for
  `TransformerConv`, `GPSConv` and `GINEConv` were read from its installed source.
- **Parameter counts:** computed by building each policy at the trained size.

## Files

| File | Arms |
|---|---|
| [trunk.md](./trunk.md) | the part every arm shares: features, projection, base transformer, temporal stack, heads, loss, acting, training recipe |
| [e5-arms.md](./e5-arms.md) | E5's A (full attention), B (graph transformer), test 1, test 2 |
| [gps-blocks.md](./gps-blocks.md) | the proposal's shared blocks: `BiasedGPSConv`, `PatchReader`, parameter matching |
| [exp1-patches.md](./exp1-patches.md) | experiment 1 |
| [exp2-3-graph-tokens.md](./exp2-3-graph-tokens.md) | experiments 2, 2a, 3, 3a |
| [exp4-json.md](./exp4-json.md) | experiment 4 (4a not run) |
| [exp5-structure.md](./exp5-structure.md) | experiments 5, 5a |
| [exp6-temporal.md](./exp6-temporal.md) | experiment 6 |
| [exp7-dual.md](./exp7-dual.md) | experiment 7 |
| [e5-vs-proposal.md](./e5-vs-proposal.md) | every difference between E5's arms and the proposal's, part by part |

What Qwen writes, and how it becomes the graph these modules read (nodes, edges, views), is in
[../system2.md](../system2.md).

## All arms at a glance

`d` = 512 and 8 heads everywhere; 4 rounds in every graph module.

| Arm | First token of the base transformer | Base transformer | Graph module | Graph view | Graph-module parameters | Policy parameters |
|---|---|---|---|---|---|---|
| E5 A | learned constant | yes | full attention (`nn.MultiheadAttention`), edges ignored | `full` | 36,248,584 | 60,497,474 |
| E5 B | learned constant | yes | `TransformerConv` per relation, along Qwen's edges | `full` | 36,250,624 | 60,499,514 |
| E5 test 1 | learned constant | yes | A's module | `phrases` | 36,248,584 | 60,497,474 |
| E5 test 2 | learned constant | yes | B's module | `commands` | 36,250,624 | 60,499,514 |
| 1 | DINOv3 CLS | yes | GPS over action + 576 patches, no graph | `none` | 36,248,596 | 60,497,486 |
| 2, 2a | DINOv3 CLS | yes | GPS over graph tokens (nodes + edge tokens), no connectivity; cross-attention to patches | `full`, `commands` | 36,251,148 | 60,500,038 |
| 3, 3a | DINOv3 CLS | yes | as 2 | `full_phrases`, `phrases` | 36,251,148 | 60,500,038 |
| 4 | DINOv3 CLS | yes | GPS over a JSON document's tokens; cross-attention to patches | `full_json` | 36,251,664 | 60,500,554 |
| 5, 5a | DINOv3 CLS | yes | as 2, plus GINE, encodings, attention biases | `full`, `commands` | 36,249,024 | 60,497,914 |
| 6 | DINOv3 CLS (as a source) | **no** | `TransformerConv` along Qwen's edges, linked over time; vision only through the graph | `full` + command dropout | 42,557,440 | 60,501,562 |
| 7 | DINOv3 CLS (vision part) | **no** | vision GPS + belief-graph GPS, outputs summed | `beliefs` | 42,555,300 | 60,499,422 |

- **Matching:**
  - E5's A is matched to B by widening A's feed-forwards.
  - The proposal's graph modules are matched to **E5's B as trained (36,250,624)** by setting
    their MLP width.
  - 6 and 7 are also given the removed base transformer's 6,304,768.
  - All policies are within 4,100 parameters of each other.

## Things the counts hide (both found while preparing this record)

- **Arm A carries 525,824 parameters it never uses.** These are `edge_proj` (524,800) and the
  `reads` and `slot` edge vectors (512 each).
  - They are built for every E5 arm, and A's full attention reads no edges.
  - They are counted when A is matched to B, so A's **used** module has 35,722,760 parameters,
    1.5% fewer than B's.
- **Experiment 6 has about 4.2M parameters that get no gradient.** These are the query and key
  weights of the `past_action → action` relation, 1.05M per round.
  - Every action has exactly one past action, and a softmax over one edge is always 1.
  - The design records this (proposal-experiments/index.md, "Experiment 6"); the user kept it
    as built.
