# Original Setup: Consolidated Experimental Record

**Kind:** data record for the team's report on the negative result of the original project setup.
It contains facts, parameters and results with their sources, and no report prose.
**Compiled:** 2026-11-11.

- The figures were extracted from each unit's records and spot-checked against their source
  lines.
- The proposal experiments' counts were recomputed from the stored per-trial results, and their
  paired tests computed then for the first time.
- Every table cites its source, so any number can be traced.

## Scope

"The original setup" is the project as proposed (CS 224W, project type 1): **a behavioural-cloning
Minecraft policy on frozen visual features, with a reasoner's (Qwen3.5) task graph read by a GNN,
compared against non-GNN baselines** (high-level-research/DESIGN.md:31-36). It spans:

| Unit | Dates | File here |
|---|---|---|
| Feasibility gate: the non-GNN baseline, choice of encoder | 2026-10-11 to 10-12 | [feasibility-gate.md](./feasibility-gate.md) |
| System 2 grounded graph, E0–E4: hand-built target graph, Qwen pointing, instructions | 2026-10-12 to 10-13 | [system2-e0-e4.md](./system2-e0-e4.md) |
| E5: Qwen-written task graphs, graph transformer vs full attention | 2026-10-14 to 10-20 | [e5.md](./e5.md) |
| Proposal experiments 1–7: GPS fabrics, views, structure, JSON, temporal, dual | 2026-11-03 to 11-04 | [proposal-experiments.md](./proposal-experiments.md) |
| Dataset, training-data composition, evaluation tasks and protocol | — | [data-and-tasks.md](./data-and-tasks.md) |
| Spend, from Modal's bill | Oct–Nov | [costs.md](./costs.md) |
| Architecture of System 2 and System 1 (E5's A, B, tests 1–2; proposal 1–7) | — | [architecture/](./architecture/index.md) |

**Not in scope** (later directions, each with its own record):
- [VPT graph fine-tuning, route probe](../vpt-graph-finetune/index.md);
- [graph-contrastive training](../graph-contrastive-training/results-stage-a.md);
- [relational crafting](../relational-crafting/results-v6.md).

## Shared foundations

| Item | Value | Where defined |
|---|---|---|
| Training data | GameWAM `vpt_event` clips (OpenAI VPT contractor gameplay, 640×360, 20 Hz, Minecraft 1.16.5); 96-frame clips ending at the event | research/datasets/training-data.md |
| Visual features | **DINOv3 ViT-L/16** at 512×288, 576 tokens (32×18) per frame, int8 cache; extraction `b9ddf4c6…` + kill supplement `812311e6…` (+ `5f1cae0f…` from E5 on) | feasibility-gate.md |
| Decision rate | 5 Hz, 4 game ticks per decision | the BC recipe |
| Action space | VPT's: 8,641 button classes + 121 camera classes (joint), per tick | the BC recipe |
| Split | by player; validation = held-out players | — |
| Training seed | **0 in every run of every unit** (one seed per arm) | each unit |
| Simulator | MineStudio 1.1.6 on Modal, JARVIS-VLA's released task configs | research/benchmarks/task-suite.md |
| Benchmark tasks | kill sheep (reference 0.30–0.55), craft crafting table (0.30–0.45); from E5 on also kill zombie, held out of training | the task suite |
| Reasoner (System 2) | Qwen3.5-9B, revision `c2022362…` (Qwen3.5-4B also in E2) | e5.md, proposal-experiments.md |

## Evaluation protocols

**They differ between units, so successes are comparable only within a unit:**

| Unit | Worlds | Episode budget | Trials |
|---|---|---|---|
| Gate quick checks, E3, E4-min | **one fixed world per task** (trials differ only in the mob's offset and sampling) | 300 ticks (sheep), 400 (crafting) | 3 (gate, E3), 30 (E4-min) |
| E5, proposal 1–7 | **a different world per trial**, the same worlds for every arm | 600 ticks (30 s), with kills by tick 300 also reported | 30 per task |

## Headline results

| Unit | Comparison | Result | Pre-registered verdict |
|---|---|---|---|
| Gate | V-JEPA 2 vs DINOv3, offline / 3-trial online | DINOv3 ahead on every offline metric (button acc. 0.393 vs 0.377); online 2/6 vs 0/6 | 30-trial criterion never measured; no verdict recorded |
| E0 | Tracker vs SAM 2 | 69% centroid-in-mask (bar 80%) | fail |
| E1 | Graph arms vs B0, offline aiming (one seed) | best arm cuts aiming error about 1% (bar 25%); graph ≈ random edges | fail; "no advantage from structure" |
| E2 / E2b | Qwen pointing | sheep 0.69 / 0.61; menus 0.09 / 0.07 | fail |
| E3 | Qwen + graph arm vs B0 online | 1/3 vs 0/3; 30-trial run never done | not tested |
| E4-min | T3 + Qwen instructions vs R (30 sheep, fixed world) | 16/30 vs 5/30, McNemar p = 0.007, but four confounds | no threshold agreed |
| **E5** | **graph transformer (B) vs full attention (A), same nodes** | sheep 17 vs 12, zombie 15 vs 7; pooled 32 vs 19 of 60, p = 0.019 (not pre-registered) | **"Structure claim: not established"** (one seed; criterion needs two) |
| E5 | generalisation to the held-out zombie | B 15/30 (0.33–0.67) | met for B |
| **Proposal 5 vs 2** | **structure (GINE, encodings, attention biases) vs the same tokens without** | 26 vs 27 of 60; paired 10 vs 11, **p = 1.00** | no criterion recorded; the records' finding: "Graph structure did not help on these tasks" |
| Proposal, best arms | merged phrases (3), JSON document (4) | 35/60 each; vs 2: p = 0.12 and 0.17 | — |
| Proposal 1 | patches only, no graph, no task signal | sheep 7/30, zombie 26/30 (beats graph arms on zombie, p ≤ 0.004) | — |
| Proposal 6, 7 | temporal TransformerConv; dual with beliefs only | 0/8 (stopped); 7/60 | — |

## Caveats that apply across units

- **One training seed per arm, in every unit.** E1's and E5's pre-registered structure claims
  required two.
- **Hindsight leakage in training graphs:**
  - E1 targets, E4 instructions and E5/proposal commands are written from the future of the
    footage;
  - validation carries them too, so validation losses of arms that read them are not evidence;
  - at evaluation, Qwen chose commands that matched the hindsight commands about 1 tick in 100
    (vpt-graph-finetune/lessons.md:52-56).
- **Loss fix `3b72750` (2026-10-15):** the gate, E1–E4 and E5's four arms predate it. The
  proposal experiments were trained after it, so E5 and proposal numbers are not comparable at
  the checkpoint level.
- **Rollouts** (the user's reading, 2026-11-03/04): "Every arm that kills simply attacks whatever
  mob is nearby … No arm selects the tasked mob."
- **Multiple comparisons:** E5 reports 36 paired tests and the proposal table 36 more, with no
  correction. No p-value test was fixed in advance in either.
- **Different code versions across the runs of one unit** (the records' `code_tree`): listed in
  each file.

## Spend (Modal's bill, [costs.md](./costs.md))

| Period | Billed |
|---|---|
| October (gate, E0–E4, E5) | **$148.94** (yours $148.92, the teammate's $0.02) |
| November (proposal experiments 1–7) | **$137.72** (yours $76.42, the teammate's $61.30) |
| **Original setup, total** | **$286.66** |

Earlier spending outside Modal: about $50.
