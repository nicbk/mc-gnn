# System 2 Grounded Graph, E0–E4: Parameters and Results

Parent: [index.md](./index.md). Primary records: [../system2-graph/](../system2-graph/description.md)
(`acceptance.md`, `e4-design.md`, `status.md`, `e1_watch.jsonl`, `e1_epochs.jsonl`,
`e2b_sheep_audit.json`). Runs: 2026-10-12 to 2026-10-13 (UTC records).

Citations: `ST` = features/system2-graph/status.md, `AC` = …/acceptance.md, `E4D` = …/e4-design.md,
`W` = …/e1_watch.jsonl, `EP` = …/e1_epochs.jsonl, `AU` = …/e2b_sheep_audit.json,
`RJ`/`RM` = features/run-inventory/runs.jsonl / runs.md.

## Programme

- **Question** (description.md:6-10): "does a graph built from grounded task targets help the
  behavioural-cloning policy aim? … Does that structure beat full attention over the same
  information?"
- **Motivation:** the gate's policy on sheep: camera error 2.23° against 2.28° for never
  moving.
- **System 1** is the gate's policy plus a PyG heterogeneous graph after the dense router.
  - Nodes: 576 patches, task, up to K = 3 targets, action.
  - Edges: patch–reads→action, task→action, target–drives→action, task→target, target–next→target,
    plus the arm-specific patch–grounds→target.
  - 7 scalars per target: visibility, bearing, age, screen position.
- **Targets** (hindsight, no Qwen in training):
  - kill and mine clips: the object at the screen centre at the last attack, tracked backward;
  - crafting: the next three cursor clicks;
  - refreshed every 5 steps (1 s) and tracked in between by a DINOv3 patch tracker;
  - off-screen targets keep a dead-reckoned bearing.
- **Fixed for every arm** (AC:74-81):
  - the gate's DINOv3 extraction `b9ddf4c6…` plus the kill supplement `812311e6…`;
  - joint camera head; seed 0; validation on held-out players; A100-80GB;
  - target noise in training only: drop p = 0.15, ±1-patch shift p = 0.5.
- **Training recipe** (RJ): batch 64, micro-batch 16, lr 3e-4, weight decay 0.04, warmup 100,
  minimum lr 0.1×, grad clip 1.0, task dropout 0.1, 16-step windows; 10,163 training and 1,371
  validation clips.
- **Budget:** about $13 planned for E0–E4 under a $30 cap, from $14.56 already spent. Later
  raised to $42 working and a $50 ceiling. About $45.2 had been spent after E4-min (ST:837).
- **All E1–E4 checkpoints predate the training-loss fix `3b72750` (2026-10-15).** Whether it
  matters for them was not assessed.

## Summary

| Exp | Question | Outcome | Key numbers |
|---|---|---|---|
| E0 | Tracker centroid inside SAM 2's mask on ≥ 80% of SAM-visible steps | **Fail** (proceeded on the user's "best judgment") | 69% held-out (37 clips); false visible 44%; IoU 0.48 |
| E1 | Best arm cuts sheep aiming error ≥ 25% vs B0 and raises menu cosine; C beats C-full and A by more than the seed spread | **Fail**; "no advantage from structure" (one seed) | Sheep error / never-move: B0 0.967, best (C-full) 0.957, about 1% |
| E2 | Qwen3.5 points: sheep ≥ 0.70, menu ≥ 0.60, JSON ≥ 0.98 | **Fail** | 9B: 0.69 / 0.09 / 0.94; 4B: 0.62 / 0.03 / 0.97 |
| E2b | Told what to point at: sheep ≤ 10 px ≥ 0.80, result slot ≤ 8 px ≥ 0.60 | **Fail** | 9B sheep 0.61, slot 0.00–0.07 |
| E3 | Best arm + Qwen beats B0 at 30 trials | **Not run at n = 30** (3-trial check only) | C-full + 9B 1/3 vs B0 0/3 |
| E4-min, G1 | Qwen names the exit side on ≥ 80% | **Fail** (truth later judged invalid) | 3/20 |
| E4-min, G2 | Instructions steer yaw as instructed | **Fail** for T1, T2, T3; overridden | T2 turn sign 0.97, turn strength 0.43 |
| E4-min, online | R vs T3 + tracker vs T3 + Qwen, 30 sheep trials (no threshold agreed) | T3 + Qwen > R (paired), **not attributed** (four confounds) | 5/30, 12/30, **16/30**; p = 0.007 |
| Full E4, E4.1 | Text graph with memory, Qwen-chosen edges | **Not run** (dropped by the user, 2026-10-13) | — |

## E0: hindsight targets and the tracker, checked against SAM 2

- **Pass** (AC:85-89): on about 40 held-out sheep clips, the tracked centroid lies in SAM 2's
  mask on ≥ 80% of SAM-visible steps; overlay videos reviewed by the user.
- **Setup:**
  - SAM 2 prompted with four positive points on the crosshair's diagonals, 6 px out; a centre
    point had segmented the "+" overlay.
  - 77 calibration clips. The record says both "37 train / 40 val" and "tuned on 40, held-out
    37" (ST:84, 98, 105).
  - 72 tracker settings tuned.
  - Final tracker: period 5 steps, max 3 targets, grow 0.5, keep 0.45, redetect 0.65, max 40
    patches, search radius 3, template momentum 0.8, bearing expiry 25 steps, centring on.
  - Mine clips get no world targets.

| Measure | Value |
|---|---|
| Held-out centroid in SAM mask (SAM-visible steps) | **69%** (bar 80%) |
| False visible | 44% |
| IoU | 0.48 |
| Delivered targets, all 77 clips: visible / overlap with SAM | 67% / 66% |
| Bearing slope, tuned tracker (pitch / yaw) | −0.42 / −0.32 (SAM's own: −0.35 / −0.38) |
| Final targets visible (base / kill supplement) | 76% / 81% |
| Final targets' bearing slope (pitch / yaw) | −0.51 / −0.24 (base); −0.48 / −0.24 (supplement) |
| Mean target size | 19–20 patches |

- **Recorded:** "Below the pre-registered 80%: E0 fails as written" (ST:106-107).
  - The user said: "Proceed with what you think is best judgment."
  - It proceeded because "crafting targets are exact; sheep targets are about 2/3 right; every
    arm gets the same information" (ST:124-127).
- **Bugs:** region growth flooded (fixed by centring); a first E1 launch trained on targets that
  failed their own checks, so the gates are now enforced in code.
- **Camera scale** (resolved later): data degrees equal simulator degrees, about 4.6 px/° (ST:663-680).
- **Cost:** about $0.5.

## E1: how should the target enter the policy? (offline)

- **Arms** (AC:98-105):
  - **B0**: no target;
  - **A** (`feature`): the mask as a per-patch embedding;
  - **C** (`graph`): patch → target edges;
  - **C-full** (`graph_full`): edges from all patches plus the mask as a node feature;
  - **C-rand** (`graph_random`): edges from a random patch set of the same size.
  - All but B0 also get the target scalars.
  - **42,179,642 parameters** each (RJ).
- **Training:** 5 epochs (full data; 159 steps per epoch); quarter-data arms (B0, A, C) at 20
  epochs for about the same number of steps; one A100 per arm; one seed. The second seed for
  the top two arms was never run.
- **Metrics:** held-out sheep and crafting-table clips (hindsight targets, so an upper bound).

| Arm, full data | Val. loss | Sheep error / never-move | Sheep direction cosine | Menu click cosine |
|---|---|---|---|---|
| B0 | 6.246 | 0.967 | 0.311 | 0.171 |
| A (feature) | 6.273 | 0.969 | 0.302 | 0.086 |
| C (graph) | 6.221 | 0.963 | 0.357 | 0.222 |
| C-full | **6.214** | **0.957** | **0.384** | **0.223** |
| C-rand (epoch 3) | 6.282 | 0.972 | 0.312 | 0.166 |
| C at epoch 3 | 6.281 | 0.972 | 0.308 | 0.161 |

Source: ST:175-182.

- **Pooled-validation metrics at the last epoch** (EP):
  - aiming error 6.13–6.20° against 6.127° for never moving;
  - camera entropy about 3.9;
  - share of big moves 0.213–0.218 (human 0.2115);
  - off-screen error about 11.1° (never moving 11.318°).
- **Quarter data, matched epochs 8–9:** no separation (sheep error 0.976–0.986). C at quarter
  data, epoch 14: 0.927, not discussed in the record (W:57).
- **Human ceiling** (77 sheep clips): a human step move points toward a visible target with
  cosine 0.32, and toward an off-screen bearing with −0.03.
- **Counterfactual** (final checkpoints; a visible 2×2 target placed left/right/up/down; the
  cosine of the change in expected camera move with the target's direction):

  | Arm | Left | Right | Up | Down |
  |---|---|---|---|---|
  | A | +0.75 | +0.41 | +0.93 | +0.99 |
  | C | +0.79 | +0.72 | +0.88 | +0.94 |
  | C-full | +0.92 | +0.95 | +0.94 | +0.96 |

- **Recorded conclusions:**
  - "E1 fails its pre-registered bar. The best arm cuts sheep aiming error by about 1% against
    B0, against the 25% required."
  - "Structure does not help: graph_full ≥ graph; graph_random ≈ graph at matched epoch 3. The
    small gain over B0 … comes from the target information" (ST:186-193).
  - Later: "the policies learned to turn toward the target … The offline E1 metric was the wrong
    instrument" (ST:238-242).
  - Scope: this covers only the hand-specified grounding graph, with no Qwen (ST:210-217).
- **Cost:** about $12.8 for E1 proper, plus about $4.3 for a first launch on bad targets.
  Cumulative spend about $32.4 (over the $30 cap).

## E2 and E2b: can Qwen3.5 point?

- **Models:** Qwen3.5-4B (revision `851bf6e8…`) and Qwen3.5-9B (revision `c2022362…`), one L4
  each, greedy decoding, 0–1000 coordinates.
- **E2:** 286 held-out frames (136 sheep, 150 crafting). Causal prompts (current frame and
  task), JSON forced.

| Model | Sheep in mask ±1 patch (bar 0.70) | Menu 1st click ≤ 20 px (bar 0.60) | JSON valid (bar 0.98) | s/frame (batch 8) | Peak GPU |
|---|---|---|---|---|---|
| 4B | 0.62 [0.53, 0.69] | 0.03 (median 108 px) | 0.97 | 0.73 | 10.0 GiB |
| 9B | 0.69 [0.61, 0.76] | 0.09 (median 51 px) | 0.94 | 0.78 | 19.1 GiB |

- "E2 fails as pre-registered." The sheep masks are themselves about 70% right, so the scores
  understate Qwen. Menu points were "round generic coordinates".
- **E2b**: told what to point at, plus up to 2 narrowing rounds.
  - 150 sheep frames (truth: SAM 2 masks, hit ≤ 10 px) and 150 result-slot frames (hit ≤ 8 px).

| Model, round | Sheep ≤ 10 px (bar 0.80) | Slot ≤ 8 px (bar 0.60) | Slot ≤ 20 px |
|---|---|---|---|
| 4B, round 0 | 0.35 | 0.00 | 0.01 |
| 4B, round 2 | 0.43 | 0.07 | 0.26 |
| 9B, round 0 | 0.61 | 0.00 | 0.05 |
| 9B, round 2 | 0.61 | 0.07 | 0.23 |

- Both pre-registered metrics fail.
  - **Result slot:** a real grounding failure (the 9B answers x ≈ 448 px on almost every frame;
    the truth is about 392).
  - **Sheep:** an audit of the 9B's 59 round-0 misses (one labeller, not blind) found:

    | Category | Count |
    |---|---|
    | SAM truth wrong or partial | 24 |
    | another sheep | 9 |
    | genuine Qwen error | 10 |
    | unclear | 16 |

  - Re-scored after the fact, "points at a sheep" is 0.83: "evidence, not a pass".
- **Decision for E3:** 9B, no narrowing, sheep only.
- **Cost:** E2 about $0.26; E2b about $0.33.

## E3: online, System 1 + Qwen (sheep)

- **Pass** (AC:137-141): 30 trials per task each for B0 and the best arm with Qwen; the best arm
  should improve on B0 (reference sheep 0.30–0.55).
- **Run:** only a 3-trial check.
  - C-full + 9B (`GROUND_PROMPT`, no narrowing, refresh every 5 steps): **1/3** (the kill in
    47 steps);
  - B0: **0/3**;
  - same worlds.
- **The 30-trial E3 and the camera-temperature-0.5 arm were never run.** B0 was never evaluated
  at n = 30.
- **Bug found:** `GROUND_PROMPT` had no "not visible" answer, so with the sheep off-screen Qwen
  pointed elsewhere and the bearing was discarded.
- **The user's reading:** "the agent turns to the sheep too slowly, and cannot turn in a
  principled direction once the sheep leaves the view" (ST:481-482).
- **Cost:** about $1.5 for a stopped first attempt, plus $0.24.

## E4: as run, E4-min (instructions), the full E4 never run

- **The full E4 design** (text graph, memory, Qwen-chosen edges) was never built or run.
  - Its thresholds were never agreed (E4D:5-7).
  - E4 was built before E3 passed, by the user's decision (E4D:20-22).
  - E4 runs were dropped on 2026-10-13 (ST:975-976).
- **E4-min arms:**

  | Checkpoint | Definition | Key | Parameters | Epochs | Best val. loss* |
  |---|---|---|---|---|---|
  | R | E1's C-full (Watcher targets at evaluation) | `4c1f097d…` | (not in record) | 5 | 6.2138 |
  | T1 | C-full + an instruction node (7 phrases + none) | `b07e0cd0…` | 44,806,202 | 5 | 5.9627 |
  | T2 | T1 + an instruction skip to the action heads; 6 phrases | `b38e3df7…` | 45,068,858 | 5 | 5.9768 |
  | T3 | T2 + an action slot ("Attack." / "Walk forward.") | `def04edd…` | 45,068,858 | 12 | 5.7810 |

  \* Training instructions are programmatic hindsight (the next 1 s of the player's camera,
  with 30% dropout), and validation carries them with no dropout, so these losses are leaky.

- **Instructions:** embedded by Qwen3-Embedding-0.6B. At evaluation they come from the tracker
  or from Qwen3.5-9B ("watch" prompt: 3 frames plus Qwen's own note, every 5 steps). Same
  Watcher targets in every arm.
- **Gates:**
  - **G1** (Qwen names the exit side ≥ 80%): **3/20**. The truth was mostly invalid (SAM losing
    its mask is not an exit).
  - **G2** (instructions steer yaw):

    | Checkpoint | Result |
    |---|---|
    | T1 | lot sign 0.66 (bar 0.90); lot further 0.37 (0.80); up above down 1.00 |
    | T2 | turn sign 0.97; turn strength 0.43 (bar 0.80) |
    | T3 | turn sign 0.83; turn strength 0.19; attack lift 0.96; forward lift 0.86 |

    Overridden to go online.
- **3-trial sanity runs:**

  | Round | R | T + tracker | T + Qwen |
  |---|---|---|---|
  | T1 | 1/3 | 0/3 | 0/3 |
  | T2 | 0/3 | 0/3 | 1/3 |
  | T3 | 0/3 | 1/3 | 1/3 |

  A note lock-in bug affected every arm in the T1 and T2 rounds; it was fixed before T3.
- **The 30-trial run** (sheep only, 300-tick cap, one fixed world for all trials, the same
  worlds for every arm, 0 errors; ST:775-791):

  | Arm | Kills | Rate (Wilson 95%) | Median steps to kill | Eval key | Qwen calls |
  |---|---|---|---|---|---|
  | R | 5/30 | 0.17 (0.07–0.34) | 44 | `a9224f56…` | 389 |
  | T3 + tracker instructions | 12/30 | 0.40 (0.25–0.58) | 76 | `c0ba3985…` | 338 |
  | **T3 + Qwen instructions** | **16/30** | **0.53 (0.36–0.70)** | 132 | `2bf2f9dd…` | 334 |

- **Paired exact McNemar:**

  | Pair | Worlds won by only one arm | p |
  |---|---|---|
  | T3 + Qwen vs R | 13 / 2 | **0.007** (Fisher 0.006) |
  | T3 + tracker vs R | 10 / 3 | 0.09 |
  | T3 + Qwen vs T3 + tracker | 8 / 4 | 0.39 |

- **Recorded caveat:** "T3 differs from R in four ways at once: the instruction node; the direct
  path; the action slot; 12 against 5 epochs. The gain cannot yet be credited to the instructions
  alone" (ST:792-799).
  - The isolating control (T3 with blank instructions, about $0.9) was declined.
- **Not comparable with E5:** E4-min used one fixed world per task, while E5 and the proposal
  experiments vary worlds.
  - "E4-min's stored 16/30 (fixed world) is not [comparable]" (e5-spec.md:171).
  - No re-run on varied worlds.
- **Cost:** the 30-trial run about $2.6; all of E4-min (trainings, gates, sanity runs) about
  $10.7. Spend after E4-min about $45.2.
