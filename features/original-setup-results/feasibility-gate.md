# Feasibility Gate (the Non-GNN Baseline): Parameters and Results

Parent: [index.md](./index.md). Primary records: [../feasibility-gate/](../feasibility-gate/description.md)
(`acceptance.md`, `status.md`), [research/training/behavioural-cloning-recipe.md](../../research/training/behavioural-cloning-recipe.md),
[research/benchmarks/task-suite.md](../../research/benchmarks/task-suite.md). Runs: 2026-10-11 to 2026-10-12.

Citations: `S` = features/feasibility-gate/status.md, `A` = …/acceptance.md,
`R` = the behavioural-cloning recipe, `T` = the task suite, `TD` = research/datasets/training-data.md,
`RI` = features/run-inventory/runs.md (regenerated 2026-11-11). Code citations point to today's code;
the git history starts 2026-10-13, after the gate ran.

## Question and pre-registered criteria (A, written before any paid run)

- **Question** (description.md:5-8): can a non-GNN behavioural-cloning policy on cached
  frozen-encoder features reach a reasonable policy within budget, and which frozen encoder:
  V-JEPA 2 or DINOv3/DINOv2?
- **Hypothesis** (A:5-7): "a ~25M-parameter policy, trained by behavioural cloning on V-JEPA 2
  features of the GameWAM event clips, reaches at least the published VPT-BC to STEVE-1 success
  range on two benchmark tasks."
- **Metrics** (A:18-23):
  - offline: held-out button and camera log-likelihood and accuracy against the majority class;
    GUI-state probe;
  - online: success over 30 trials on kill sheep (reference 0.30–0.55) and craft crafting table
    (0.30–0.45), with Wilson 95%.
- **Pass** (A:27-28): online success within or above the reference ranges, and offline accuracy
  clearly above the majority baseline.
- **Fail option** (A:30-32): switch encoders if V-JEPA 2 is worse; if both fail, fall back to the
  pretrained VPT controller.

### Reference numbers (JARVIS-VLA Table 1, T:43-52)

| Agent | Sheep | Crafting table |
|---|---|---|
| VPT-BC | 0.55 | 0.30 |
| STEVE-1 | 0.30 | 0.45 |
| GROOT | 0.50 | 0.45 |
| Qwen2-VL, task fine-tuned | 0.93 | 0.83 |
| JARVIS-VLA | 0.97 | 0.87 |

## Data

- **Clips:** GameWAM `vpt_event` (`Yunncheng/gamewam-minecraft`, revision `80c60ccb…`). These are
  OpenAI VPT contractor gameplay, 640×360 at 20 Hz, Minecraft 1.16.5.
- **Clip shape:** 96 frames (4.8 s), ending at the event (tick 87), with no-op actions already
  skipped.
- **Nine target events** (GameWAM clip counts, TD:56-66):

  | Event | Clips |
  |---|---|
  | mine iron ore | 324 |
  | mine obsidian | 326 |
  | kill sheep | 325 |
  | kill spider | 325 |
  | craft crafting table | 325 |
  | craft diamond sword | 87 |
  | craft ladder | 323 |
  | craft cooked beef | 323 |
  | craft iron ingot | 325 |

  That is 2,683 target clips. Another 3,000 clips come from the same families (`craft_item`,
  `mine_block`, `kill_entity`), for **5,683 clips, 136,341 decision steps** (S:562-563).
- **Volume:** about 3.6 h in total, about 200× less data than STEVE-1 (TD:82-83).
- **Split by player**, 10% (seed 0). A first split leaked: 68% of validation clips shared a
  session with training (S:143-144). **656 held-out-player validation clips** (S:319-320).
  The plan said "by source recording" (A:11-12).
- **Kill supplement** (the camera-heads round only):
  - 5,851 more kill clips over 57 more events, about 140k steps (S:711-712);
  - about 10,300 training clips in all;
  - kill clips 59%, crafting 23%, each target task 2.8% (S:792-793).

## Encoders and features

- **Encoders:**
  - **V-JEPA 2 ViT-L** (`facebook/vjepa2-vitl-fpc64-256`, revision `b3c1679b…`, 326M parameters),
    each frame repeated to fill its 2-frame tubelet;
  - **DINOv3 ViT-L/16** (`facebook/dinov3-vitl16-pretrain-lvd1689m`, revision `ea8dc286…`, gated).
  - DINOv2-L was the pre-registered stand-in, replaced by DINOv3 once access was granted
    (S:129-133). **No DINOv2 result exists.**
- **v1 features:** frames squashed to 256×256; 16×16 tokens average-pooled to a 4×4 grid plus a
  mean token, i.e. 17 × 1,024 in fp16.
- **v2 features** (user's choice, S:440):
  - 512×288, aspect kept, no crop; **576 native 16 px tokens (32×18)**, no pooling;
  - int8 with an fp16 absmax scale per token (about 0.6 MB per step, about 74 GB per encoder);
  - the same round trip at evaluation.
- **Resolution probe** (DINOv3; S:410-438):
  - 2,453 menu frames from 60 held-out crafting clips;
  - pass set beforehand: ≥ 80% within 18 px and median ≤ 9 px.

  | Variant | Median | Within 18 px | Verdict |
  |---|---|---|---|
  | 256² squashed, 16×16 | 10.2 px | 77% | fail |
  | **512×288 native, 32×18** | **3.9 px** | **94%** | **pass** |
  | 512×288 pooled to 32 px | 12.0 px | 70% | fail |
  | 512×288 + PCA-256 | 5.2 px | 95% | pass |
  | 640×368 native, 40×23 | 3.6 px | 97% | pass |
  | 640×368 pooled to 32 px | 10.3 px | 77% | fail |

- **Spatial probe, cursor median error** (blind guess 64 px; S:386-399):

  | Grid | V-JEPA 2 | DINOv3 |
  |---|---|---|
  | 4×4 | 54 px | 57 px |
  | 8×8 | 38 px | 31 px |
  | 16×16 | 24 px | 17 px |

- **Run keys:**

  | Stage | V-JEPA 2 | DINOv3 |
  |---|---|---|
  | v1 extract | `594d9ba4` | `3cd14f51` |
  | v2 extract | `8c89eea4` | `b9ddf4c6` |
  | v2 pack (shared) | `ec62f86f` | |
  | supplement extract (DINOv3) | | `812311e6` |

## Policy (R:56-75; `src/mcgnn/policy.py`)

- **Size:** about 25M parameters, ROCKET-2-shaped. An exact count is not recorded.
- **Structure:**
  1. a projection from 1,024 to 512;
  2. a **router**: 2 transformer layers over the step's spatial tokens plus a task token (the
     component the GNN variants replace);
  3. a 4-layer causal temporal transformer, d = 512, 8 heads, feed-forward 4 × d, pre-norm,
     dropout 0.1;
  4. VPT's action heads: an 8,641-way button class plus a 121-way camera class (joint), 4 queries
     per decision step (5 Hz).
- **Task:** a learned event-ID token, dropped with p = 0.1.
- **Loss:** per-tick cross-entropy; the camera is trained only on ticks that move.
- **Camera:** MineStudio's mu-law quantiser (max 10°, mu 10, 11 bins per axis).
- **Window:** random 16-step (3.2 s) crops, because every event is at tick 87.

## Training (R:76-83; `configs/train.py`)

- **Shared settings:**

  | Setting | Value |
  |---|---|
  | Optimiser | AdamW |
  | Learning rate | 3e-4 |
  | Weight decay | 0.04 |
  | Warmup | 500 steps |
  | Schedule | cosine to 10% |
  | Gradient clip | 1.0 |
  | Batch / micro-batch | 64 / 16 |
  | Seed | 0 |
  | Precision | bf16 on L4 |
  | Epochs | 15 (the recipe said about 30; v1 peaked at epochs 12–13) |

- **Runs:**

  | Run | Train key | GPU | Time | Cost | Best val. loss |
  |---|---|---|---|---|---|
  | v1 V-JEPA 2 (17 tokens) | `d5b73b41` | L4 | ~290 s | $0.11 | 6.1686 |
  | v1 DINOv3 (17 tokens) | `82176705` | L4 | ~290 s | $0.10 | 6.1616 |
  | v2 V-JEPA 2 (576 tokens) | `c8d1161d` | L4 | 40 min | $1.36 | 6.110 (epoch 11) |
  | v2 DINOv3 (576 tokens) | `46f31a43` | L4 | 40 min | $1.37 | **5.941** (epoch 10) |
  | Camera heads, factorised (DINOv3 + kill supplement, 5 epochs) | `8d1b9f4f` | A100-80GB | 15 min | $1.10 | 6.2583 |
  | Camera heads, flow (same data) | `2a8e7859` | A100-80GB | 12 min | $0.88 | 2.9361 (different loss scale) |

- **v2 details:**
  - 1,185 optimiser steps;
  - about 150 s per epoch;
  - validation loss bottomed at epochs 10–11, and the train/val gap grew to about 0.9 by
    epoch 14 (S:604-606).
- The head-to-key mapping in the camera-heads round is inferred from their evaluations.

## Offline results

### v1 (656 held-out-player clips; S:322-330)

| | V-JEPA 2 | DINOv3 | Majority |
|---|---|---|---|
| Validation loss | 6.169 | 6.162 | — |
| Button accuracy | 0.370 | 0.372 | 0.223 |
| Camera accuracy (moved ticks) | 0.090 | 0.093 | 0.080 |
| Menu-open probe | 0.997 | 0.997 | 0.644 |

Per task: crafting table button 0.456 / 0.462, camera 0.170 / 0.167; sheep button
0.232 / 0.249, camera 0.086 / 0.091.

### v2 (S:591-597)

| | V-JEPA 2 | DINOv3 | Majority |
|---|---|---|---|
| Best val. loss | 6.110 | **5.941** | — |
| Button accuracy | 0.377 | **0.393** | 0.229 |
| Camera accuracy (moved ticks) | 0.093 | **0.103** | 0.076 |
| Crafting-table camera accuracy | 0.171 | 0.185 | — |
| Sheep button / camera accuracy | 0.243 / 0.081 | 0.276 / 0.086 | — |

- "DINOv3 is ahead of V-JEPA 2 on every metric … the camera gain is small … One seed, one
  split: preliminary" (S:599-603).
- Per-head held-out log-likelihoods and the v2 menu probe are not recorded.
- The majority baselines differ between v1 and v2 (0.223 against 0.229), unexplained.

### Camera-heads round (S:754-767)

| | Joint (v2, 15 epochs) | Factorised | Flow |
|---|---|---|---|
| Crafting-table camera accuracy | 0.185 | 0.170 | 0.010 |
| Crafting-table camera MAE | — | 1.18° | 1.24° |
| Sheep camera accuracy | 0.086 | 0.074 | 0.026 |
| Sheep camera MAE | — | 2.23° | 2.20° |
| Sheep button accuracy | 0.276 | 0.263 | 0.267 |

- Confounded: shorter training (795 against 1,185 steps) and different data. The control arm
  was declined.

### Camera predictability (moved ticks of the 656 clips; S:796-807)

| Predictor | All | Crafting table | Sheep |
|---|---|---|---|
| Previous tick's move (oracle) | 18% | 25% | 13% |
| Previous step's last tick | 10% | 15% | 6% |
| Policy (DINOv3, joint head) | 10% | 19% | 9% |
| MAE, "never move" | 1.88° | 1.28° | 2.28° |
| MAE, policy (factorised head) | — | 1.18° | 2.23° |

"On sheep the policy barely beats 'never move'" (S:811-812).

## Online evaluation

- **Protocol:**
  - JARVIS-VLA's released task configs, MineStudio 1.1.6;
  - step caps: sheep 300, crafting table 400;
  - success = the programmatic `kill_entity` / `craft_item` event;
  - one fixed world (seed 19961103), with trial seeds hashed from (seed, task, index), so
    every policy plays identical trials;
  - temperature 1.0; a fresh simulator per trial; 8 simulators on an L4.
- **The pre-registered 30-trial evaluation was never run** for any gate checkpoint. It was
  postponed "until after the first improvement" (S:657-658). Only 3-trial quick checks exist:

  | Round | Policy | Sheep | Crafting table |
  |---|---|---|---|
  | v1 | V-JEPA 2 | 0/3 | 0/3 |
  | v1 | DINOv3 | 0/3 | 0/3 |
  | v2 | **DINOv3** | **1/3** (Wilson 0.06–0.79) | **1/3** (0.06–0.79) |
  | v2 | V-JEPA 2 | 0/3 | 0/3 |
  | camera heads | factorised, camera temperature 0.5 | 1/3 | 0/3 |
  | camera heads | flow, noise 0.5 | 0/3 | 0/3 |
  | camera heads | flow, noise 1.0 | 0/3 | 0/3 |

- **Behaviour:**
  - v1 "wanders and stares at dirt walls"; the menu cursor "drifts into the top-left corner and
    stays there" (S:353-358).
  - **The user's reading of v2:** "The sheep kill looks lucky"; the crafting success went the
    intended way; "Cursor movement is still stochastic, and performance is still lacking in both
    tasks" (S:640-648).

## Decision and outcome

- **2026-10-12 (user):** "drop V-JEPA 2; continue with DINOv3 only", on the offline metrics and
  2/6 against 0/6 online (S:654-660).
- **No pass or fail verdict against the gate's own criteria was recorded.** The online criterion
  was never measured at 30 trials. Offline, buttons are well above the majority baseline and the
  camera only barely.
- The work continued into the System 2 graph programme ([system2-e0-e4.md](./system2-e0-e4.md)),
  which built on this DINOv3 extraction (`b9ddf4c6`) and supplement (`812311e6`).

## Costs and caveats

- **Spend at the gate's last entry: about $14.56** (S:738).
  - Offline v2 total $5.97; camera-heads round $3.88; v2 extraction $3.21 against $2.1 estimated.
  - Itemised in S and RI:171-197.
- **Caveats:**
  - one seed, one split;
  - the loss fix of 2026-10-15 (`3b72750`, camera loss weighting with gradient accumulation)
    came after these runs: "existing checkpoints … are results of the old objective" (R:147-167);
  - training menus have the recipe book open in about 60% of frames, while evaluation has it
    closed (S:400-403);
  - early stopping at the best epoch was asked for but not done (S:607-610).
