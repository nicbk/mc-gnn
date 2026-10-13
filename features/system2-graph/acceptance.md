# Acceptance: System 2 Grounded Graph

Written before any paid run of this unit (2026-10-12). Thresholds agreed with
the user.

**Fixed for every arm:**
- DINOv3 tokens of the gate extraction (`b9ddf4c6…`) plus the kill
  supplement;
- joint camera head; training config `HEADS_TRAIN` (5 epochs, warmup 100);
- A100-80GB; seed 0;
- validation on held-out players;
- target noise in training only: each target is dropped with probability
  0.15, and shifted by ±1 patch with probability 0.5.

## E0: Hindsight Targets and Tracker (Feature)

- **Pass:**
  - on about 40 held-out sheep clips, the tracked target's centroid patch
    lies inside SAM 2's mask (from the same seed point, propagated the
    same way) on at least 80% of the steps where SAM 2 sees it;
  - overlay videos are reviewed by the user.
- **Also reported:**
  - the share of kill-clip steps where the target is visible, off-screen
    with a bearing, or unknown;
  - the slope of the tracked bearing change against the camera move,
    which should be about −1 if the field of view is right.

## E1: How Should the Target Enter the Policy? (Offline)

- **Arms:**
  - **B0:** the same model with no target information;
  - **A:** the mask as a per-patch embedding at the router input;
  - **C:** the mask as patch→target edges;
  - **C-full:** edges from all patches, plus the mask as a node feature;
  - **C-rand:** edges from a random patch set of the same size.
- Every arm except B0 also gets the target's visibility, bearing, age and
  screen position.
- **Data sizes:** all training players, and a quarter of them (for B0, A
  and C).
- **Metrics,** on held-out `kill_entity:sheep` and
  `craft_item:crafting_table` clips:
  - step-level aiming error, in degrees, against never moving;
  - direction cosine on steps that move at least 2°;
  - camera entropy and the share of moves above 5° (jitter);
  - for menus, the cosine toward the next click;
  - aiming error on sheep steps where the target is off-screen with a
    bearing.
- **Pass, to go online:** the best arm cuts the sheep step-level aiming
  error by at least 25% against B0, and raises the menu cosine toward the
  next click.
- **Structure claim:** C beats C-full and A by more than the seed spread
  (a second seed for the top two arms). Without it, the result is reported
  as "no advantage from structure".
- Offline numbers use hindsight targets, so they are an upper bound for
  online use.

## E2: Can Qwen3.5 Point? (Probe)

- **Data:** about 300 held-out frames at System 2 ticks. Prompts are causal
  (only the current frame and the task), and outputs are forced to JSON.
- **Pass:**
  - **sheep:** the point lies within the target's hindsight mask, or one
    patch of it, in at least 70% of frames where the target is visible;
  - **menus:** the first predicted click is within one slot (20 px) of the
    true next click in at least 60% of frames;
  - **JSON:** valid in at least 98% of frames.
- **Also reported:** latency and tokens per call, for the evaluation cost.

## E3: Online, System 1 + Qwen

- **Pass:** 30 trials per task each, for B0 and for the best arm with Qwen.
  The best arm should improve on B0. Interval overlap is reported as it
  falls: at n = 30, only a difference of more than ~0.3 is clear.
- Reference range: sheep 0.30–0.55, crafting table 0.30–0.45.
- **Extra arm:** the camera temperature at 0.5.

## E4: Full Text Graph with Memory (Only If E3 Passes)

- **Superseded in part (2026-10-12):** the user decided to build E4 before
  E3's 30-trial run. The design, the new arms (R, T, T-Q, with or without
  pre-training) and the open questions are in [e4-design.md](./e4-design.md).
  The thresholds there are not agreed yet.

- **Arms:** Qwen's edges against fully connected, against no text nodes;
  and the selected annotation against a random one (the leakage
  measure).

## Budget

- About $13 for E0–E4; the cumulative cap is $30 (spend at the start:
  about $14.56).
- Each launch is quoted to the user first.
