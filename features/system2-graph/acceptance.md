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

## E5: Qwen-Written Task Graphs (proposed 2026-10-13; awaiting the user's agreement)

Design: [e5-design.md](./e5-design.md). The question (user): can System 1,
reading Qwen's graphs with no task token, stay as good as E4-min on sheep
while being general, and does graph structure (arms B, C) beat full
attention (arm A) over the same nodes?

**Fixed across arms and runs:**
- the same annotation (one decoding, chosen at stage 1) and the same data
  pipeline as E4-min; the arms differ only in the module that reads the
  graph;
- evaluation with the published protocol (`research/benchmarks/task-suite.md`):
  30 trials per task, worlds as E4, kills counted by tick 300; any longer
  budget reported alongside, never instead;
- training and evaluation worlds, seeds and clips kept apart; validation on
  held-out players.

### Stage gates (annotation)

- **Stage 1** (about 20 recorded clips and 3 simulator rollouts), to pass:
  - belief and footage answers valid on at least 90% of ticks, and cut off
    at the token limit on at most 5%;
  - **commands track the player:** on the footage commands, balanced
    accuracy at least 0.15 above chance on camera left/right, moving
    forward and attack (each with at least 10 ticks of each label);
    the causal choice is reported, not gated;
  - **every graph reviewed** on the sheets by the user and the agent:
    objects correct for the last frame, nothing in the beliefs that needs
    the future, footage commands that describe the footage, memory not
    looping, subgoals sensible on crafting;
  - **training graphs look like evaluation graphs:** for each task both
    have (sheep, crafting table), the rollouts' belief validity and
    node-type shares within 10 points of the recorded clips of that task;
    every visible difference listed (e.g. the tutorial hint and chat lines
    on rollout frames). With 2 sheep rollouts and 1 crafting rollout this
    flags gross differences only.
- **Stage 2** (300–500 clips): the stage-1 thresholds hold on the larger
  set; 30 random graphs reviewed; the full-annotation cost quoted and
  approved before stage 3.

### Experiment outcomes

- **S1 (the task token replaced by Qwen's nodes, arm A):** sheep holds: the
  kill rate by tick 300 is not clearly below E4-min's T3+qwen (16/30); a
  drop is "clear" when the paired-world comparison gives p < 0.05.
- **S2 (full graph; arms A, B, C):**
  - **general:** on a mob held out of training (none of its clips trained
    on), the best arm's success rate has a 95% interval that excludes 0
    (E4-min's task-token policy cannot be given a task it never saw); the
    crafting-table rate is reported with its interval;
  - **structure claim:** B or C beats A by more than the spread over at
    least 2 seeds, on the held-out tasks. Otherwise the result is reported
    as "no advantage from structure";
  - **watched, not only counted:** rollout videos show successes reached by
    acting on the target (approach and hit, or the right clicks), not by an
    exploit or chance.

## Budget

- About $13 for E0–E4; the cumulative cap is $30 (spend at the start:
  about $14.56).
- Each launch is quoted to the user first.
