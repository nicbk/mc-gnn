# Status: System 2 Grounded Graph

**State:** In progress (user + Claude Code session, 2026-10-12).

## Log

- **2026-10-12:**
  - Unit created after the user approved the programme. The user asked
    for every experiment to run today, with fast, parallel jobs.
  - Spend at the start: about $14.56; cap $30.
  - **Deviation:** one unit with five experiments, instead of one folder
    per experiment, to keep it to a single day.
- **2026-10-12 (implementation, free):**
  - `mcgnn/targets/` (geometry, tracker, hindsight, batch) and the stage
    `stages/targets.py` + `configs/targets.py`.
  - `mcgnn/fusion.py`: the PyG heterogeneous graph and the five E1 arms
    (`b0`, `feature`, `graph`, `graph_full`, `graph_random`; all have the
    same parameter count).
  - `mcgnn/aim.py`: step-level aiming metrics, jitter, the off-screen
    slice, and the cosine toward the next click.
  - Training reads targets (`TrainConfig.fusion`, `target_drop`,
    `target_shift`, `train_fraction`).
  - The agent keeps a `TargetSet` per episode and calls the System 2
    pointer every 5 steps (`EvalConfig.system2`).
  - New Modal app `modal_s2.py`; it includes the base app. Entry points:
    `system2_e0` (targets), `system2_e1` (8 arms in parallel) and
    `system2_e3` (online).
  - PyG 2.8.0 imports and runs with torch 2.8.0.
  - Two background agents are writing `scripts/modal_target_check.py`
    (E0's SAM 2 check) and `scripts/modal_qwen_probe.py` with
    `mcgnn/system2.py` (E2).
- **2026-10-12 (E0 + E1 launched, app `ap-kHdQo3yXyHfrv6zhoIRgX1`):**
  - The user approved E0 and E1 together. Estimate:
    - E0: about $0.4 for targets, plus about $0.15 for the SAM 2 check
      (launched separately once the targets exist);
    - E1: about $6.5–8.
  - Entry point `modal_s2.py::system2_e0_e1`.
  - Data keys, checked on the Volume:
    - extracts `b9ddf4c6…` (gate) and `812311e6…` (kill supplement);
    - targets `7dd31a51…` and `67f89077…`.
  - Adding PyG rebuilt the image's pip layer. That re-resolves
    `transformers>=4.56` and `torch>=2.8`, so check the versions recorded in
    the run records.
- **2026-10-12 21:23 UTC: E1 stopped (user asked for a progress check):**
  - **E0's targets failed the stage's own sanity checks.** Records `5b4a0ced…`
    (base) and `777afb41…` (supplement); $0.11; 80 s and 218 s wall.
    - The keys differ from those listed at launch because TrackerConfig moved
      before the launch. The launch-time waiter used the old keys, so the
      SAM 2 check and the Qwen probe never started.
    - World steps visible: 99.9%. Off-screen with a bearing: 48 of 73,875.
    - Bearing slope (expected about −1): −0.19 pitch, −0.06 yaw.
    - Downloaded supplement shard 0:
      - 90% of hindsight masks hit the 80-patch cap;
      - 87% include a centre patch;
      - the centroid moves about 2 patches per step.
    - **Diagnosis:** the region growth floods. With `grow_sim` 0.5, most of
      the frame around the crosshair clears the threshold. The "target" is
      then a centre-locked blob that ignores the camera. The likely cause is
      a large shared component in DINOv3's tokens, which makes unrelated
      patches look similar (the feature std is only 0.23, from the gate
      notes).
  - E1 was stopped after epoch 0 of the first arms: 8 A100 containers for
    about 7 min. **Estimated cost about $4.2.** Spend is now about $18.9.
  - **Lesson:** a run chained on unchecked inputs pays for training on bad
    data. The targets stage's own checks (coverage, bearing slope) were in
    its record before E1 started, but nothing gated E1 on them. **Fix:** the
    entry point refuses to train unless the targets record passes
    thresholds written down beforehand.
- **2026-10-12 (E0 calibration run):**
  - **First attempt** (`ap-NBLSuoal…`, stopped at 12 of 77 clips, about
    $0.08):
    - SAM 2's mask at the hit step was empty or about 48 px on 10 of 12
      clips.
    - The hit-step frames were inspected by eye: in 11 of 12 the crosshair
      is on the sheep. In every clip an attack starts at frame 82, five
      frames before the event.
    - **Cause:** a point prompt on the crosshair's centre makes SAM segment
      the white "+" overlay itself.
    - **Fix:** four positive points on the crosshair's diagonals, 6 px out.
      Checked locally on CPU: 9 of 12 single-frame masks are the sheep; 3
      are genuinely ambiguous (the crosshair is beside the sheep, or a hurt
      sheep at close range). Forward and backward propagation follow the
      sheep.
  - **Rerun** (`ap-69LIzHH6…`): 77 clips (37 train / 40 val players), with
    0 empty masks at the hit step. 412 s, **$0.135**.
    - Outputs in `outputs/target_check/f59324c35e7ede1b/`: tokens, frames,
      SAM masks and 8 videos.
  - **The crosshair probably also poisoned the DINOv3 tracker.** The white
    "+" sits in the same four centre patches in every frame, so a template
    seeded there can lock onto the screen centre.
    - New option `TrackerConfig.skip_crosshair`: those patches are never
      picked as the match.
    - Centring the tokens fixes the flooding on the 40 tuning clips:
      without centring, visible 99.8% and 74 patches; with it, 85.7% and
      19 patches.
  - Spend: about $19.1.
- **2026-10-12 (E0 tuning, free, local; `scripts/tune_tracker.py`):**
  - 72 settings were tuned on 40 training-player clips, with SAM 2 as
    ground truth.
  - **Chosen** (best hit − false_visible on train):
    - centred tokens; grow 0.5; keep 0.45; redetect 0.65; at most 40
      patches; crosshair not skipped.
    - `skip_crosshair` lowers hits by about 5 points and false visibility
      by about 4.
  - **Held-out (37 clips):**
    - the centroid lies in SAM's mask on 69% of SAM-visible steps.
      **Below the pre-registered 80%: E0 fails as written;**
    - false visible 44%;
    - IoU 0.48.
    - Delivered targets (refreshed every 5 steps), all 77 clips: visible
      on 67% of steps; they overlap SAM on 66% of SAM-visible steps.
  - **Camera scale (open question):**
    - SAM's own centroid bearing slope is −0.35 (pitch) and −0.38 (yaw),
      not −1. The tuned tracker's is −0.42 and −0.32, so it now moves with
      the object.
    - Phase correlation of the background gives 2.65 px per recorded
      degree of yaw (correlation −0.56 at zero lag), against 4.49 for a 70°
      vertical field of view.
    - So either the field of view is wider, or the recorded degrees
      overstate the in-game rotation. **To check:** the simulator's own px
      per degree, which decides whether trained camera magnitudes transfer.
  - The gates were recalibrated to the SAM-measured slope: [−0.6, −0.2],
    mean size ≤ 0.75 × cap.
  - **User decision:** "Proceed with what you think is best judgment".
    Proceeding with the tuned tracker:
    - crafting targets are exact; sheep targets are about 2/3 right;
    - every arm gets the same information.
  - Each epoch now prints a `WATCH` line: the arm, the validation loss, and
    sheep/crafting aim.
  - **E0 + E1 relaunched 22:02 UTC.** Expected first outputs:
    - targets: visible 55–90%, slopes in [−0.6, −0.2], 10–30 patches;
    - E1 epoch 0: validation loss about 6.7–6.9, about 170 s per epoch.
- **2026-10-12 (E2 result; app `ap-PPuOpHhr…`, about $0.21):**
  - **First launch** failed at model load: `device_map=` needs `accelerate`,
    which the image lacks. Fixed (load, then `.to(device)`) and the real
    `Pointer.__init__` was checked locally with a tiny saved Qwen3.5.
  - **Results:** 286 held-out frames (136 sheep, 150 crafting); greedy
    decoding; 0–1000 coordinates.

    | | Sheep: in mask ±1 patch (bar 0.70) | Menu: 1st click ≤20 px (bar 0.60) | JSON valid (bar 0.98) | s/frame, batch 8 | Peak GPU |
    |---|---|---|---|---|---|
    | 4B | 0.62 [0.53, 0.69] | 0.03 (median 108 px) | 0.97 | 0.73 | 10.0 GiB |
    | 9B | 0.69 [0.61, 0.76] | 0.09 (median 51 px) | 0.94 | 0.78 | 19.1 GiB |

  - **E2 fails as pre-registered.**
  - The sheep scores are against the tracker's hindsight masks, which are
    themselves about 70% right, so they understate Qwen.
  - **Menus, by eye:** Qwen answers round generic coordinates — (300, 300),
    (500, 450), (309, 300) — not grounded in the slots. In the one case where
    its point lands on the right slot it is within 12 px, so the coordinate
    conversion is right.
  - **Linear attention fell back** to the PyTorch reference path: fla 0.5.2
    fails to import on Python 3.10 (`cannot import name 'Mapping' from
    'collections'`). The latencies above are therefore pessimistic.
- **2026-10-12 (E1 result; app `ap-NYagHeZV…`, stopped at 22:31 UTC over budget):**
  - **Targets (kill events only):**

    | | Base | Kill supplement |
    |---|---|---|
    | Record | `8c620827…` | `8df11dc3…` |
    | Visible | 76% | 81% |
    | Bearing slope (pitch / yaw) | −0.51 / −0.24 | −0.48 / −0.24 |
    | Mean size | 19 patches | 20 patches |

    - Both pass the gates.
    - **The earlier base run with mine clips was blocked by the gate:** yaw
      slope −0.15. Identical blocks attract the tracker. Mine clips now get
      no world targets.
  - **E1:**
    - every arm's per-epoch numbers are in `e1_watch.jsonl` and
      `e1_epochs.jsonl`;
    - one seed;
    - held-out target-task clips.

    | Full data, epoch 4 (final) | Val loss | Sheep err / never-move | Sheep dir cos | Menu click cos |
    |---|---|---|---|---|
    | b0 | 6.246 | 0.967 | 0.311 | 0.171 |
    | feature (ROCKET-style) | 6.273 | 0.969 | 0.302 | 0.086 |
    | graph | 6.221 | 0.963 | 0.357 | 0.222 |
    | graph_full | 6.214 | 0.957 | 0.384 | 0.223 |
    | graph_random (epoch 3) | 6.282 | 0.972 | 0.312 | 0.166 |
    | graph at epoch 3, for comparison | 6.281 | 0.972 | 0.308 | 0.161 |

    - **Quarter data, matched epochs 8–9:** no separation (sheep err
      0.976–0.986).
    - **E1 fails its pre-registered bar.** The best arm cuts sheep aiming
      error by about 1% against B0, against the 25% required.
    - **Structure does not help:**
      - graph_full ≥ graph;
      - graph_random ≈ graph at matched epoch 3.
      - The small gain over B0 (menu click cosine +0.05, sheep direction
        cosine +0.05–0.07) comes from the target information. Every
        non-B0 arm gets it through the node scalars.
    - **Counterfactual** (graph checkpoint after epoch 1): moving the click
      target or the bearing does not change the predicted move's direction.
      Not rerun on the final weights.
  - **Human ceiling:** on 77 sheep clips, a human step move points toward a
    visible target with mean cosine 0.32, and toward an off-screen
    dead-reckoned bearing with −0.03. Per-step direction is mostly jitter,
    so offline aiming metrics cap low.
  - **Cost.** E1 cost about $12.8: 8 × about 21.5 min of A100 + 8 cpu +
    200 GiB, about $4.47/h each.
    - The estimate was $6.5–8. It assumed about 10 min per arm, ignored the
      200 GiB memory price (36% of the rate) and the quarter arms' 20
      validations.
    - Spend since $14.56: first E1 $4.3, calibrations $0.22, targets $0.21,
      E2 $0.26, E1 about $12.8. **About $32.4 in all, over the $30 cap.**
  - E3/E4 not run: over budget, and E2 shows that Qwen cannot point in
    menus.
- **2026-10-12 (scope correction, after the user asked):** E1's "structure
  does not help" covers only the hand-specified grounding graph. That is a
  hindsight target attached to its mask's patches, against fully connected
  or random edges, with no Qwen involved.
  - **The user's original design was not tested.** That design is
    Qwen-authored text nodes, a text memory, Qwen-chosen edges, and graph
    rollout across calls (E4).
  - E2 measured only single-frame pointing.
  - **Quoted to the user,** from measured rates, if the cap is raised:
    - E4 on the target-task clips: annotation about $0.3–0.5, plus about
      $1.5 per training arm;
    - a simulator camera-scale check first, under $0.10.
- **2026-10-12 (correction: the trained policies DO use the targets; free,
  local `scripts/counterfactual_targets.py --visible`):**
  - **Method:** the user questioned the null, given ROCKET-1. Final full-data
    checkpoints, sheep clip 6xx-025017. A visible 2×2 entity target was
    placed left, right, up or down of centre, with the frames held fixed.
  - **Result:** cosine between the change in expected camera move and the
    target's bearing.

    | Arm | Left | Right | Up | Down |
    |---|---|---|---|---|
    | feature | +0.75 | +0.41 | +0.93 | +0.99 |
    | graph | +0.79 | +0.72 | +0.88 | +0.94 |
    | graph_full | +0.92 | +0.95 | +0.94 | +0.96 |
    | b0 | 0 by design | | | |

    - On the crafting clip, the menu-click counterfactual is mixed.
  - **Reading:** the wiring works and the policies learned to turn toward the
    target, as ROCKET-1 predicts.
  - **The offline E1 metric was the wrong instrument.** Human per-step moves
    point toward a visible target with cosine 0.32, so agreement with them
    has a low ceiling. **E1's "fail" says little about online control.**
  - The right test is online: proposed E3 sheep-only, graph_full + Qwen
    pointer against b0. A 3-trial quick check is about $0.5; 30 trials
    each is about $3. Needs the user to raise the cap.
- **2026-10-12 (state before compaction; nothing is running on Modal):**
  - **Spend: about $32.4** (cap $30, already exceeded; the project ceiling
    is $50). The user intends to launch the next steps, but **confirm the
    new cap figure before any paid launch.** The proposal was about $42.
  - **The user's order after compaction:**
    1. **E2b:** Iterative Narrowing pointer (built, not launched). Code:
       `mcgnn/system2.py` (`Pointer.refine`, `Pointer.narrow`,
       `Pointer.point_narrowed`) and probe arms `qwen3.5-4b+in` and
       `qwen3.5-9b+in` in `scripts/modal_qwen_probe.py`; tests in
       `tests/test_system2.py`.
       - **Ground truth to be redone before launch (agreed direction):**
         - crafting: the query "the crafting table in the result slot" on
           menu frames in the 1–2 s before the last click before the craft
           event (that click is the result slot, so its exact position is
           the truth);
         - sheep: frames from the 77 calibration clips, with SAM 2 masks as
           the truth; any part of the mask counts;
           (`/vol/checks/target-check/f59324c35e7ede1b/sam_masks.npz`,
           local copy in `outputs/target_check/`);
         - keep the old next-click score as a separate "planning" number.
       - About $0.5 for both models.
    2. **E3 online, sheep:** the best pointer + tracker + a target-conditioned
       policy, against b0. Entry point `modal_s2.system2_e3(b0_key,
       best_key, …)`.
       - **Metrics: closed loop only** — success, steps to the kill, and the
         share of steps with the sheep near the crosshair. **No
         human-agreement metrics; the user rejected them even as sanity
         checks.**
       - Quick check about $0.5; 30 trials about $3.
       - **Unverified at eval:**
         - the camera-scale mismatch between the simulator and the data;
         - fla is broken on Python 3.10, so Qwen is slow;
         - the sim image may need nothing extra, because Pointer loads
           without `accelerate`.
    3. **ROCKET-1-like baseline:** the user wants it built properly, roughly
       a fully connected graph with a tracked object and no text nodes.
       `graph_full` from E1 is the closest existing arm (key `ccd6…` is
       `graph`; recompute others via `modal_s2.e1_config`).
    4. **E4:** the user's Qwen-written text graph with memory, compared
       against that baseline, online.
  - **The user's open question for after compaction:** if Qwen points well,
    do we still need SAM-2, or a custom-trained tracker? The current tracker
    is DINOv3 patch similarity, tuned (`TrackerConfig` defaults), 69%
    agreement with SAM 2.
  - Rules learned today: see memories `monitor-paid-runs-for-sanity` and
    `estimate-from-measured-rates`; gates in `stages/targets.GATES`.
- **2026-10-12 (E2b built, free; not launched):**
  - **Design.** `scripts/modal_grounding_probe.py`, plus `Pointer.ground` and
    `GROUND_PROMPT` in `mcgnn.system2`. Qwen is told what to point at; there
    is no planning.
    - Each frame gets a first point on the whole frame and 2 narrowing
      rounds. Every round is scored, so round 0 against round 2 is the
      narrowing comparison (same prompt, frames and model).
    - E2's next-click score stays the separate "planning" number; the `+in`
      arms of `modal_qwen_probe.py` are not needed.
  - **Truths:**
    - **Sheep, query "a sheep":** the SAM 2 pixel masks of calibration run
      `f59324c35e7ede1b` (77 clips; steps with ≥ 40 mask pixels). Hit: within
      10 px of the mask. A different sheep counts as a miss.
    - **Result slot, query "the crafting table in the crafting result
      slot":** every `craft_item:crafting_table` clip.
      - The last menu click at or before frame 87 is the result-slot click.
        Checked on 8 public 7xx clips: it was at frame 81–82 every time.
      - Frames: the unbroken run before that click where the slot is not
        empty-slot grey (RGB 139), at most 2 s, with the cursor ≥ 24 px away
        (no tooltip).
      - On the 8 clips, 6 give frames, and all 6 show the table in the slot
        (`result_slot_frames`). The other 2 had the cursor on the slot as
        soon as the item appeared.
      - Hit: within 8 px of the click.
  - **Pass (fixed now, last round):** sheep ≤ 10 px ≥ 0.80; slot ≤ 8 px ≥ 0.60.
  - **Gate:** the GPUs are not launched if either task has < 50 frames.
  - **Expected first output:** `prepare` gives 150 sheep frames from about
    75 clips, and slot frames from about 75% of crafting clips.
  - **Tests:** `tests/test_grounding_probe.py` and a `ground` test in
    `tests/test_system2.py`; 107 tests pass; ruff clean.
  - **Estimate:** prepare (8 CPU) about $0.03, plus 4B and 9B on one L4 each
    for about 6–9 min, about $0.12–0.18 each. **About $0.35 in all.** The
    worst case at the hard stops is $1.15.
- **2026-10-12 (budget):** the user said "you can increase the cap as needed"
  and approved the E2b launch. The working cap is now $42; the project ceiling
  is still $50. Each paid launch still gets its own estimate and go-ahead.
- **2026-10-12 (E3 fixes, free; not launched):**
  - **`modal_s2.system2_e3(trials, narrow_rounds, system2, workers)`:**
    - runs the sheep task only (`E3_TASK`);
    - the evaluation's default temperatures for both arms;
    - b0 against `E3_ARM = "graph_full"`.
    - The two eval configs differ only in `system2` and
      `system2_narrow_rounds` (a test asserts this).
  - **Keys recomputed, never typed.** `modal_app.train_key` was factored out
    of `train`. It reproduces E1's `graph` key `ccd6bc89…`, so the code is
    unchanged since E1.
    - b0 = `b8e6ba29…` (record complete).
    - graph_full = `4c1f097d…`: all 5 epochs and `policy.pt` are there, but
      there is **no `record.json`** (E1 was stopped during the final summary).
    - `system2_e3` reruns `train` for an arm in this state. It resumes after
      the last epoch, so it only writes the summary and record (one A100,
      about 5–8 min). It refuses an arm that was never trained.
  - **Pointer:** `EvalConfig.system2_prompt` ("ground" by default, or "plan")
    and `system2_narrow_rounds`. `system2.GroundedPointer` asks
    `Pointer.ground("a sheep")` on tasks in `GROUND_QUERIES` and `point` on
    the others.
  - **Tests:** the orchestrator (stubbed Modal), the adapter, and an
    agent-level test that the sheep target is seeded at the narrowed point.
    112 pass in a local venv with MineStudio
    (`/private/tmp/claude-501/mcgnn-testvenv`; MineStudio needs
    `--override opencv-python-headless==4.8.0.76`).
  - **Not measured by E3:** time with the sheep near the crosshair. It needs
    the sheep's simulator position; not built.
- **2026-10-12 (E2b results; app `ap-V9OtpoNnCoDfQglAfWkMxD`, about $0.33):**
  - **Frames** `f071e3aba4a3cdfc`: 150 sheep frames (77 clips) and 150
    result-slot frames (150 of the 281 qualifying crafting clips).
  - **Pre-registered metrics, both FAIL.**

    | Model, round | Sheep ≤ 10 px (bar 0.80) | Slot ≤ 8 px (bar 0.60) | Slot ≤ 20 px |
    |---|---|---|---|
    | 4B, round 0 | 0.35 | 0.00 | 0.01 |
    | 4B, round 2 | 0.43 | 0.07 | 0.26 |
    | 9B, round 0 | 0.61 | 0.00 | 0.05 |
    | 9B, round 2 | 0.61 | 0.07 | 0.23 |

  - **Result slot: a real grounding failure.** Predicted against true
    position has slope about 0 on both axes; the 9B answers x ≈ 448 px on
    almost every frame (true about 392). The truth was checked by eye
    before the run.
  - **Sheep: the SAM truth is the main cause of the 9B's misses.**
    - Per-axis fit, predicted against SAM's centroid: slope 0.6 (x) and
      0.4 (y).
    - Visual audit of all 59 round-0 misses
      (`features/system2-graph/e2b_sheep_audit.json`; one labeller, the
      agent, not blind to the point):
      - 24 on the target sheep, where SAM's mask is partial or is on
        grass, water or a pig (SAM drifts away from the hit step);
      - 9 on another sheep;
      - 10 genuine Qwen errors (pig, chicken, hand, heart particle);
      - 16 unclear (night, no sheep visible, a pink animal).
    - **Re-scored "points at a sheep": 9B 124/150 = 0.83** with the unclear
      counted as misses, and 0.93 without them.
    - This metric was chosen after seeing the results, so it is evidence,
      not a pass.
  - **Narrowing:** no gain for the 9B on sheep (0.61 → 0.61). It can move a
    correct point off a close-up sheep (e.g. #11: onto the hand). It helps
    the 4B a little (0.35 → 0.43). The slot gain (0 → 0.07) is too small to
    matter.
  - **Latency** (torch reference path; fla still fails on `collections.Mapping`):
    all 3 rounds, batch 8: 4B 1.66 s/frame, 9B 1.14 s/frame. Peak GPU
    memory: 9B 18.8 GiB, 4B 9.8 GiB.
  - **Decision for E3:** 9B, no narrowing (`narrow_rounds=0`), sheep only.
    The 9B with DINOv3, the policy and up to 6 frames per call should fit
    the L4's 22.5 GiB, but this is unverified; the quick check will show.
  - **Spend: about $32.7** (working cap $42).
- **2026-10-12 (E2b against the Iterative Narrowing paper; checked against
  arXiv 2411.13591 and the authors' code, ant-8/GUI-Grounding-via-Iterative-
  Narrowing `eval-qwen.ipynb`, `region_traverser.py`):**
  - **Paper's setting.** ScreenSpot only, n = 3, one prediction per round.
    - Every image, the full screenshot included, is resized to a 999×999
      square (PIL default resampling) before the model sees it.
    - Each window is half the width and height (1/1.2 width for portrait),
      clamped inside the *previous* window.
    - The prompt asks for (x, y) in [0, 1], with the answer prefilled.
    - Results:
      - Qwen2-VL-7B 42.89 → 69.1;
      - InternVL-2-4B 4.32 → 6.53;
      - ShowUI-2B 75.1 → 79.56;
      - OS-Atlas-7B 82.47 → 83.33. OS-Atlas drops on web (90.87/74.27 →
        86.96/72.33) and ShowUI on mobile.
    - Stated limitation: context is lost as the window shrinks. Gains are
      largest for generalist models.
    - The released `eval_row_baseline` overwrites x with y
      (`x = y * current_region.size[1]`). It is unclear whether the
      reported baselines came from this cell.
  - **Our deviations:**
    1. Frames are 640×360 native, so a crop shows no detail the full frame
       lacks; ScreenSpot screenshots are much larger than 999 px.
    2. Our crops keep the aspect ratio and are upscaled with nearest
       neighbour; theirs are squashed to a 999 px square.
    3. `narrow_window` clamps to the frame, not to the previous window.
    4. Coordinates are Qwen3.5's 0–1000, not floats in [0, 1].
  - **Per-frame effect of narrowing (round 0 → round 2):**
    - 4B sheep: 20 gained, 7 lost;
    - 9B sheep: 8 gained, 8 lost (the point moves a median 20 px);
    - 9B slot ≤ 20 px: 30 gained, 2 lost (0.05 → 0.23). The earlier "too
      small to matter" holds only at 8 px.
  - **Reading:** not a reproduction. The direction matches the paper's own
    pattern: gains for the weaker model, none for the stronger, losses when
    context is cut. Our implementation has not been checked against the
    published number. That needs ScreenSpot with Qwen2-VL-7B through
    `Pointer.refine`.
- **2026-10-12 (E3 quick check launched; the user said "run E3"):**
  - **Command:** `modal_s2.py::system2_e3 --trials 3 --narrow-rounds 0
    --system2 Qwen/Qwen3.5-9B`. Estimate $0.65–0.9.
  - **Expected:**
    - the graph_full record is completed (resume; best val loss about 6.214;
      5–8 min);
    - then two evaluations, 3 sheep trials each, with 0 errors and no OOM;
    - the arm logs Qwen calls (≤ about 45).
  - **Stop if:** the training job runs over 15 min, an evaluation over
    20 min, or there is an OOM or traceback.
- **2026-10-12 (E3 quick check stopped; app `ap-BbfqyEZnwuoInr3LQ8zMmU`):**
  - **What happened.** The `graph_full` record-completion step loaded data
    for about 20 min on the A100 with no output. In the container: RSS 91.5
    → 99.9 GB in about 2 min (about 4 GB/min), 684% CPU, GPU idle.
  - **Why.** The training data are 164 GB (extracts `b9ddf4c6…` 80.6 GB,
    `812311e6…` 83.0 GB), so the step needed about 40 min and about $3.
    That is far over the $0.37–0.60 quoted, which wrongly took load time
    from E1's per-arm wall time.
  - Stopped at 17:42 PDT. No evaluation ran. **Cost about $1.5.**
    **Spend about $34.2.**
  - `results/4c1f097d…/work/attempts.json` now exists, so a rerun of
    `train` for graph_full refuses to start until it is removed on purpose.
  - Options put to the user: a minimal, explicitly flagged record (CPU, about
    $0.01) and then the evaluations (about $0.27); or the full completion
    (about $3).
- **2026-10-12 (graph_full record written by hand; the user chose the fastest
  option):** `results/4c1f097d…/record.json`.
  - It is flagged `summary.summary_incomplete`, with the reason.
  - `encoder`, `ticks_per_step` and `extract_keys` come from b0's record.
  - `best_val_loss` 6.2138 comes from E1's epoch-4 WATCH line.
  - `per_target_event_val` is null.
  - Note: E1 b0's `load_seconds` was 176 s; this time the same load ran 20+
    min, so Volume reads were about 13× slower.
- **2026-10-12 (E3 quick check result; app `ap-oFXvCBI4WqAbiqd96svZ3Q`, about $0.24):**
  - **Results:**
    - `graph_full` with the 9B and no narrowing: **1/3** (the kill took 47
      steps);
    - b0: **0/3**;
    - same worlds; 33 Qwen calls, 49.7 s; no OOM; one SIGBUS launch crash,
      retried.
  - **Videos** (`outputs/e3/quick/`):
    - **World 0:** `graph_full` approaches and kills the sheep. B0 turns
      away into water.
    - **graph_full's two failures:** the sheep is close at step 12, then
      lost; the agent faces a dirt wall, or stays in the inventory screen.
    - The diamond sword is present in every trial. MineStudio's "can't set
      up init inventory" is a false alarm from its own check.
  - **The user's reading:** the agent turns to the sheep too slowly, and
    cannot turn in a principled direction once the sheep leaves the view.
  - **Bug found:** `GROUND_PROMPT` has no "not visible" answer. When the
    sheep is off-screen, Qwen points elsewhere, and `TargetSet.refresh`
    re-seeds there, discarding the bearing. Not fixed yet.
  - **Spend: about $34.5.**
- **2026-10-12 (E4 discussion; nothing built or launched):**
  - **The user decided:**
    - build E4 now (overriding the E3 gate);
    - keep DINOv3's class and register tokens (regenerate if needed);
    - System 2 writes causal graphs, and a Qwen judge confirms them;
    - add a pre-training stage, so System 1 learns how to respond to text
      combined with vision over many behaviours.
  - The full record, the responses and the open questions are in
    [e4-design.md](./e4-design.md).
- **2026-10-12 (E4 scrutiny, free):**
  - **Calibration clips:**
    - 37% of 1 s windows turn ≥ 30° (15% ≥ 60°);
    - only 20 sheep edge-exits in 77 clips; the player turned toward the
      exit 12 times, away 6.
  - **So:** instruction-following ("turn left") is learnable from every
    clip; "sheep went left, so turn left" is not, from the sheep clips alone.
  - **Proposed: E4-min**, gated. Details in
    [e4-design.md](./e4-design.md) ("Scrutiny and the fast, gated plan").
- **2026-10-12 (E4-min built and tested, free; nothing launched):**
  - **Null fix:** `GROUND_PROMPT` may answer `{"point_2d": null}`, which keeps
    the tracker's bearing. A test checks that `refresh(None)` leaves slot 0
    unchanged.
  - **`mcgnn.instructions`:**
    - 7 phrases plus "none";
    - hindsight labels from the next 1 s of camera moves (15° and 60°
      bins), held per tick, dropped 30% of the time with their own
      generator;
    - mapping from a tracker bearing or a Qwen view.
  - **Phrase embeddings:** Qwen3-Embedding-0.6B @97b0c614, last-token pooling,
    L2-normalised, computed locally. Stored as the generated module
    `mcgnn/instruction_embeddings.py`, because Modal's
    `add_local_python_source` ships only `.py` files (checked in Modal's
    source) and cache keys hash only `.py` sources.
  - **Policy and graph:** `PolicyConfig.instructions` adds a text node
    (`instr ─instructs→ action`). The table is a checkpoint buffer.
  - **Training:** `TrainConfig.instructions` / `instruction_drop`.
  - **Agent:** `instruction_source` "tracker" or "qwen", and
    `system2.Watcher`: 3 frames since the last call plus Qwen's own note;
    answers point, exit side and memory. Instruction logs are saved per
    trial (`instructions.jsonl`).
  - **Gates:**
    - **G2** `scripts/steering_check.py`: a known-answer test shows it
      passes a trained follower and fails an untrained policy.
    - **G1** `scripts/modal_watch_probe.py`: 20 SAM exits (10 left, 10
      right) and 40 of 298 controls. It also measures latency and peak GPU
      memory at batch 6.
  - **`modal_s2.system2_e4(stage)`:** `train` → `sanity` (requires
    `results/<T>/g2.json` to pass) → `full` (requires a clean sanity run).
    - All arms use the same Watcher for targets; they differ only in the
      policy (R/T) and the instruction source.
    - R is found by its record (`find_trained`), because E4-min's edits
      changed the train code hash.
    - The data keys are unchanged: `b9ddf4c6`, `812311e6`, `8c620827`,
      `8df11dc3`.
  - **Checked locally:**
    - the real Qwen3.5-9B processor batches 3-image Watcher prompts (660
      image tokens, about 950 tokens per prompt);
    - a small policy learns to reverse its turn when only the instruction
      flips.
  - **Tests:** 140 pass (`/private/tmp/claude-501/mcgnn-testvenv`); ruff clean.
- **2026-10-12 (E4-min launched, user go-ahead: G1 + training, about $1.7–4.4):**
  - **Expected:**
    - **training:** epoch-0 val loss about 6.7–6.9, final about 6.2 (as E1's
      graph_full);
    - **G1:** 20 exits, 40 controls, no OOM.
  - **Stop:** if the data load passes 45 min, or on any OOM or traceback.
- **2026-10-12 (G1 result; app `ap-69Nuw5E6Kbvxi3q2ncCEsT`, about $0.05):**
  - **Pre-registered metric: FAIL.** Exit side right on 3/20.
  - **But the truth is mostly invalid.** Rendered cases
    (`outputs/watch_probe/g1_exits_*.png`):
    - SAM's mask was on a pig in several cases;
    - in others the sheep is still in view in the last frame (Qwen said
      "visible", correctly);
    - one is a hit (red tint), not an exit;
    - only about 4–5 are genuine exits.
    - SAM losing its mask is not the sheep leaving the view.
  - **Valid findings:**
    - **JSON invalid 8/60:** my format line (`"left", "right", "up",
      "down" or null`) was copied into the answer. **Fixed:** a one-line
      JSON example, plus a test that the example parses.
    - **Peak GPU memory 19.55 GiB** at 6 calls × 3 images, about 8.8 s per
      batch. **Fixed:** `WATCH_BATCH = 3` per forward pass.
    - **Controls:** visible 0.80; point ≤ 10 px 0.60; false exit side 0.125.
  - **Decision:** do not re-run G1 on this truth. The 3-trial sanity run
    shows the Qwen arm's instructions per tick against its videos. The
    tracker arm does not depend on Qwen's exit judgement.
  - **Lesson saved to memory:** inspect reference truth before scoring.
- **2026-10-12 (E4 training, app `ap-Ba8T1HgnfJ7tDl2604jeE8`):** epoch 0 val
  loss 6.647, at the low end of the expected 6.7–6.9 (the instruction
  carries next-move information). Data loading was fast this time.
- **2026-10-12 (warning: E4 T's epoch metrics are not evidence):**
  - Validation windows carry the hindsight instruction with no dropout, and
    it is computed from the next 1 s of the player's camera moves. The model
    is told the answer it is scored on.
  - So T's val loss (6.65 → 6.32 → 6.11 → 6.02) and direction cosines
    (0.13 → 0.57) are inflated by leakage. They are not comparable with R
    (E1's graph_full, final 6.21 / 0.38), and are human-agreement metrics
    anyway (rejected by the user).
  - Use: only that training is healthy (loss falls, no NaNs).
  - **Evidence comes from:** G2 steering (frames fixed, only the
    instruction changes), then online closed-loop runs with tracker or Qwen
    instructions (never hindsight).
- **2026-10-12 (G2 result; GPU run 67 s, about $0.02, after one aborted run):**
  - **Aborted run:** about 15 min of L4, about $0.4. It was my bug:
    indexing an `.npz` re-reads the whole array, so each window read about
    0.5 GB. The same bug made the local CPU run slow. Fixed in
    `mcgnn.evaluation.steering` (arrays read once).
  - **FAIL on the pre-set thresholds, but direction is steered on average.**
    - Mean (pitch, yaw) per step: ahead (0.3, −1.0); left (0.3, −6.7);
      left a lot (0.0, −7.8); right (0.2, +4.6); right a lot (−0.0, +4.7);
      up (−2.8, −0.6); down (4.4, −1.7).
    - lot_sign 0.66 (bar 0.90); lot_further 0.37 (bar 0.80); up_above_down
      1.00 (bar 0.80).
  - **Reading:**
    - left against right differs by about 12°/step (about 60°/s);
    - it is not reliable per window;
    - the "a lot" magnitude is not learned.
  - **Per the gate, nothing goes online without the user's decision.**
  - **Spend: about $36.5.**
- **2026-10-12 (E4 sanity run launched; the user agreed to go online despite
  G2):**
  - `system2_e4 --stage sanity --trials 3 --g2-override "<reason>"`; the
    override is recorded in the summary.
  - About $0.45.
  - **Expected:** no OOM; about 45 Qwen calls per arm; T arms give a mix of
    instructions.
  - **Then:** review videos and instruction logs with the user before the
    30-trial run.
- **2026-10-12 (E4-min sanity result; app `ap-FKssor9lnS9rqLyP3n9Poz`, about $0.50):**
  - **Results:** R 1/3; T+tracker 0/3; T+qwen 0/3. 0 errors, no OOM (2
    SIGBUS launches retried). Qwen calls: 33 / 45 / 45.
  - The SANITY lines showed `instructions: {}`: the coordinator read the
    logs before reloading its Volume view. Fixed (`_vol().reload()`).
  - **Measured turning** (frame-to-frame image shift over the second after
    each tick; `/private/tmp/claude-501/e4_turns.py`):
    - **T+tracker:** "left" −47°, "right" +46° (n = 6, 7); left and right
      are symmetric.
    - **T+qwen:** "turn left a lot" −29° (n = 25); "turn right a lot" +18°
      (n = 6).
    - About half of a player's "a lot" (≥ 60°/s).
  - **What failed:**
    1. **T+tracker:** the tracker had no target on 12/15 ticks in trial 2,
       and its bearing went stale ("ahead" after the sheep left on the
       right), while Qwen's notes were right.
    2. **T+qwen:** Qwen's note locks in. "The sheep went out of view on the
       left" was repeated for 10–12 ticks, so "turn left a lot" never ended.
    3. **The policy obeys weakly:** e.g. trial 1, steps 15–45, the view
       barely changes while it is told "turn left a lot". It also misses a
       close sheep on the left at step 5.
    4. **The BC habit:** it opens the inventory late in an episode.
  - **The user's observation:** the agent does not turn to face the sheep.
  - **Proposed (awaiting the user):**
    - stronger instruction conditioning (add the instruction vector to each
      step vector after the graph; merge "a lot" into the plain phrases);
      retrain about $1.6, then G2 must pass;
    - a memory that cannot lock in (keep the last sighting and its age;
      after about 2 s without seeing the sheep, no instruction);
    - then a sanity rerun, about $0.5.
  - **Spend: about $37.0.**
- **2026-10-12 (E4-min fixes; T2 training launched, user go-ahead):**
  - **Vocabulary:** 6 phrases (none, ahead, left, right, up, down). "A lot"
    was dropped (not learned), and the embeddings were regenerated.
  - **Policy:** `PolicyConfig.instruction_skip`. The instruction vector is
    also added to each step's vector after the temporal stack, straight to
    the action heads. `e4_config()` sets it, giving T2 = `b38e3df7…`.
  - **G2 criteria, revised with the vocabulary** (set before the run):
    - "left"/"right" turn the right way on ≥ 90% of windows;
    - both turn ≥ 5°/step (25°/s) on ≥ 80%;
    - up above down on ≥ 80%.
  - **Agent:** the Qwen arm turns toward an exit side for at most
    `EXIT_TICKS = 2` ticks without a sighting. Then it stops and clears
    Qwen's note; only a newly seen exit starts another turn. A test covers
    it.
  - **Tests:** 142 pass; data keys unchanged.
  - **Plan:** train (about $1.6), then G2 on GPU (must pass), then the
    3-trial sanity run (about $0.5) with videos.
- **2026-10-12 (simulator camera scale, resolved; 3 runs about $0.02):**
  - `modal_s2.camera_scale` / `mcgnn.evaluation.camera_scale` sends known
    camera actions in the sheep world.
  - **Simulator:** yaw 4.6 px/deg (4.5–5.0 for 1–10°/tick; bursts of 4–20°
    give 4.5, symmetric); pitch 4.55. The field of view predicts 4.49, so
    the simulator turns by exactly the degrees sent.
  - **The first two runs read 0** because the static HUD dominated the
    phase correlation. Fixed: a world-area crop and a Hann window, checked
    on a synthetic shift.
  - **Recorded data, re-measured with the same method** (calibration val
    frames): bimodal, with modes near 0 and around 4.6 px/deg.
    - The best frame alignment (label of step s against frames s → s+1)
      puts 33% at the 4.5 mode; no menu was open.
    - The earlier "2.65" was an average of real 4.5s and failed 0s,
      the same artifact.
  - **Conclusion:** data degrees equal simulator degrees. Camera scale does
    not explain weak turning. The 0-shift data steps are unexplained, but
    they are not a scale factor.
- **2026-10-12 (T2 trained, `b38e3df7…`, about $1.53; G2 on GPU, about $0.02):**
  - **turn_sign 0.97** (pass; T was 0.66 under the old criterion).
  - **turn_strength 0.43** (fail; bar 0.80 at ≥ 5°/step each side).
  - **up_above_down 1.00** (pass).
  - Mean move per step: left −8.5°, right +5.9°, ahead −1.2°.
  - The direct path fixed direction. Turns are often too gentle, and
    right turns weaker than left.
  - **Per the gate, the sanity run waits for the user's decision.**
  - **Spend: about $38.7.**
- **2026-10-12 (T2 sanity run; app `ap-XHZeXdDMiB2EQzC4CVewR9`, about $0.47):**
  - **Results:**
    - T+qwen **1/3** (kill in 51 steps);
    - R 0/3;
    - T+tracker 0/3.
    - 0 errors.
  - **Instructions:**
    - T+tracker: none on 38/45 ticks (the tracker rarely held the sheep;
      to investigate);
    - T+qwen: left 9, right 4, ahead 5, down 2, none 13.
  - n = 3: noise. **Spend: about $39.2.**
  - **T3 built** (147 tests pass):
    - a second instruction slot, "Attack." / "Walk forward.", labelled from
      attack (≥ 25% of the next 1 s) and forward (≥ 50%) via VPT's button
      combinations (4,320 / 2,880 of 8,641 classes);
    - at evaluation, "Attack." when the target is within 80 px of the
      crosshair and covers ≥ 6 patches, else "Walk forward." when seen;
    - 12 epochs; trained on an H100 (`train.with_options`);
    - G2 adds attack and forward lift checks (≥ 0.10 on ≥ 80% of windows);
    - T2 still loads (its vocabulary is 6).
  - **Quote corrected:** 12 epochs on the H100 is about 26–33 min, $2.6–3.3
    (not 15 min / $1.5). Launched; the user said "do what works" and that
    the cap can rise as needed.
- **2026-10-12 (bug found in the T2 sanity logs, fixed; affects every arm):**
  - **The bug.** Qwen's note locked in for R and T+tracker too. The
    give-up rule ran only in the Qwen-instruction branch, but every arm
    gets its targets from the same watch call.
    - T+tracker's notes said "went out of view on the left/right" for up to
      14 ticks.
    - Believing its note, Qwen never pointed again, so the tracker never
      re-seeded. That is the 38/45 "none" ticks.
  - **Fix:** the rule is in `Agent._watch`. After `EXIT_TICKS` exit reports
    without a sighting, the note and exit are cleared for every arm. A test
    covers it (R-style policy, no instructions).
  - **Consequence:** all earlier E4 sanity runs (both rounds) ran every arm
    with this handicap. Comparisons between arms are still like for like,
    but absolute rates are depressed.
- **2026-10-12 (T3 on the H100, app `ap-nNDVTqWaCW5Da6CVsRi6xt`):**
  - **At 3:42:** loading data, 83 GB of 164 GB, about 22 GB/min, GPU 0%.
  - **Break-even:** the H100 container costs about $0.00165/s against the
    A100's $0.00124/s (1.33×), so it pays only if an epoch takes < 133 s
    (A100: 177 s of training).
  - **Rule for the user's "not wasting" instruction:** stop and rerun on the
    A100 if epoch 0 takes ≥ 160 s; keep it otherwise.
  - **Epoch 0 on the H100:** 93.8 s training + 16.8 s validation, against
    the A100's 177 + 31 s. That is 1.9× faster, about $0.18/epoch against
    $0.26: below break-even, so kept.
  - Whole run about 31 min (about 7.5 min of it the data load), about $3.0.
- **2026-10-12 (T3 trained on the H100, `def04edd…`, about $2.86; G2 about $0.02):**
  - **Action slot works:**
    - attack_lift 0.96 (mean +0.31 probability);
    - forward_lift 0.86 (mean +0.28).
  - **Camera regressed against T2:**
    - turn_sign 0.83 (T2 0.97);
    - turn_strength 0.19 (T2 0.43);
    - mean left −6.5°/step, right +5.2°/step;
    - up/down 1.00.
  - T3 changed two things (the action slot and 12 epochs), so the cause is
    not identified.
  - **Next:** sanity run on T3 with the note fix for every arm. G2 is
    overridden under the user's "do what works".
  - **Spend: about $42.1.**
- **2026-10-12 (T3 sanity run; app `ap-L5XcfBXrYMFTX7mIyhpJNf`, about $0.51):**
  - **Results:**
    - R 0/3;
    - **T3+tracker 1/3** (68 steps);
    - **T3+qwen 1/3** (49 steps).
    - Both T3 wins are in world 1, which no arm had won before. 0 errors.
  - **Instructions:**
    - T3+tracker: attack 22, ahead 21, forward 8, up 8, right 1, none 8
      (the note fix works; was none 38/45);
    - T3+qwen: attack 14, ahead 14, left 6, right 5, forward 3, down 1,
      none 23.
  - **Videos** (`outputs/e4/sanity3/`):
    - **Qwen trial 1 (kill):** "ahead + Attack." on a close, centred sheep;
      the hit lands within 2.5 steps; "right + Walk forward" chases; killed
      by about step 12.
    - **Qwen trial 0 (fail):** approaches and hits the sheep (red tint at
      step 15+2.5). The hit sheep flees out of view on the left; the agent
      turns left, then sticks on dirt walls (BC habit).
  - **Rule flaw:** "Attack." was also given for a far, small sheep. The size
      check counts the tracker region, which can include background. Left
      unchanged for the 30-trial run (same code as sanity).
  - **Launched the 30-trial run** for all 3 arms under "do what works":
    about $1.7; spend about $42.6 → about $44.3.
- **2026-10-12 (E4-min 30-trial result; app `ap-ZsT19LvM6hmSaJBq8yksfs`, about $2.6):**

  | Arm | Kills | Rate (Wilson 95%) | Median steps to kill |
  |---|---|---|---|
  | R (graph_full, E1, 5 epochs) | 5/30 | 0.17 (0.07–0.34) | 44 |
  | T3 + tracker instructions | 12/30 | 0.40 (0.25–0.58) | 76 |
  | **T3 + Qwen instructions** | **16/30** | **0.53 (0.36–0.70)** | 132 |

  - Same 30 worlds per arm, 0 errors. Paired tests (exact McNemar) and
    Fisher:
    - **T3+qwen vs R: 13 worlds won only by T3+qwen, 2 only by R, p = 0.007**
      (Fisher 0.006);
    - T3+tracker vs R: 10 vs 3, p = 0.09;
    - T3+qwen vs T3+tracker: 8 vs 4, p = 0.39 (not separable).
  - R's few kills are fast (median 44 steps): easy worlds. The T3 arms also
    win longer episodes (Qwen median 132), consistent with re-finding and
    chasing.
  - **Attribution caveat.** T3 differs from R in four ways at once:
    - the instruction node;
    - the direct path;
    - the action slot;
    - 12 against 5 epochs.
    - The gain cannot yet be credited to the instructions alone.
    - Cheapest isolating control: the same T3 checkpoint with every
      instruction blank at evaluation (about $0.9).
  - **Spend: about $45.2** (the 30-trial run cost about $2.6, against the
    $1.7 quoted; per-arm evaluation was about $0.86, not $0.55).
- **2026-10-12 (state before compaction; nothing is running on Modal):**
  - **Headline:** E4-min, T3 + Qwen instructions, kills the sheep 16/30
    (0.53) against R 5/30 (0.17). Paired McNemar p = 0.007; T3+tracker
    12/30. Details in the 30-trial entry above. Not yet attributed (four
    differences against R).
  - **Checkpoints:**
    - R = `4c1f097d…` (E1 graph_full, hand-written record);
    - T3 = `def04edd…` (2 instruction slots, skip path, 12 epochs, H100);
    - T2 = `b38e3df7…`; T1 = `b07e0cd0…` (old vocabulary, does not load
      with the current code).
  - **Videos:** `outputs/e4/full/{qwen,tracker,R}/` (results.json,
    instructions.jsonl; qwen videos downloaded). T3+qwen eval =
    `2bf2f9dd…`, tracker = `c0ba3985…`, R = `a9224f56…`.
  - **Architecture:** described to the user (System 2 = Qwen3.5-9B Watcher
    every 5 steps plus the DINOv3 `TargetSet` tracker every step; System 1 =
    DINOv3 tokens → router → PyG graph with instr nodes → temporal → instr
    skip → heads).
  - **Open items, proposed:**
    1. **Blank-instruction control** (same T3, every instruction none at
       evaluation, 30 trials, about $0.9). It isolates the instructions
       from the longer training and the architecture. Needs an
       `instruction_source` "none" option, not built yet.
    2. **The "Attack." rule:** the close check uses the tracker region size,
       which bleeds into background, so far sheep get "Attack.". Could use
       Qwen's view or the SAM size.
    3. **Generality:**
       - `GROUND_QUERIES` covers sheep only; the Watcher refuses other
         tasks; derive queries from the event key;
       - `TrackerConfig` is tuned on sheep only;
       - mining fails on identical textures (more frequent Qwen
         re-seeding, or SAM 2);
       - check other mobs with SAM, reviewing the truth first.
    4. **Unbuilt parts of the full E4:** free-text nodes, Qwen-chosen edges,
       graph memory, the class token.
  - **The user will comment after compacting.**
  - **Spend: about $45.2** of the $50 ceiling (the user allowed raising the
    working cap as needed).
  - **Local test venv:** `/private/tmp/claude-501/mcgnn-testvenv` (MineStudio
    with `--override opencv-python-headless==4.8.0.76`). 148 tests;
    `uv run ruff` clean.
  - **Analysis scripts** (scratch):
    - `/private/tmp/claude-501/e4_turns.py` (measured yaw per instruction
      from video);
    - `e4_instr_sheet.py` (frame sheets labelled with instructions);
    - `e4_checks.py`, `g1_sheet.py`.
- **2026-10-13 (E4.1: System 2 fixes after the 30-trial videos; built and tested, free;
  nothing launched):**
  - **The user's observations:**
    1. the agent follows and hits the sheep unless it leaves the view
       quickly; Qwen must make the agent look where it went, and the tracker
       must not lock onto something else against Qwen's instructions;
    2. the time limit (300 ticks, 15 s) looks too short; the agent walks slowly.
  - **Free analysis of the T3+qwen run** (`outputs/e4/full/qwen/`; frame
    sheets of trials 0 and 2, made with `/private/tmp/claude-501/e4_instr_sheet.py`):
    - **Kill times:** 8 of the 16 kills came after 180 ticks; two at 286 and
      296. A longer budget would very likely add kills.
    - **"Slow to walk" is largely our "Attack." rule.** 7 of 14 failures hold
      "ahead + Attack." for most ticks. Trial 2's video: after the first hit,
      the sheep is far but centred, the agent is told "Attack." for about 10 s
      and swings in place instead of walking.
      - The rule's size check (≥ 6 tracker patches) was never calibrated.
      - SAM 2 masks of the 77 calibration clips: at the hit step the sheep
        is 152 px tall (25th percentile 117) and covers 32 patches (25th
        percentile 20); 2 s before the hit, 74 px and 16 patches.
    - **Lost sheep:** trial 0's video: after the hit, Qwen's note "went out of
      view on the left" repeats with no sheep in any frame; the two-tick
      limit (`EXIT_TICKS`) cuts each turn short; the agent faces a dirt wall,
      turning left, stopping, turning left again.
    - The tracker's own behaviour was not logged, so interference could not
      be measured from this run. That is now logged.
  - **Built (each default-off option is noted):**
    - **System 2 authoritative over the tracker** (every arm with a
      `Watcher`): `TargetSet(reacquire=False)` never re-acquires by
      appearance anywhere in the view; `TargetSet.lose()` applies Qwen's "not
      in view"; only Qwen's next sighting re-seeds it.
    - **Search memory in code** (`mcgnn/evaluation/search.py`, replaces
      `EXIT_TICKS`). Qwen decides whether the target is seen and which edge it
      left by; code keeps where:
      1. a fresh exit (seen within the last tick) starts a sweep that way;
      2. otherwise, with no sweep under way, turn toward the last confirmed
         bearing;
      3. a sweep continues until 360° turned;
      4. never seen: sweep right once.
      - An exit claimed with no recent sighting is a stale note: dropped,
        and the note cleared (every arm).
      - Found by a test: an older bearing must not turn a sweep back against
        a newer exit.
    - **"Attack." rule recalibrated:** the `Watcher` asks for `bbox_2d` (the
      Qwen-VL grounding format; Qwen3.5 support unverified, so the sanity run
      reports the parse rate); "Attack." when the box is ≥ 100 px tall and
      its centre within 80 px of the crosshair. The tracker arm uses ≥ 20
      patches.
    - **Step budget:** `EvalConfig.max_steps_override` may be used in real
      runs. Results also report `successes_within_published` (kills by tick
      300, from the same trials), so the published protocol's number is kept
      (`research/benchmarks/task-suite.md`).
    - **Instrumentation:**
      - `steps.jsonl` per evaluation holds one row per step: the tracked
        target, Qwen's answer, the instruction, and the action (camera,
        attack, forward, inventory);
      - `scripts/overlay_video.py` draws it on the rollout videos, checked on
        a synthetic log;
      - SANITY/RESULT lines include a `watch` summary: parse rate, share
        seen, median box height, share searching.
    - **Blank-instruction control:** `instruction_source="none"`, arm `T+none`.
    - **Classifier-free guidance** on the instruction (`mcgnn/guidance.py`,
      `EvalConfig.instruction_guidance`, default 1 = off), as STEVE-1 uses for
      its goal (arXiv 2306.00937, App. C.1). It targets T3's weak turning
      (G2 turn_strength 0.19). G2 can be run at several scales
      (`system2_e4_g2 --guidances 1,2,3`, files `g2-w<w>.json`).
    - **`system2_e4`** gains `--arms` (adds `T+none`), `--max-steps` and
      `--guidance`. The full stage needs a clean sanity run with the same
      arms and settings.
  - **Tests:** 161 pass (new: `test_search.py`, `test_guidance.py`, the gated
    tracker, box parsing, the calibrated rule, blank and guided agents, and
    orchestrator arms/settings). `ruff` is clean on the changed files.
  - **Not attributable separately:** gating, search, the attack rule and the
    longer budget change together. Against the old T3+qwen (16/30 by tick
    300), the comparison is "System 2 v1 against v2" at the published cap.
- **2026-10-13 (E5 design discussion; nothing built or launched):** the user
  proposed Qwen-written task graphs in place of the task token, with
  fully connected, graph transformer and GCN arms. Decisions so far and the
  proposals are in [e5-design.md](./e5-design.md):
  - Qwen writes the training graphs;
  - belief nodes are causal;
  - command nodes come from the next second's actions;
  - long-horizon memory stays in Qwen's buffer;
  - the budget may rise, with staged generation.
  - **Research:** vLLM ≥ 0.17.0 supports Qwen3.5 but needs torch 2.10
    (our image is on 2.8), hence a proposed separate System 2 service.
- **2026-10-13 (E5 stage 0 built, free; nothing launched):** decisions in
  [e5-design.md](./e5-design.md).
  - **`mcgnn/graphs/`:**
    - `schema.py`: node and edge types; `Graph`; strict parsing that keeps
      the valid parts and lists every problem;
    - `commands.py`: the command vocabulary as word-level subgraphs (head ←
      direction/manner); hindsight commands from the next second's labels;
      `key_masks` (now also behind `instructions.button_masks`);
    - `prompts.py`: the belief call (images, task, memory up to 350 words)
      and the command call (choose / link, one template);
    - `annotate.py`: causal, lockstep annotation (frames requested per step,
      never after the tick; memory chained per clip), and task sentences
      ("Make …" for `craft_item`, which includes smelting);
    - `slots.py`: menu slots found by their bevelled border and numbered
      (Set-of-Mark), only when a menu is open.
  - **Slot detection, checked on E2b's 150 crafting frames** (true
    result-slot click known):
    - the click is inside a detected slot in 123/150;
    - of the 27 misses, 15 are tooltips covering the slot, 11 are
      recipe-book clicks (not slots), and 1 is unexplained;
    - most frames show 43–48 slots (46 expected).
    - On world frames, edges of wool and birch gave false slots in 3/150, so
      numbering runs only when the game reports a menu open.
    - One dim inventory frame gave only 4 slots (not chased).
  - **`scripts/review_graphs.py`:** a review sheet per clip (the older frames
    small, the newest at full size with Qwen's slot numbers and boxes, the
    graph, the memory, Qwen's commands against the player's). Checked on a
    fake annotation of real frames.
  - **Tests:** `tests/test_graphs.py` (18): causality, lockstep and memory
    chain, hindsight commands on known actions, parsing, every prompt
    example parsing cleanly, slots. Full suite 179 pass; `ruff` clean on the
    changed files.
  - **For stage 1 to check:**
    - whether Qwen reads the small slot numbers at 640×360;
    - whether the menu cursor's thresholds (camera degrees) suit it;
    - the share of answers that parse;
    - output length (cost).
- **2026-10-13 (E5 stage-1 runner built and shaken out, free; not launched):**
  details and estimate in [e5-design.md](./e5-design.md), "Stage 1".
  - 181 tests pass; ruff clean.
  - **Side effect:** the tracker edits (E4.1) changed the targets stage's
    code hash, so `data_keys()` now gives new targets keys (`ed80903f…`,
    `266b0e46…`) and `system2_e4` would refuse to run. The cached targets
    `8c620827…`/`8df11dc3…` are untouched. E4 runs are dropped (user,
    2026-10-13), so this is left as is.
- **2026-10-13 (resumed in a cloud session; free, nothing launched):**
  - **Missing module:** `src/mcgnn/data/` (`gamewam.py`) is not in the
    repository. The unanchored `data/` rule in `.gitignore` matched it. The
    rule is now anchored (`/data/`, `/outputs/`); the module itself must be
    committed from the machine that has it.
  - **Affected:** `stages/prepare.py`, `stages/supplement.py`,
    `stages/train.py`, the probe scripts, and tests `test_evaluation.py`,
    `test_supplement.py`, `test_runs.py::test_split_is_by_player` and
    `test_train.py::test_load_and_gather_windows_from_shards`. The E5
    stage-1 path (`graph_sample`, `graph_annotate`, `modal_e5`) does not
    import it.
  - **Tests here** (`uv sync --extra train`, then MineStudio 1.1.6 with the
    opencv override and `--prerelease=allow`): 145 pass; only the four
    above fail. `ruff check src tests` is clean apart from two import-order
    findings caused by the missing module.
  - Modal credentials are set in this environment, so stage 1 can be
    launched from here once approved.
- **2026-10-13 (E5 stage 1 launched from the cloud session, user go-ahead;
  failed in the CPU sample step, app `ap-QtMQTuq5cfUjv8wDzcxylE`):**
  - **Launching Modal from a cloud session:** its credentials are
    `MODAL_API_TOKEN_ID`/`MODAL_API_TOKEN_SECRET`, which Modal does not read;
    pass them as `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`. The session's HTTPS
    proxy also needs `modal[api-proxy-support]` (`python-socks`) in the venv.
    The first attempt failed on the token before reaching Modal (no cost).
  - **Failure:** `e5_sample` found no clips (`np.concatenate` of an empty
    list). Without `src/mcgnn/data/`, `runs.stage_sources` silently skipped
    the missing module, so `data_keys()` gave extract keys `1e331a1f…` and
    `21a482ee…` instead of `b9ddf4c6…` and `812311e6…`; neither exists on the
    Volume. The GPU never started.
  - **Cost:** at most about $0.02 (4 CPU, 16 GB, under 4 min of app life).
    **Spend: about $45.2.**
  - **Fixed (free):**
    - `runs.stage_sources` raises `ModuleNotFoundError` when an imported
      package module has no source file. Every stage hash that resolves is
      unchanged (checked for every stage before and after). Tests:
      `test_stage_sources_refuse_a_missing_module`,
      `test_stage_sources_allow_names_defined_in_a_module`.
    - `graph_sample.run` raises `FileNotFoundError` naming the directories
      when they hold no training clips (test in `test_graph_stages.py`).
  - **Tests here:** 143 pass. Every failure needs `mcgnn/data/gamewam.py`:
    the two unimportable files, `test_runs.py` (2), `test_train.py` (1),
    and 4 in `test_modal_app.py` that now refuse to compute keys without it
    instead of computing wrong ones.
  - **Blocked until `src/mcgnn/data/` is committed** from the machine that
    has it. Then relaunch stage 1 (same estimate, about $0.5–0.7).
- **2026-10-13 (`src/mcgnn/data/` committed by the user on `main`; merged; free):**
  - `data_keys()` gives extracts `b9ddf4c6…`/`812311e6…` and packs
    `ec62f86f…`/`3cc29781…` again; these and both labels results are on
    the Volume. Targets keys are `ed80903f…`/`266b0e46…`, as noted above;
    stage 1 does not read them.
  - 158 tests pass; ruff clean except `data/gamewam.py` (TC003, E501, one
    format). **Do not reformat it:** it is in the prepare, supplement and
    train code hashes, so any edit re-keys every cached extraction.
  - Stage 1 can be relaunched (awaiting go-ahead).
- **2026-10-13 (E5 stage 1 relaunched, user go-ahead; app
  `ap-AP6MaGIuVpyfwZXUCRGvpY`; failed in vLLM warmup, stopped itself):**
  - **SAMPLE as expected:** key `544d1b94…`, 20 clips, 480 frames, 153 menu
    frames, groups as planned, `full_ticks` 50,815; 24 s, about $0.002.
  - **Annotate:** the model loaded, `torch.compile`, the profiling pass
    (a full prefill through the model, FlashInfer GDN prefill included) and
    CUDA-graph capture all completed. vLLM's sampler warmup then called
    FlashInfer's top-k/top-p sampler, which FlashInfer compiles on first use:
    `Could not find nvcc` (the image is `debian_slim`, no CUDA toolkit). The
    app stopped at 15:40:37, 3 min after creation.
  - **Cost:** at most about $0.20 (3 min H100 upper bound). **Spend: about
    $45.4.**
  - **Fix (free):** `VllmEngine` sets `VLLM_USE_FLASHINFER_SAMPLER=0`
    (vLLM 0.30.0 `vllm/envs.py`; the sampler checks it in
    `topk_topp_sampler.flashinfer_sampler_supported`) before starting the
    engine. Decoding is greedy, so the PyTorch sampler gives the same
    tokens. The GDN prefill backend is left as chosen: it ran without
    compiling. Not chosen: a CUDA-devel image, which would compile on every
    cold start.
  - **Relaunch** reuses the cached sample; awaiting go-ahead.
- **2026-10-13 (E5 stage 1 ran, user go-ahead; app `ap-f7JIFak72YeXyVQj4IlLdV`;
  sample `544d1b94…` (cached), annotations `e985e2ed…`):**
  - **Against the expected outputs:**
    - LOADED 184.5 s (expected within about 5 min): met;
    - belief output mean 567 tokens per call (expected 300–900): met;
    - "few truncated": **not met**, 20/100 belief and 21/100 choose answers
      hit the token limit; 70/192 in the bulk check;
    - `belief_valid` ≥ 0.9: **not met, 0.80** (`chosen_valid` 0.79,
      `linked_valid` 1.0).
  - **Cause, from the raw answers** (`records.jsonl`): every invalid belief
    and choose answer is one that hit the token limit (20/20, 21/21), and
    every truncated belief answer is a repetition loop under greedy
    decoding: the same node repeated until the limit (e.g. `"iron ore"`
    with the same box as `n3` … `n27`). No valid answer failed the schema;
    a few have single edges or nodes dropped.
  - **Other numbers:** belief nodes median 6 (max 18); 2.3 links per tick;
    commands linked on 76/95 ticks; 27 menu ticks with numbered slots;
    Qwen's chosen command equals the player's hindsight command on 1/100
    ticks.
  - **Throughput (H100, bulk of 192):** belief 0.099 s/call, link 0.021
    s/call. **Projection for all 50,815 training ticks:** 1.68 H100-hours,
    about $7.27 ($8.53 with Qwen's own choice). The looping answers inflate
    this (bulk output mean 685 tokens).
  - **Cost:** about $0.36 (annotate estimate) + $0.002 (sample, earlier).
    **Spend: about $45.8.**
  - **Qwen3.5-9B model card** (huggingface.co/Qwen/Qwen3.5-9B): for
    non-thinking mode it recommends temperature 0.7, top_p 0.8, top_k 20,
    presence_penalty 1.5, and names `presence_penalty` (0–2) as the
    setting against endless repetitions (it warns that higher values can
    cause language mixing). It does not discuss greedy decoding.
  - Fixed (free): the projection's `l4_hours` field is `gpu_hours` (it was
    already priced at the H100 rate); `modal_e5` docstring says H100.
  - **Next: the user decides how to stop the loops** before any full run.
- **2026-10-13 (decodings to stop the loops, user decision; built, free; not launched):**
  - The user asked to try two set-ups against greedy: the model card's
    recommended non-thinking settings, and thinking mode.
  - **Built:** `mcgnn.graphs.vllm_engine.DECODINGS`:
    - `greedy` (the run above);
    - `instruct`: thinking off, temperature 0.7, top_p 0.8, top_k 20,
      presence_penalty 1.5;
    - `thinking`: thinking on, temperature 1.0, top_p 0.95, top_k 20,
      presence_penalty 1.5, with 3000 extra tokens per call for the
      reasoning.
    - Both sampled set-ups use seed 0 per request. Thinking answers are
      parsed from after `</think>` (the chat template opens `<think>`;
      checked on Qwen3.5-9B's own template), and an unclosed reasoning is
      an invalid answer (`think_cut`). The reasoning stays in `raw`.
  - `e5_annotate` takes `decoding` (in its key); `e5_stage1 --decodings
    instruct,thinking` annotates the cached sample with each on its own
    H100 in parallel. A failing decoding prints `FAILED` without losing the
    others. GPU hard stop raised to 30 min (thinking runs longer).
  - **Tests:** `tests/test_vllm_engine.py` (6, fake vLLM): the settings
    that reach vLLM, a JSON object inside the reasoning is not taken as the
    answer, an unclosed reasoning is invalid, the reasoning is kept.
  - **Command match explained** (from `records.jsonl` of the greedy run):
    training commands are hindsight (the link call); the 1/100 is Qwen's
    own choice against them (exact set of phrases per tick). On the 79
    valid choose answers: 1 shares an exact phrase, 13 share a command
    head. Qwen's choose call sees no frames, attaches directions and
    manners to buttons ("attack forward fast", which hindsight never
    produces), and gives the same first-tick answer for different clips.
- **2026-10-13 (commands from footage, per-action measure, audit fixes; built,
  free; not launched):**
  - **Design correction (user):** Qwen writes the training commands from the
    next second's footage, not code from the labels; exact matching of
    Qwen's commands against the labels' combinations is the wrong measure,
    what matters is that they track. `e5-design.md` corrected ("Commands",
    and the lines that said otherwise).
  - **Built:**
    - three calls per tick (`mcgnn/graphs/annotate.py`): belief (causal);
      `footage` (frames now, +0.4 s, +1 s: `future_frame_steps`), the
      training commands; `choose` (the belief call's frames), measuring
      only. The link-only call and the given-commands path are removed.
    - one command template, images first (`prompts.COMMAND_MODES`); the
      vocabulary lists which heads take arguments (`HEAD_ARGUMENTS`); a
      head given an argument it does not take keeps the head, the argument
      is dropped.
    - `mcgnn/graphs/tracking.py`: per-action channels, balanced accuracy
      against chance (1/k), for both footage and chosen commands. Labels are
      kept on each record only for this (`label_phrases`,
      `commands.labels`).
    - throughput check and projection now use belief + footage calls;
      `scripts/review_graphs.py` shows the footage frames beside the
      commands (checked on a fake annotation).
  - **Audit** (separate read-only review, findings checked before acting;
    full list in `e5-design.md`, "Audit"). Fixed: invalid belief answers no
    longer wipe memory; memory limit 300 words (measured 1.26–1.68 tokens per
    word on stage 1's memories, so ≤ 512 tokens); prompt frame timing; slot
    numbers on the last image; contradictions in the record. Open for the
    user: belief schema, edge direction, cold first tick, the dropped
    simulator-frame check, E5 acceptance criteria.
  - **Cache safety:** data keys unchanged (extracts `b9ddf4c6…`/`812311e6…`,
    packs, targets). The E4 train key changed (`dc2f6b3f…` → `352d8bfa…`,
    through `instructions.button_masks`); E4 runs are dropped. A ruff run
    over `src/mcgnn` reformatted `data/gamewam.py`; restored byte-identical
    at once (keys rechecked), and the file is now excluded from ruff in
    `pyproject.toml` because the cache keys hash it.
  - **Tests:** 168 pass; ruff clean. `test_guidance` failed once in three
    full-suite runs (exact equality of two forward passes, an existing
    test; not touched here).
- **2026-10-13 (the user's decisions on the audit; built, free; not launched):**
  - **Schema kept, made flexible for subgoal hierarchies:** `has_part`
    between subgoals, `then` for order, a subgoal's status as a property
    ("done"); the prompt says to mark a finished subgoal done or drop it and
    add the next.
  - **Edges along the flow** task → subgoal → object → command:
    `has_part`, `targets`, `calls_for`, `guides` (reversed); describing
    edges unchanged (they already point into what they describe). Cycles
    allowed, self-loops dropped (test).
  - **First tick:** memory starts as the task and "just started, no earlier
    screenshots" (`prompts.first_memory`). A belief answer without a memory
    (invalid, or no memory field) now keeps the previous memory.
  - **Simulator rollouts in stage 1:** sheep rollouts 0 and 2 of the latest
    E4 evaluation (`2bf2f9dd…`) and crafting-table rollout 0 of
    `5ca961a5…`, 24 steps each from the episode start; menu state from the
    slot detector (≥ 30 slots). Checked on the real videos: 0–2 slots or
    45–48 per step, nothing between; sheep rollout 0's step 20 is the
    agent's open inventory (looked at). Rollout frames also show a tutorial
    hint and setup chat lines that recordings lack. Summary compares sources
    (`by_source`); tracking uses labelled clips only.
  - **E5 acceptance criteria proposed** (`acceptance.md`, E5), awaiting
    the user.
  - **Proposed, open:** System 1's code-added nodes and edges (patch and
    action nodes, guaranteed paths to the action) and how much freedom Qwen
    has (`e5-design.md`, "System 1's graph").
  - **Tests:** 171 pass; ruff clean; data keys unchanged.
- **2026-10-13 (open vocabulary, `relates`, the decided-design spec; built,
  free; not launched):**
  - **Answered:** node text is open (any mob, item or place, embedded by the
    frozen text embedder at System 1 time; embedding not built yet); only
    types are fixed. The command vocabulary stays fixed by design.
  - **Built (user agreed):** `relates` edges with a free-text label
    (`schema.LABELLED_EDGES`, stored in `Graph.labels`), and a catch-all
    `concept` node type for things that fit no other type (agent addition
    with `relates`, flagged to the user). Tested.
  - **Window length (user question):** 4.8 s is GameWAM's clip format, not a
    principle; raw 7.x segments still answer byte-range reads (17 of 20
    sampled; 3 missing). Options and costs in `e5-design.md`, "Window
    length". Open.
  - **Documentation (user: decided details were systematically missing):**
    `e5-spec.md` now states every decided detail with source and where it is
    built; `e5-design.md` and `description.md` point to it. Root cause fixed
    in `AGENTS.md` ("Record a decision where the next agent will look").
  - **Tests:** 172 pass; ruff clean; data keys unchanged.
- **2026-10-13 (independent review of the spec against the code; fixes; free;
  not launched):**
  - **Review** (separate read-only reviewer): 31 of 36 "built" rows
    confirmed; 5 partly true; several rows credited the user with agent
    choices; some decided details missing; unlisted code choices.
  - **Code fixed (both reproduced first):**
    - command parsing kept "left" as a manner, three manners on one head,
      a command named "right", and a `guides` link from a property; the
      stored graph and the tracking measure then disagreed. Now a node's
      text must be in its type's vocabulary, one manner per head, links
      only from the right belief types; a test asserts graph and measure
      agree;
    - belief edges were not checked for the node types they join, so
      reversed edges passed. Now `schema.EDGE_ENDS` enforces the flow
      (agent's table, awaiting review); tested;
    - review sheets now draw `concept` nodes, `relates` labels and the
      causal choice's problems (rendered on a fake run);
    - the rollout comparison is per task (sheep with sheep, crafting table
      with crafting table) and adds edge-type shares; records carry their
      task;
    - stale docstrings in `prompts.py`.
  - **Spec corrected:** each row now says exactly who decided (user or
    agent); added the rejected Hugging Face path, stages 2–3 (not built),
    the open first-tick question for recorded clips, and an "Open" list;
    the agent-choice list now covers the edge table, tracking details,
    parsing caps, slot-detector and engine settings.
  - **Tests:** 174 pass; ruff clean; data keys unchanged.
- **2026-10-13 (footage frames, long windows decided, data accounting; built,
  free; not launched):**
  - **Footage frames (user's concern: fast moves under half a second):** the
    footage call now sees all 6 stored frames of the next second (one per
    0.2 s step; near a clip's end each available frame once). Stage 1 also
    runs the 3-frame version on the same ticks (`compare_frames=(3,)`,
    tracked as `written_3`) to show whether the extra frames help. Images
    are about 233 prompt tokens each (from stage 1's prompts).
  - **Long windows (user: option 3):** keep the 4.8 s clips and add a few
    hundred 30 s windows from the raw VPT segments. Not built yet.
  - **Data accounting (user):** every training run's metrics now carry a
    data card (`mcgnn/data_card.py`): clips, steps and hours by event family
    and event, for training and validation, next to training seconds, GPU
    and cost. The train stage's code hash changes (E4 runs are dropped).
  - **Full-annotation estimate:** about $12–15 with instruct (range $10–18);
    thinking about 3×; the H100 is the cheapest GPU per tick
    (`e5-design.md`, "Full annotation: cost estimate").
  - **Tests:** 175 pass; ruff clean; data keys unchanged.
- **2026-10-13 (E5 stage 1, instruct and thinking in parallel; user go-ahead
  and ceiling raised "for now"; app `ap-07ZBqYBer8Q6XmA6rCxi9Z`):**
  - **Sample** `5eace4c7…`: 20 recorded clips + 3 rollouts, 552 frames, 177
    menu frames (as expected).
  - **Thinking: stopped by the stop rule.** First belief batch: 3,727 output
    tokens on average, 14/23 truncated, 11/23 with reasoning never closed.
    Its container was stopped; Modal rescheduled the input, so the app was
    stopped as soon as instruct's record was written (no further GPU use).
    At the 3,000-token reasoning budget thinking cannot answer, and with a
    larger budget it would cost several times instruct: dropped (agent
    recommendation).
  - **Instruct** (annotations `4b2df520…`, 115 ticks):
    - belief answers valid 97.4%, 1/115 truncated (greedy: 80%, 20%);
      graphs median 5 nodes (max 11);
    - command answers: footage valid 79%, choose 86%; about 20% hit the
      400-token limit, because 64/115 footage answers repeat the belief
      graph before the commands (prompt fix needed);
    - **tracking (balanced accuracy, chance in brackets), footage, 6
      frames:** camera left/right 0.46 (0.33), up/down 0.29 (0.33), forward
      0.57 (0.5), attack 0.56 (0.5), use 0.44, jump 0.50, inventory 0.48
      (each 0.5). 3 frames: 0.34, 0.35, 0.54, 0.61, 0.52, 0.50, 0.61. Causal
      choice: 0.35, 0.31, 0.59, 0.43, 0.42, 0.50, 0.48. **Fails the proposed
      gate** (≥ 0.15 above chance on camera left/right, forward, attack);
      6 against 3 frames shows no reliable difference at about 80 ticks.
    - camera left/right, footage: player left → Qwen left 6, right 6, none
      4; player none → right 23 of 43; Qwen says "walk forward" on 4 of the
      28 seconds the player walked forward, never "jump";
    - **rollouts against recordings** (same task): node-type shares within
      about 6 points on sheep and crafting table, belief validity 1.0 in
      both; no gross difference;
    - beliefs include hallucinations (e.g. a sheep "dead" at step 10 of a
      clip ending at its kill, "a dead sheep in the hotbar"): the hand review
      is needed.
  - **Throughput (H100, batches of 192):** belief 0.082 s/call (320 output
    tokens), footage 0.053 s/call; sampling runs at about 3,900 output
    tokens/s against greedy's 6,900 (the PyTorch sampler). **Projection:**
    1.91 H100-hours, **$8.26** for all 50,815 training ticks ($11.50 with
    the causal choice); about $1.5 more for 300 windows of 30 s.
  - **Cost:** instruct about $0.43; thinking about $0.42 (about 5.7 min of
    H100 before it was stopped); sample and coordinator cents. **Spend:
    about $46.7.**
  - **Branch:** PR nicbk/mc-gnn#1 merged; the branch restarted from main.
- **2026-10-13 (the game's record in the footage call; built, free):**
  - **Free check on stage 1's records:** none of the 24 cut-off footage
    answers loops (median 974 characters; they restate the beliefs, then
    list many commands). Answers that restate the beliefs do not track
    better (camera 0.45, forward 0.54, attack 0.48 on 51 answers, against
    0.48, 0.61, 0.70 on 30 that do not): no evidence either way.
  - **User decisions:** raise the command limit rather than forbid
    restating (now 1,000 tokens); give the footage call the labels as the
    game's record of keys and mouse, so the facts come from the labels and
    the wording and links from Qwen; the causal choice against the player
    measures imitation, not command quality.
  - **Built:** `prompts.RECORD_SENTENCE`/`RECORD_ASK` (footage mode only;
    a choose call given a record raises); annotation passes each clip's
    label commands, None for rollouts; the throughput check uses realistic
    prompts with the record; `train_against_eval` compares commands per
    tick, empty share and head shares between training and evaluation
    commands; the 3-frame comparison is off by default.
  - **A bug the tests caught before any run:** the new per-clip list in
    `annotate_clips` was first named `records`, overwriting the function's
    output list.
  - **Tests:** 178 pass; ruff clean; data keys unchanged.
- **2026-10-13 (E5 stage 1 with the game's record; user go-ahead; app
  `ap-JD0Hw8AsOBx4Y2AvvAqiG5`; sample `f6bf0829…`, annotations
  `e58e0cbd…`):**
  - The sample was rebuilt, not read from cache: its code hash follows its
    imports into `graphs/annotate.py` and `graphs/commands.py`, both edited
    (cents; identical counts: 20 clips + 3 rollouts, 552 frames).
  - **Validity:** belief 98.3%, footage 100%, choose 100%; no answer cut off
    (footage limit now 1,000 tokens; bulk footage 0/192 against 39/192).
  - **Footage commands follow the record** (balanced accuracy, chance in
    brackets): camera left/right 0.89 (0.33), up/down 0.59 (0.33),
    forward 0.91, attack 0.90, use 0.90, jump 0.98, inventory 1.0 (0.5).
    Up/down is low because Qwen drops the second direction of a turn
    ("turn camera right down fast" written "turn camera right fast", 18
    ticks): the prompt never says a turn may take two directions.
  - **Training against evaluation commands:** footage 2.03 commands per
    tick (the record has 1.92), choose 1.03. Head shares differ: training
    has walk 15%, jump 8%, sprint 5%, click 8%; the causal choice has
    "right click" 22% (training 2%), used for mining and attacking in the
    world (26 ticks: iron ore 7, skeleton 4, leaves 4, grass 4), where the
    vocabulary means "attack"; the prompt marks only "move cursor" as a
    menu action.
  - Command answers still restate the beliefs (dropped by the parser).
    Links: 1.72 per tick; 92/115 ticks with commands linked.
  - **Throughput:** belief 0.083 s/call, footage 0.064 s/call (the record
    makes answers longer). **Projection:** $8.95 for all 50,815 training
    ticks ($12.82 with the causal choice).
  - **Cost:** annotation about $0.42, sample cents. **Spend: about $47.1.**
  - **Agent's review of the sheets** (all 23 rendered; recorded sheep
    `7xx-062419` and crafting rollout read in full):
    - recurring belief hallucinations: a bow and arrows while the player
      melees, "no shots fired yet" carried in memory; "I have just placed an
      oak plank" at a rollout's first tick; one sheep box on a pig;
    - menu slot numbers read correctly (empty slots 17–19 tracked);
      footage commands follow the cursor and camera;
    - **belief edges dropped by `EDGE_ENDS`: 104 of 513 written (20%)**;
      40 would fit reversed (e.g. object → property via `property_of`);
      others are meaningful but not in the table: `needs` object → object
      (crafting ingredients), `location_of` object → object; 29 `relates`
      edges dropped for a missing or long label; `guides` written from a
      subgoal;
    - sheet bug: rollouts show "labels: (nothing)" instead of "no labels".
- **2026-10-13 (user decisions on the sheet review; built, free; not launched):**
  - **Soft schema (user):** default node and edge types encouraged; Qwen may
    write its own short type (≤ 3 words) where none fits; System 1 will
    embed type words with the text embedder. Built in the parsers
    (`custom=True`); `EDGE_ENDS` now reverses an edge that fits only
    reversed and keeps one that fits neither way. `concept` and `relates`
    removed (custom types cover them). Re-parsing stage 1's belief answers:
    547 edges kept against 409 (+138; 39 reversed); custom types seen there:
    "concept" and "relates" (from the old prompt), "uses", "causes",
    "yields", "tool". Remaining problems: 2 bad slots, 1 unknown node.
  - **Evaluation commands like training (user):** the choose call asks for
    every action of the next second, as the game would record it.
  - **Hallucinations (user):** belief prompt: name only what is seen or
    remembered; the held item is the highlighted hotbar slot; first memory
    adds "I know nothing of what happened before".
  - **Slot numbers hid the slots (user: a major problem):** game frames now
    stay unmarked; a numbered close-up of the menu (3×, small corner
    labels; `slots.closeup`) follows them in the belief and choose calls.
    Checked on real menu frames: items and counts stay visible. Boxes are
    scaled to the game frame, not the close-up (test).
  - **Prompt fixes from the review:** turns may take two directions; menu
    heads labelled; "attack" = hit or mine, "use" = use or place.
  - Review sheets: the close-up drawn in the frame's corner; rollouts say
    they have no labels.
  - **Tests:** 180 pass; ruff clean; data keys unchanged.
- **2026-10-13 (edge directions and up/down; built, free; not launched):**
  - **User:** Qwen should get edge directions right itself, custom edges
    included, rather than the parser reversing default types; and the
    up/down misses must be addressed.
  - **Built:** one direction rule for every edge in the belief prompt
    (`EDGE_DIRECTION`); each default edge listed with its ends, generated
    from `EDGE_ENDS` so prompt and check agree; reversed links noted;
    `edge_direction` in the summary. Footage prompt: "Keep every action in
    the record, with all of its directions".
  - **Baseline** (stage 1's answers re-parsed): 39 of 508 default-type
    belief edges reversed (7.7%); 20 of 255 footage links reversed (7.8%).
  - **Tests:** 183 pass; ruff clean.
- **2026-10-13 (controller sentence; handoff before compaction; nothing
  launched):**
  - **User:** add one sentence telling Qwen what the graph is for. Built:
    `prompts.CONTROLLER_NOTE` ("Your graph guides a controller that sees the
    same screen and acts on your commands, so keep to what matters for
    acting now.") in the belief and command prompts. 184 tests pass.
  - **Next (user: after compacting, launch stage 1 again):**
    - **Launch:** `MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID"
      MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET" uv run --no-sync modal run
      --detach src/mcgnn/modal_e5.py::e5_stage1 --decodings instruct`.
    - **Cloud-session setup it needs** (already done in this container; redo
      in a new one): `uv sync --extra train`; `uv pip install
      minestudio==1.1.6 --override <file with opencv-python-headless==4.8.0.76>
      --prerelease=allow`; `uv pip install 'modal[api-proxy-support]==1.6.1'`
      (the session's HTTPS proxy); Modal reads `MODAL_TOKEN_*`, the
      environment has `MODAL_API_TOKEN_*`.
    - **Cost:** about $0.45 expected (the sample is rebuilt for cents, since
      its code hash follows the edited graph modules); hard stop 30 min,
      about $2.2. Spend so far about $47.1.
    - **Expected:** model loaded within about 5 min; belief valid ≥ 0.95;
      footage and choose valid about 1.0, none cut off; footage tracking
      camera up/down ≥ 0.8 (was 0.59), others about 0.9; `edge_direction`
      reversed shares clearly below 7.7% (beliefs) and 7.8% (links);
      `train_against_eval` choose about 2 commands per tick (was 1.03), little
      "right click" outside menus; custom types used sometimes.
    - **Stop if:** no model load by 12 min, an OOM or traceback, or the
      first belief batch mostly cut off or invalid.
    - **Then:** download `e5/annotations/<key>/records.jsonl` and the
      sample's `sample.npz`, render `scripts/review_graphs.py`, review
      hallucinations, close-ups and edges with the user; then stage 2
      (300–500 clips, about $1) and the 30 s windows (not built).
- **2026-10-13 (E5 stage 1 again, instruct; user go-ahead after compaction;
  app `ap-Fgm35Nu05flHFCRkMCOHeu`, 19:23–19:31 UTC, stopped):**
  - **Run:** sample `2b40605f3b09719b` (rebuilt: graph modules changed),
    annotations `276897f075e3ea5a`; 115 ticks (20 recorded clips, 3
    rollouts). Model load 142 s, calls 140 s. **Cost** about $0.35 (Modal's
    estimate in the record) plus cents for the sample; spend so far about
    $47.5. Projection for full annotation: 2.24 GPU-hours, $9.67 ($13.89
    with the causal choice).
  - **Against the expectations written before launch:**
    - belief valid 0.965 (≥ 0.95: met); footage 1.0, choose 0.983, none cut
      off (met);
    - footage tracking camera up/down **0.86** (was 0.59; ≥ 0.8: met);
      others 0.81–0.98 against chance 0.33–0.5;
    - reversed shares: beliefs 30 of 503 (6.0%, was 7.7%: lower, not
      clearly); footage links 31 of 314 (**9.9%, was 7.8%: not met**);
    - choose 1.44 commands per tick (was 1.03; about 2 expected: partly
      met); its heads are 39% "attack" against 14% in training commands;
      its tracking is near chance on the camera (0.43, 0.31) and jump;
    - "right click" 1.1% of footage heads, 1.8% of choose (met);
    - custom types: rare (1 custom edge "contains"; node types "item",
      "slot", "menu" 4 times).
  - **Found in the records and sheets (review with the user pending):**
    - **Slot numbers without a close-up:** 65 of 82 ticks with no menu
      open name a "slot" on objects (hotbar positions such as "stone sword
      [1]", and nonsense such as "sheep [1]"). System 1 would link patches
      to a slot that is not on screen.
    - **Stack counts read as slot numbers** in a menu (8xx-015420: "oak log
      [16]", the 16 being a count; memory "hotbar slot 16").
    - **Boxes often off the object** (e.g. 7xx-046882 steps 5, 10, 20;
      sim-1 every tick; 8xx-015420 step 0), never measured so far.
    - **Hallucination remains** at a rollout's first tick: "holding an egg
      (slot 1)" with an empty hand (sim-1).
    - The close-ups work: items and counts are visible, and slot 39 named
      correctly for the log (8xx-015420 step 5).
    - Command answers restate belief nodes (the parser drops them; 90
      footage and 280 choose "repeated id" problems), harmless but noisy.
  - Review sheets rendered locally (`scripts/review_graphs.py`; 23 sheets).
- **2026-10-13 (lettered slots; built, free; not launched):**
  - **User:** replace slot numbers with letters (no confusion with stack
    counts or the hotbar's numbers); letter the hotbar at all times, small
    enough not to hide the items.
  - **Built:** `slots.slot_label` (A … Z, AA, …); the hotbar A to I: a
    lettered close-up of the HUD hotbar follows the frames when no menu is
    open (its GUI scale measured from the outline on the frame's bottom
    row; 0.67 on 6xx-014361, 1 elsewhere), and in a menu the bottom row is
    A to I (173 of 177 stage-1 menu frames; 4 partly hidden), others J on.
    Hotbar commands are "select hotbar A" … "I". Slots not on the close-up
    are dropped from the node (`keep_shown_slots`). Checked on the stage-1
    frames: letters in the corner, items and counts visible.
  - **Known gap:** menus at a GUI scale below 1 are not detected (1 of 20
    clips; those ticks get the hotbar's close-up).
  - **Discussed, not built:** boxes and held commands (e5-design.md,
    "Boxes and held commands"), with the camera flip counts from the
    rerun's records.
  - **Tests:** 190 pass; ruff clean. The train stage's key changes (it
    imports `graphs.commands`), as with every earlier command edit; no E5
    training result exists yet.
- **2026-10-13 (command history for the choose call; built, free; not launched):**
  - **User decisions:** no E4 check without the tracked object; System 1
    without tracker or boxes; build the command history; then the user's
    vision and action routing (recorded in the spec, not built).
  - **Built:** the choose call is shown its last 3 ticks' choices, oldest
    first, with "continue an action that is under way unless what you see
    now calls for a change" (`prompts.history_text`), chained per clip in
    the annotation and stored as `history_in`; the summary's `continuity`
    counts turn holds and flips and attack holds for the player, the
    footage and the choice (rerun baseline: choice 4 same / 0 flipped / 23
    start-stop / 53 neither; player 9 / 11 / 34 / 26).
  - **Tests:** 194 pass; ruff clean.
- **2026-10-13 (routing answers; letter legibility probe; built, free; not launched):**
  - **User, for the routing build:** keep the `readout` fallback beside
    Qwen's action edges; an object on a lettered slot also gets its slot's
    patch edges; stop asking Qwen for boxes (recorded in the spec).
  - **User question:** are the slot letters legible to Qwen? Qwen's
    processor (pinned revision: 65,536 to 16,777,216 pixels, multiples of
    32) keeps the close-ups at about their size (hotbar 102×582 → 128×640;
    menu 492×528 → 480×512); letters are about 10 px tall. Readable by eye
    at that size; not yet measured for Qwen.
  - **Built:** `graphs/legibility.py` and `modal_e5.e5_legibility`: on
    every tick's close-up of sample `2b40605f3b09719b`, Qwen (instruct)
    reads all codes (115), names the inventory slots holding items (33
    menus) and the highlighted hotbar slot (78), each against a truth from
    the pixels (checked on the sample; dry run with perfect answers scores
    1.0). Tests: 200 pass.
  - **Detector faults seen while checking:** a false slot "S" on the
    inventory's player preview; some occupied slots undetected in one menu.
- **2026-10-13 (legibility probe launched; user go-ahead; about $0.30,
  hard stop 15 min ≈ $1.1):**
  - **Legible if:** hotbar codes read exactly on ≥ 90% of close-ups; menu
    codes ≥ 0.95 similarity; highlighted slot right on ≥ 80%; items
    precision and recall ≥ 0.8.
  - **Stop if:** no model load by 12 min, or a traceback.
- **2026-10-13 (legibility probe result; app `ap-hC744cF5yUpnK5bwPB1zUf`,
  stopped; results `e5/legibility/5b96c52469a016fb`):**
  - **Cost** about $0.24 (Modal's estimate: load 181 s, 226 answers in
    11 s); spend so far about $47.75.
  - **Against the pass levels:**
    - highlighted hotbar slot: **78/78** (≥ 80%: met);
    - hotbar codes read exactly: 0.84 (≥ 0.90: **not met**), similarity
      0.93;
    - menu codes: similarity 0.951 (≥ 0.95: met), exact 0.30;
    - items: precision 0.70, recall 0.83 (≥ 0.8: **precision not met**).
  - **Why, from the answers:**
    - every hotbar miss (13) lists only the slots holding items, in order,
      leaving out the empty slots' codes; no code was misread;
    - menu misses are mostly the crafting group (K, L, N, P, Q) left out
      of the row-by-row reading; codes not on the close-up were given 3
      times in 33 menus;
    - many item "false positives" are slots outside the four rows asked
      about; within those rows, precision 0.80 and recall 0.90 (345 right,
      84 extra, 37 missed); the extra ones concentrate in two crowded
      menus (9xx-000350 steps 15-20, with an item on the cursor;
      7xx-035028, where the detector missed occupied slots, which get no
      letter).
  - **Reading:** the letters are legible (the held slot always right; no
    misread codes); linking a letter to the item under it is the weaker
    part in crowded menus, and the detector's missed slots add to it.
- **2026-10-13 (slot detector fixes; user go-ahead; built, free):**
  - **False slots:** a slot's dark top and left sides must have a
    non-dark line just outside them (`OUTSIDE_DARK`), so the black player
    preview and dark tooltips no longer give slots.
  - **Hidden slots:** when the four bottom rows have the inventory's
    spacing (3 rows one slot apart, the hotbar 4 GUI pixels lower) and its
    9 columns are found, each missing grid position is added if half of
    its dark top or left side is there (`_complete_inventory`).
  - **Checked on the 177 menu frames of the sample:** 124 slots removed
    (player-preview corners, tooltips, a dark panel; one real armour slot
    in 2 frames of 7xx-035028), 254 added (inventory slots under stack
    counts or the cursor). Close-ups viewed: 7xx-035028, 9xx-000350 and
    8xx-015420 now letter every inventory slot, and "S" on the preview is
    gone. Tests: 202 pass (the two new ones fail on the old detector).
  - Not fixed: menus at a GUI scale below 1 (1 of 20 clips).
- **2026-10-13 (large result slots; user's catch; built, free):** the
  detector looked only for 18-pixel slots, so the 26-pixel result slot of
  the crafting table, furnace and villager trades had no letter. Slots of
  both sizes are now found (`slots.SLOT_SIZES`); the large slot's border
  matches the same bevel (scores 2.0 and 1.96 of 2). On the sample: found
  in 77 menu frames; 10 frames still miss it under the cursor and an item
  tooltip; 3 frames flagged as a menu show none yet (hotbar close-up).
- **2026-10-13 (vision and action routing; user go-ahead; built, free; not launched):**
  - **Prompt:** the belief call is told of two more nodes, "vision" (the
    controller's view of the screen) and "action" (what it does), with
    default edges `shows` (vision → node) and `informs` (node → action),
    and that commands are always linked to the action. Boxes are no longer
    asked for (the example now shows the two routing edges instead).
  - **Parsing:** routing edges are kept; one into "vision" or out of
    "action" is reversed, one between them dropped; Qwen's nodes may not
    use those ids or types.
  - **Assembly** (`graphs/assemble.py`): per step, every patch → action
    (`reads`); every patch → each node Qwen linked from vision; a slot's
    patches → its object; every command head → action (`controls`);
    Qwen's `informs` edges; `readout` for nodes with no path to the
    action; arguments feed their head. The summary's `routing` counts
    vision, informs, readout and slot edges per tick.
  - **Checked:** a dry run on two sample clips with a fake Qwen (the
    review sheet draws VISION and ACTION in blue); 207 tests pass.
- **2026-10-13 (stage 1 with letters, history and routing; user go-ahead;
  about $0.45, hard stop 30 min ≈ $2.2):**
  - **Expected:** belief valid ≥ 0.95; footage and choose valid ≈ 1.0;
    no boxes written; `slots_named.not_shown` small (slots named only from
    the close-up) and hotbar slots named on most ticks without a menu;
    `routing.ticks_with_vision` ≥ 0.8, `readout_mean` small (< 2);
    `continuity.chosen.camera_x.same` up from 4 with `flipped` still near
    0; footage camera up/down ≥ 0.8.
  - **Stop if:** no model load by 12 min, an OOM or traceback, or the
    first belief batch mostly cut off or invalid.
- **2026-10-13 (stage 1 result; app `ap-fHGjwOmFpaT4iCfcQWDsse`, 21:41–21:49
  UTC, stopped; sample `7f5f1a8f62d03e38`, annotations `a9bf11a355d5d858`):**
  - **Cost** about $0.43 (Modal's estimate) plus cents for the sample;
    spend so far about $48.2. Belief answers are longer (485 output tokens
    against 330: routing edges, more nodes), so full annotation is now
    projected at $11.12 ($15.79 with the choice), up from $9.67.
  - **Against the expectations:**
    - belief valid 0.974, footage and choose 1.0 (met); no boxes written;
    - slots: none named that were not shown (met); the hotbar slot named
      on 18 of 79 ticks without a menu (**not met**); Qwen also wrote 46
      nodes of its own type "slot" (text "B") instead of the slot field;
    - routing as parsed in the run: vision on 74% of ticks (**not met**)
      because of a parser defect (below); re-parsed: vision on **98%** of
      ticks (3.6 per tick), Qwen's own action edges 1.05 per tick, the
      fallback 3.5 per tick, mostly objects linked to no command (231 of
      343 objects);
    - footage camera up/down 0.92 (met), others 0.88–1.0;
    - **choose: "attack" nearly every second.** Attack held on 66 of 80
      consecutive pairs (player 26); turning almost gone (same 2, flipped
      0, start-stop 11, neither 67; before: 4 / 0 / 23 / 53); its
      tracking at chance on every channel. It chose "attack" at first
      ticks too, without history. Several prompts changed since the last
      run, so the history is not the only possible cause.
    - edge directions: 9.7% of default belief edges reversed (was 6.0%;
      mostly `location_of` written object → location), footage links 17%
      (was 9.9%).
  - **Parser defects found and fixed (free; the run's answers re-parsed):**
    Qwen listed "vision" and "action" as its own nodes (type "vision",
    id "n7") and routed through those ids, so those edges were dropped:
    now read as the controller's nodes (`schema.controller_aliases`).
    Qwen also wrote 120 edges as `{"from": a, "<type>": b}`: now read
    (`schema._spelled_out`). Lost belief edges: 215 → 7. The routing
    paragraph now says to write "vision" and "action" directly as edge
    ends, not as nodes. Tests: 209 pass.
  - **Also seen:** 6 of 115 memories (mostly first ticks) copy prompt text
    ("After the screenshots comes a close-up…").
- **2026-10-13 (history wording; user; built, free):** the user asked
  whether the history was used in training. It is not: only the choose
  call (evaluation commands) gets it; the footage call (training
  commands) never does (`command_text` refuses; a test checks it). The
  stuck "attack" was in the choose call. The user's wording replaces
  "continue an action under way": use the earlier commands only to carry
  a longer action through to its end when it still fits what is seen,
  otherwise change course.
- **2026-10-13 (why the choice says "attack"; free analysis):** on the
  recorded clips, the choose call chose attack on 52 of 100 ticks without
  the history (previous run) and 59 of 100 with it: kill 28/35 → 34/35,
  mine 22/25 → 24/25, crafting 2/40 → 1/40; first ticks (no history) 10/20
  → 11/20. So it is mostly a task prior (kill or mine: attack), present
  before the history, which added a little. The user's point: replaying
  the choice on recorded footage measures agreement with that player,
  not quality; and with the history it is worse than that, since the
  history fed back holds Qwen's own choices, which never happened in the
  footage, a situation evaluation never produces. The choice's tracking
  and continuity numbers are therefore not evidence about the history.
- **2026-10-13 (the choice dropped from the annotation; user decision;
  built, free):** `annotate_clips` runs the belief and footage calls only;
  records, summary (`chosen_valid`, its tracking and continuity,
  `train_against_eval`), the cost projection (`usd_with_choice`) and the
  review sheets no longer carry the choice. The choose prompt, its
  command history (`prompts.history_text`) and the engine's support stay
  for the evaluation service. A stage run now costs about a third less
  GPU time. Tests: 208 pass.
- **2026-10-13 (plan documented; prompt fixes; stage 1 check run; user
  go-ahead; about $0.30, hard stop 30 min ≈ $2.2):**
  - **Plan:** [e5-plan.md](./e5-plan.md) (the agreed order of the rest).
  - **Prompt fixes:** a slot is never a node of its own, it is the object's
    "slot"; the held item, when it matters, is an object with its slot's
    letter; "in hotbar" dropped from the location examples; the memory is
    about the game only, never these instructions. The summary's `format`
    counts the slips (last run, re-parsed: slot nodes 46, memories quoting
    the prompt 6, controller nodes declared 150, belief edges lost 7).
  - **Expected:** belief valid ≥ 0.95, footage ≈ 1.0; `format.slot_nodes`
    well below 46 and `memory_quotes_prompt` 0–1; `edges_lost` < 20;
    `controller_declared` well below 150 (the prompt now says not to list
    them); `routing.ticks_with_vision` ≥ 0.9; hotbar slots named on at
    least half the ticks without a menu (was 18 of 79); footage camera
    up/down ≥ 0.8; about two thirds of the last run's GPU time.
  - **Stop if:** no model load by 12 min, an OOM or traceback, or the
    first belief batch mostly cut off or invalid.
- **2026-10-13 (stage 1 check result; app `ap-lxKx7Ul5DLLn6FXeqGTQKS`,
  22:18–22:24 UTC, stopped; sample `fd8d3ed2a1ddf401`, annotations
  `e65ef040787bb2a0`):**
  - **Cost** about $0.37 (Modal's estimate; model load 181 s of 304 s)
    plus cents for the sample; spend so far about $48.6. Full annotation
    projected at $10.31 (belief answers 433 tokens, from 485).
  - **Against the expectations:**
    - belief valid 0.957 (≥ 0.95: met, down from 0.974); footage 0.991;
    - slot nodes 20 (from 46: met); controller nodes declared 24 (from
      150: met); belief edges lost 10 (met); vision edges on 95.5% of
      ticks (met); the hotbar slot named on 50 of 79 ticks without a menu
      (from 18: met);
    - memories quoting the prompt: 2, of which one is the first memory
      kept unchanged and one says "(close-up)" in a sentence about the
      game: no instruction copied (met in substance; the counter is
      coarse);
    - default belief edges reversed 4.7% (lowest so far), footage links
      7.9%;
    - footage camera up/down 0.89 (met); **camera left/right 0.80, down
      from 0.88**: 8 of 48 turning ticks lost their direction (2 in the
      last run), because the footage call linked direction nodes it never
      declared (28 of 100 ticks had such links, from 18) or wrote manners
      outside the vocabulary ("normal").
  - **Also seen on the sheets:** a world object given a hotbar letter
    ("sheep [C]", 7xx-046882 step 20).
- **2026-10-13 (footage argument fix; stage 1 check run; user go-ahead;
  about $0.35, hard stop 30 min ≈ $2.2):**
  - **Prompt fixes (option a):** the footage call is told to list every
    direction and manner node in "nodes" before an edge uses it, and that
    a manner is only "slow" or "fast"; the belief call that only items in
    the hotbar or an open menu are on a slot, never things in the world.
    The fill-in from the record (option b) is held back unless this fails.
  - **New counters** in `format`: `footage_links_lost` and
    `directions_lost` (recorded commands with directions written bare).
    Last run: 68 and 16.
  - **Expected:** `directions_lost` well below 16 (≤ 5) and
    `footage_links_lost` well below 68; footage camera left/right back to
    ≥ 0.85, up/down ≥ 0.8; belief valid ≥ 0.95, footage ≈ 1.0; the other
    `format` counters no worse than last run (slot nodes 20, controller
    declared 24, belief edges lost 10); vision on ≥ 90% of ticks; hotbar
    slots named on at least half the ticks without a menu.
  - **Stop if:** no model load by 12 min, an OOM or traceback, or the
    first belief batch mostly cut off or invalid.
- **2026-10-13 (stage 1 check result; app `ap-2BscX4XKzc7HBgJ28gVvbS`,
  22:44–22:50 UTC, stopped; annotations `c041128c264c8669`):**
  - **Cost** about $0.40 (Modal's estimate); spend so far about $49.0.
    Full annotation projected at $11.42 (timing varies run to run: belief
    answers were shorter than last run, 393 against 400 tokens in bulk).
  - **Against the expectations:**
    - **directions lost 5** (from 16; ≤ 5: met); footage links lost 27
      (from 68: met); footage tracking: camera left/right **0.91** (from
      0.80), up/down 0.92, every channel ≥ 0.9 (met);
    - belief valid 0.974, footage 1.0 (met); vision on 99% of ticks;
      belief edges lost 6; the hotbar slot named on 41 of 79 ticks
      without a menu (≥ half: met);
    - slot nodes 26 (last 20) and controller nodes declared 35 (last 24):
      slightly worse, within what one sampled run per prompt can show;
    - the 4 memories flagged as quoting the prompt are first-tick
      memories left unchanged, not copied instructions (4 of 23 clips
      kept "I have just started…" after their first look);
    - **mobs still given hotbar letters: 15** (last run 18): the sentence
      "never a thing in the world" barely helps; each puts a sheep or a
      skeleton on a hotbar slot's patches.
    - footage links written from command to belief and reversed by the
      parser: 56 of 288 (last 22 of 278).
- **2026-10-13 (stage 2 built; user: "track in stage 2, continue"; free):**
  - **Sample:** about 400 clips (`STAGE2_GROUPS`, stage 1's mix 20 times
    larger) drawn from the clips stage 1 did not use, so prompts tuned on
    stage 1 are checked on others, and 12 rollouts (6 sheep, 6 crafting
    table) from two evaluation runs stage 1 did not use.
  - **Storage:** one compressed file per clip (`clips/<clip_id>.npz`, a
    third of the raw size) instead of one array, and annotation in chunks
    of 100 clips, so neither job holds a large sample in memory (stage 3
    needs this too).
  - **Gate** (`stages/graph_gate.py`), levels set from the stage-1 runs
    before stage 2: checked with known answers, the run before the
    direction fix fails 4 levels and the last run passes all.
  - **Tracked, not gated:** mobs given a slot (`kill_targets_on_slots`;
    last stage-1 run: 15).
  - **Review:** `scripts/review_graphs.py <records> <sample_dir> <out>
    --random 30` renders 30 ticks drawn at random.
  - **Dry run** on the stage-1 sample converted to the new layout, with a
    fake engine: 4 chunks, 115 records, gate, 30 random ticks on 17
    sheets. Tests: 211 pass.
- **2026-10-13 (stage 2 launched; user go-ahead; about $1.2 expected,
  hard stops 45 min annotation ≈ $3.3, 40 min sample):**
  - **Expected:** the gate passes (`GATE` line); sample about 400 recorded
    clips plus 12 rollouts, about 9,900 frames; `CHUNK` lines every 100
    clips; belief batches mostly not cut off; format slips near stage 1's
    rates; `kill_targets_on_slots` around 13% of ticks.
  - **Stop if:** no model load by 12 min, an OOM or traceback, the first
    belief batch mostly cut off or invalid, or the sample job past 25 min.
- **2026-10-13 (stage 2 result; app `ap-KhBRTVTdQmJlEOKcflmCma`, 23:27–23:57
  UTC, stopped; sample `def228664e801284`, annotations `af9d7fc6ae1a2c18`):**
  - **Cost** about $1.55: annotation $1.45 (Modal's estimate, 1,046 s
    with a 142 s load), sample $0.05 (598 s on CPU), coordinator cents.
    Spend so far about $50.5. My estimate was $1.2: the annotation ran at
    0.44 s per tick (estimated 0.25), with the GPU busy 72% of the time
    (CPU image preparation between batches) and batches of 100 slower per
    call than the throughput check's 192 (belief 0.17 against 0.084 s,
    footage 0.146 against 0.095 s). At this path's rate the full
    annotation would cost about $27; the projection printed ($10.90)
    assumes the throughput check's rate.
  - **Gate: FAILED** on 2 of 13 levels (stage 3 stays blocked):
    footage follows forward 0.849 (≥ 0.85) and recorded directions lost
    10.2% (149 of 1,461; ≤ 8%). Passed: belief valid 0.958, footage valid
    0.999, camera left/right 0.919, up/down 0.918, attack 0.871, use 0.898,
    jump 0.953, inventory 0.968, belief edges lost 1.1%, footage links lost
    15.0% (at its bound), vision edges on 96% of ticks.
  - **One cause for both failures:** the footage call writes "walk" without
    its direction: 121 of the 149 lost directions are bare "walk" (turn
    camera 20 of 692, move cursor 8 of 224), and 109 of the misses on the
    forward channel are a bare "walk" where the player walked forward. In
    42 such ticks the answer has no format problem at all: Qwen takes
    "walk" to mean forward. Stage 1's clips showed 5.4% lost; on held-out
    clips it is 10.2%.
  - **Tracked:** mobs given a slot 157 of 2,060 ticks (7.6%); slot nodes
    595; controller nodes declared 389 (read correctly); 15 slots named
    that were not shown.
  - **Recorded against simulator** (same task): sheep 300 recorded ticks
    against 30 rollout ticks, crafting table 200 against 30; validity
    0.97/1.0 and 0.955/0.967; median 6 nodes in each but the crafting
    rollouts' 6 against 7; node-type shares within a few points (rollouts:
    slightly more "slot" nodes on sheep, more locations on crafting).
  - **Review:** 30 random ticks rendered (`--random 30`, seed 0) for the
    user.
- **2026-10-14 (bare "walk" read as forward; user decision; free):**
  - **Data:** of stage 2's 121 bare "walk" commands, the game's record shows
    forward 102 (84%), forward plus a side 7, back 7, a side only 5.
  - **Rule (user):** the command parser gives a "walk" with no direction the
    direction "forward", for training and evaluation commands alike, noted
    as a problem on the answer. Preferred to filling from the record, which
    would fix training commands only.
  - **Stage 2 re-parsed** from its stored raw answers with the rule: the
    gate **passes** (forward 0.849 → 0.962, recorded directions lost 10.2%
    → 1.9%; every other level unchanged). The record on the volume holds
    the old parse, so stage 3's gate check must re-parse stage 2's stored
    answers with the current parser (the raw answers are kept for this).
  - Tests: 212 pass.
- **2026-10-14 (annotation speed-ups; built, free; not launched):**
  - **Preparation ahead of the GPU** (`annotate._prefetched`): a background
    thread prepares the next 2 ticks (frames, slots, close-ups) on 4
    worker threads while the engine answers the current one. Inputs never
    depend on the model's answers, so they are unchanged (tested against
    serial preparation; an error in the thread reaches the caller).
    Measured locally on 29 stage-2 clips: 100 ms per clip-tick serially,
    32 ms with 4 workers.
  - **Larger batches:** chunks cut by frames (`CHUNK_FRAMES` 12,000, about
    8.3 GB): about 500 recorded clips per batch instead of 100.
  - **Several GPUs:** `e5_annotate(shard, n_shards)` annotates every
    n-th clip, part of the cache key, for parallel GPUs on one sample.
  - **Measured in the summary:** `seconds_per_tick` (wall) and `gpu_busy`
    (share of the annotation the engine was generating).
  - **Next:** a speed check on stage 2's sample (one GPU, one chunk of
    412 clips) to measure the real rate before stage 3 is costed.
  - Tests: 215 pass.
- **2026-10-14 (speed check launched; user go-ahead; about $0.7, hard stop
  45 min ≈ $3.3):** `e5_annotate` on stage 2's sample `def228664e801284`
  (412 clips, one chunk), instruct.
  - **Expected:** `gpu_busy` ≥ 0.9; `seconds_per_tick` about 0.2 (stage 2:
    0.44); belief and footage per-call seconds near the throughput check's
    (0.08–0.1); the gate passes on the fresh answers (with the bare-walk
    rule).
  - **Stop if:** no model load by 12 min, an OOM (one chunk of about
    9,900 frames, about 7 GB, in 32 GB), or a traceback.
- **2026-10-14 (speed check result; app `ap-yKxlRUh1u70DXMaSKBjKmU`,
  00:32–00:45 UTC, stopped; annotations `dc53f78a9c49fbdc`):**
  - **Cost** about $0.93 (Modal's estimate; 186 s load, 518 s annotating),
    plus cents for the coordinator; spend so far about $51.5. (The first
    launch attempt failed in Modal's command line before starting: no
    cost; `e5_speed_check` added.)
  - **Speed:** **0.251 s per tick** (stage 2: 0.44), **GPU busy 96%** (stage
    2: 72%). Per call at batches of 412: belief 0.136 s, footage 0.106 s
    (stage 2 at 100: 0.17 and 0.146); the larger batch helped less than
    hoped, so generation now sets the rate.
  - **Full annotation at this measured rate:** 50,815 ticks × 0.251 s =
    3.55 H100-hours, about $15.6, plus about $1.4 for 6 model loads and
    about $1.2 of CPU to build the full sample: **about $18**; on 6 GPUs
    in parallel about 40 min of wall time.
  - **Gate on fresh answers: FAILED** on one level, footage links lost
    16.5% (≤ 15%; stage 2 had 15.0%). Every other level passes, the
    bare-walk rule included: forward 0.975, recorded directions lost 2.2%.
  - **What the lost links are:** of 816, 434 are footage-call edges to or
    from "vision" or "action" (Qwen copies the routing it sees in the
    beliefs; code links every command to the action anyway, and vision
    edges belong to the belief call), 365 are argument or command ids
    never declared, 13 other. Without the controller-node edges the loss
    is 7.7%.
- **2026-10-14 (30 s window cutter; built by a subagent, reviewed; free):**
  - `mcgnn.data.vpt_windows` cuts a window from a raw VPT 7.x segment
    (streamed by byte ranges) ending at a GameWAM clip, converts the
    per-tick JSONL to GameWAM's 22-value action and 6-value state with
    GameWAM's own rules (from its code, github.com/yunncheng/GameWAM,
    Apache-2.0), skips idle frames as GameWAM's converter does, draws the
    menu cursor as VPT does, and writes GameWAM's parquet and MP4 format.
  - **Checked against GameWAM's own files** (`scripts/check_vpt_windows.py`):
    the subagent's 15 clips from 13 players, and 2 more chosen by the
    orchestrator that the subagent never used (7xx-012345, 7xx-064000):
    actions, state, validity and padding exactly equal on all 17; frames
    within re-encode noise (mean absolute difference 0.9–3.1 per 255,
    clearly worse one frame off, so aligned); the extract stage's
    `_decode_clip` gives equal buttons, camera and menu flags.
  - Download per window: median 34 MB (6–83), 7–98 s on CPU; no segment
    missing among the 17.
  - **Proposal awaiting the user:** "30 s" read as 600 frames in GameWAM's
    frame space (e5-design.md, "Window length").
  - **Not built:** the stage that chooses the few hundred clips, cuts their
    windows (assets must ship to Modal: the default packaging may copy
    only .py files) and adds them to the packs. Tests: 234 pass.
- **2026-10-14 (user answers; footage routing kept; free):**
  - **Windows:** the user accepts 600 frames in GameWAM's frame space,
    "as long as we have high quality longer duration video clips we can
    use for specific tasks".
  - **Footage links:** the user: the vision and action nodes matter and the
    graph's contents must be kept. Of the 434 footage-call edges counted
    lost, 387 were vision → command and 35 belief → action: the parser now
    keeps them (`prompts._routes`), and assembly turns them into patch →
    command and belief → action edges. Re-parsed, the speed check's
    answers pass the gate (footage links lost 16.5% → 7.1%). Tests: 235.
  - **Cost:** the user requires the full annotation to be inexpensive,
    since it may run more than once (now about $18 per pass).
- **2026-10-14 (regression check of the speed-ups; user request; free):**
  - **Where the dropped footage routing came from:** the routing build
    (`5f34004`) let the belief parser accept "vision" and "action" as edge
    ends but not the footage-call parser, so the footage call's routing
    edges were dropped from the start; the speed-ups (`5f23fa1`) touched
    only the annotation loop, the stage runner and the Modal entry point,
    not the parsers, prompts, schema or assembly. Fixed in `7f8bee6`.
  - **Check:** the annotation run before the speed-ups (`f043d7a`), after
    them (`5f23fa1`) and at HEAD (`7f8bee6`), each from its own checkout,
    on 29 real stage-2 clips with a deterministic fake engine answering
    from a hash of every input it receives (images, task, memory, belief
    graph, game record). Before and after the speed-ups: **identical**
    records (145). At HEAD the only difference is the intended one: the
    footage graph's vision → command edge is kept (145 rows); belief
    graphs, memories, slots and commands are unchanged.
  - **Audit** of deletions in the graph code since the routing build:
    `assemble.py` unchanged, `legibility.py` unchanged since written; the
    only removed definitions are the old `load_clips(sample_dir)` (now
    with an optional clip list) and `train_against_eval` (removed with
    the evaluation-time choice, the user's decision of 2026-10-13).
- **2026-10-14 (user instructions before compacting; nothing launched):**
  - **Speed-ups by behaviour** (the user: mark which do not change
    functionality):
    - *Behaviour-preserving, no quality test needed:* preparing ticks ahead
      in a background thread on a worker pool (`annotate._prefetched`;
      inputs proven identical to serial preparation, and the whole
      annotation identical before and after on 29 real clips with a
      deterministic engine); sharding clips across GPUs (`e5_annotate`
      `shard`/`n_shards`: each clip annotated exactly as alone); the
      per-clip compressed storage and lazy loading.
    - *Same behaviour in distribution, not bit for bit:* batches cut by
      frames (about 500 clips instead of 100). The prompts and settings
      are unchanged, but vLLM's numerics can differ slightly with batch
      composition, so sampled answers are not token-identical across batch
      sizes; the speed check's gate and statistics matched stage 2's within
      run-to-run noise.
    - *Behaviour-changing:* the compact answer format (what Qwen writes).
  - **Plan for the compact format (user):** keep the JSON format as the
    preserved baseline; add the compact format beside it as an option
    (part of the cache key, JSON stays the default); then:
    1. free: convert the speed check's 2,060 stored belief and 2,060 footage
       answers mechanically to lines and read them with the new reader:
       every graph must equal the JSON reader's;
    2. paid (about $0.5, needs the user's go-ahead): annotate the same 412
       stage-2 clips (sample `def228664e801284`) in the compact format and
       compare with the JSON run `dc53f78a9c49fbdc`, with criteria written
       down before launch (every gate level passes; nodes and edges per tick
       within about 10%; routing and slot naming within the noise seen
       between stage 2 and the speed check; footage tracking per channel
       within 0.02; 30 random ticks side by side for the user);
    3. only if it passes does the full annotation use it.
  - **Field format:** pipe-separated lines (`n1 | subgoal | kill sheep`,
    `n1 | targets | n2`, sections NODES / EDGES / MEMORY): 43% of JSON's
    output tokens on 300 real answers (belief 403 → 190, footage 237 → 83);
    a full pass about $10–11 instead of about $18.
  - **Still waiting on the user:** the project's new cost cap (estimate
    $100–135); E5's acceptance criteria.
- **2026-10-14 (cost cap; line format built and checked free; nothing launched):**
  - **Cost cap:** the user approved it ("I approve the cost cap"); recorded
    as $135, the top of the agent's estimate of $100–135 (DESIGN.md,
    "Compute"; the figure is the agent's reading). Spend so far about $51.5.
  - **Speed-ups by behaviour:** as classed in the entry above; nothing
    changed.
  - **Line format, built as an option** (`graphs/lines.py`,
    `prompts.ANSWER_FORMATS`, `answer_format` on `VllmEngine`,
    `e5_annotate` and `e5_speed_check`, in the cache key). JSON stays the
    default: its prompts and prefixes are **byte-identical** to before
    (hashes of every prompt kind compared before and after the change). The
    two formats differ only in the slot sentence, the reply paragraph with
    its example, "nodes" vs NODES, and how the command call is shown its
    beliefs (lines in the line format); a test masks those pieces and
    asserts the rest equal. Both are read by the same parser: the line
    reader only builds the raw object JSON would give.
  - **Free reader-equivalence check** on the speed check's stored answers
    (`dc53f78a9c49fbdc`): each JSON answer written as lines and read back.
    **4,045 of 4,045** answers that were valid JSON (1,989 belief, 2,056
    footage) give the same nodes, edges, memory and problem notes (notes
    differ only in printing a missing field as `''` instead of `None`).
    The 75 answers that were not valid JSON have nothing to convert.
  - **Re-reading runs** (`graphs/reparse.py`): rows rebuilt from their raw
    answers with the current parser; identical on rows made by the current
    code (145 rows, and the end-to-end test), and on the speed check it
    changes only the 149 footage graphs that gain the routing kept since
    `7f8bee6`. Stage 3's gate can use it on stage 2's answers.
  - **Checks fixed before the comparison run** (`stages/format_comparison.py`,
    `scripts/compare_answer_formats.py`; agent's tolerances, awaiting
    review): every stage-2 gate level passes; belief and footage nodes and
    edges per tick within 10% of the JSON run either way; vision, action,
    readout and slot-link edges per tick, ticks with a vision edge and slots
    named per tick within the difference between two JSON runs of the same
    clips (floored at 0.02 for shares, 0.05 for means); validity and each
    footage-tracking channel at most 0.02 lower. Baseline: the speed check
    (`dc53f78a9c49fbdc`); the noise from stage 2's run of the same sample.
  - **The two JSON runs, re-read** (speed check / stage 2): belief nodes
    6.33 / 6.31, belief edges 9.46 / 9.45, footage nodes 3.54 / 3.53,
    footage edges 4.17 / 4.09, vision edges 3.88 / 3.89, action edges
    1.02 / 1.02, readout 2.99 / 3.03, slot links 1.28 / 1.22, ticks with
    vision 0.962 / 0.960, slots named 1.24 / 1.17; valid 0.966 / 0.958 and
    0.998 / 0.999; tracking 0.871–0.975 / 0.871–0.968, differing by at
    most 0.015 per channel. Both pass the gate.
  - **Proposed paid run** (needs the user's go-ahead): `e5_speed_check
    --sample-key def228664e801284 --answer-format lines`, one H100.
    - **Cost:** about $0.6 (186 s load plus about 300 s annotating at
      about 43% of JSON's output tokens; JSON's was $0.93); hard stop 45
      min (about $3.3).
    - **Expected:** model load by about 4 min; `BATCH belief` lines with
      `out_mean` about 150–250 (JSON: about 400) and `BATCH footage`
      about 70–110 (JSON: about 240); `truncated` near 0; the run's gate
      passes.
    - **Stop if:** `out_mean` near JSON's (Qwen answering in JSON or
      restating), many truncated answers, no model load by 12 min, or a
      traceback.
    - **It is a stage-2 run in the line format:** stage 2's own sample
      (400 held-out recorded clips and 12 rollouts), the same annotation
      stage, settings and gate; `e5_speed_check` now also prints the
      full-annotation projection (`modal_e5.projection`), from the run's
      measured seconds per tick plus a model load on each of 6 GPUs (the
      JSON speed check's figures give $16.6 there, about $18 with the
      full sample's CPU build). The full annotation's planned 30 s
      windows are not in it (not yet sampled).
    - **Afterwards (free):** `scripts/compare_answer_formats.py` against
      the speed check, with stage 2 for the noise; the same 30 random ticks
      (`review_graphs.py --random 30 --seed 0`, which now draws from rows
      sorted by clip and step, since the runs store rows in different
      orders) rendered from both runs for the user. Only if every check passes does the full annotation use
      the line format.
  - Tests: 243 pass (the venv's numpy had been bumped to 2.2.6, which
    breaks the installed opencv 4.8; restored to 1.26.4, environment only).
- **2026-10-14 (line-format stage-2 run launched; user go-ahead; about $0.6,
  hard stop 45 min ≈ $3.3):** app `ap-nuGWjPQ1947Cnbsl5mcQJ1`, 03:28 UTC,
  `e5_speed_check --sample-key def228664e801284 --answer-format lines` at
  `ed3a0be`. Expected outputs and stop conditions: the entry above.
- **2026-10-14 (line-format stage-2 run result; app `ap-nuGWjPQ1947Cnbsl5mcQJ1`,
  03:28–03:40 UTC, stopped; annotations `1ad598ad8e2d5779`):**
  - **Cost** about $0.81 (Modal's estimate; 175 s load, 432 s annotating)
    plus cents for the coordinator; spend so far about $52.4.
  - **Verdict: REGRESSION; the line format is not adopted, JSON stays.**
    The gate fails (footage follows camera_y 0.807, forward 0.80, attack
    0.836; belief edges lost; footage links lost; ticks with a vision edge
    0.429), and 16 of 19 comparison checks fail
    (`scripts/compare_answer_formats.py`, against the speed check, stage 2
    for the noise). Belief edges per tick 4.19 against 9.46; vision edges
    2.42 against 3.88; footage nodes 2.89 against 3.54.
  - **Why (from the raw answers):**
    - Half the belief answers (1,023 of 2,060) leave out the EDGES line and
      write their edges under NODES, where they are read as nodes and
      dropped.
    - In footage answers Qwen writes whole phrases as command text ("walk
      forward", "turn camera left slow"), which are not heads of the
      vocabulary, so those commands are dropped: "forward" in the record
      but not written on 185 ticks, against 21 with JSON.
    - Footage answers restate the belief nodes (179 output tokens on
      average, against an expected 70–110).
    - An answer cut at the token limit still reads as a graph in this
      format (validity 1.0), where JSON's would be invalid.
  - **Cost even if quality had held:** the run's projection, at its
    measured 0.210 s per tick (JSON 0.251): **$14.05** for the full
    annotation on 6 GPUs, plus about $1.2 for the CPU sample build, about
    **$15.3 against about $17.9 for JSON** (same projection on the JSON
    run's figures): about 15% less, not the 40% expected. Belief calls took
    26% less time, footage calls 10% less; batches last as long as their
    longest answers, so shorter average answers save less.
  - The out-of-memory warning at 03:38 was recovered from by PyTorch's
    allocator; the batch completed.
- **2026-10-14 (cost cuts for stage 3: built as opt-in settings; user go-ahead
  for a B200 test run):**
  - **Where the time goes** (from the line-format run): about 45% writing
    answers, about 55% reading prompts (about 2,050 prompt tokens per call).
    vLLM 0.30 admits up to 1,024 requests at once on an H100 or B200
    (`arg_utils.py`, offline defaults), but each batch held 412, and each
    tick's belief batch waited for its slowest answer before the footage
    batch started.
  - **Built, all off by default** (the stage-2 configuration unchanged):
    - *paired calls* (`annotate_clips(paired=True)`,
      `VllmEngine.footage_and_beliefs`): tick t's footage calls and tick
      t+1's belief calls in one batch. The next belief call needs only the
      memory this tick's belief call already gave. Class: same in
      distribution (only batch composition changes, like the frame-based
      batches);
    - *no bulk measurement* (`measure_bulk=False`): records unaffected;
      saves about 40 s per GPU;
    - *GPU type* (`gpu`, requested with `with_options`; checked against
      `nvidia-smi` before loading, so a run cannot be priced as one GPU and
      run on another). B200 rate $0.001736/s (modal.com/pricing, checked
      2026-10-14).
  - **Checks (free):** the default path's vLLM requests, settings, parsed
    answers and stats are identical before and after (fingerprint on a fake
    vLLM); JSON prompts byte-identical; the annotation's records identical
    to the earlier HEAD run on 29 real stage-2 clips with the deterministic
    fake engine; paired mode gives **identical records** there (every call
    gets the same inputs). Tests: 246 pass.
  - **Test run** (user go-ahead): `e5_speed_check --sample-key
    def228664e801284 --paired --no-measure-bulk --gpu B200`, JSON answers.
    - **Cost:** about $1 (B200 about $6.4/h with the container's CPU and
      memory; about 3 min load plus about 5–7 min annotating); hard stop 45
      min (about $4.8).
    - **Expected:** `LOADED … on NVIDIA B200`; one `BATCH belief 412`, then
      `BATCH paired` lines holding `footage 412` and `belief 412`, with
      `out_mean` near the JSON run's (belief about 410–425, footage about
      215–250) and few truncated; the gate passes.
    - **Stop if:** a different device, no model load by 12 min, a
      traceback, `out_mean` far from JSON's, or many truncated answers.
    - **Afterwards (free):** `scripts/compare_answer_formats.py` with
      `--candidate-format json` against the speed check (stage 2 for the
      noise); the projection on 3, 4 and 6 B200s.
- **2026-10-14 (B200 paired test run launched; user go-ahead; about $1, hard
  stop 45 min ≈ $4.8):** app `ap-r34jueSCqBkV1YKQGjnD6D`, 03:56 UTC, at
  `900efa1`. Expected outputs and stop conditions: the entry above.
  - **Failed at engine start, before annotating** (03:58 UTC, app stopped;
    about $0.2 for about 2 min of B200): on the B200 vLLM chose FlashInfer's
    TRT-LLM attention, which compiles a kernel with `nvcc` on first use, not
    in the image (the same kind of failure as the first H100 launch's
    sampler). The H100 runs used FlashAttention 3, chosen by vLLM. Fix:
    `VllmEngine(attention_backend=...)`, passed only when set, and
    `modal_e5.ATTENTION_BACKENDS = {"B200": "FLASH_ATTN"}`; the H100
    default is built with exactly the same arguments as before (test).
    FlashInfer's Gated DeltaNet prefill ran in the B200's profiling pass
    without compiling. Relaunched with the same command and expectations.
- **2026-10-14 (B200 paired test result; app `ap-ge8eYQUs7a4YS0aWPfRHfe`,
  04:00–04:09 UTC, stopped; annotations `9f388e8728272e58`):**
  - **Cost** about $1.02 (Modal's estimate; 137 s load, 410 s annotating)
    plus about $0.2 for the failed first launch and cents for the
    coordinators; spend so far about $53.7.
  - **Speed:** FlashAttention 4 on the B200; generation 336 s against
    497 s on the H100 (paired batches about 64 s against about 99 s for the
    same tick's two batches on the H100), but `gpu_busy` 0.82 (H100 0.96):
    with the faster GPU, the 4 CPU cores preparing ticks became the wait.
    **0.199 s per tick** (H100 sequential 0.251).
  - **Cost of the full annotation, projected from this run:** $19.23 at the
    measured rate plus $1.57 for six model loads = **$20.80 on 6 B200s**
    (about 30 min), plus about $1.2 of CPU for the full sample: **about
    $22, against about $17.9 on H100s**. A B200 container costs 1.52× an
    H100's per second (with the same CPU and memory), and the run was only
    1.26× faster per tick. **Not cheaper: not adopted.** Paired calls and
    the B200 were changed together, so this run does not say what paired
    calls alone would save on an H100.
  - **Quality:** the gate passes; 18 of 19 comparison checks pass. The one
    outside its bound: vision edges per tick 3.97 against 3.88 (allowed
    3.83–3.93; the two JSON runs differed by 0.01, so the floor of 0.05
    set the bound), i.e. 2% more vision routing. Belief answers valid
    0.951 (JSON 0.966 / 0.958; allowed ≥ 0.946); tracking within 0.02 of
    JSON on every action.
- **2026-10-14 (System 1 dry run, part 1: data contract on stage 2; free):**
  - **Built:** `graphs/tensors.py` (annotation rows → assembled System 1
    graphs packed as flat arrays with offsets; one table of distinct texts
    for the encoder; `step_ticks`: each decision step's held graph, an
    invalid answer holding the clip's previous valid graph as evaluation
    does) and `graphs/batch.py` (a batch of steps → one disjoint graph with
    global indices, as PyTorch Geometric takes; vision links expanded to
    patch → node edges on the GPU). Tests: `tests/test_graph_tensors.py`.
  - **Checked against the extraction's own labels** (the 12 shards'
    `labels.npz`, downloaded, 0.4 MB each): all 400 recorded stage-2
    clips are in the extraction, none is a validation clip, and each
    clip's ticks are exactly its steps 0, 5, … below its step count (22
    or 24). 9,596 decision steps map to a graph; 35 (0.4%) have none, the
    clip's first answer being invalid.
  - **Sizes:** 2,060 ticks → 20,331 nodes (9.9 per tick), 18,293 edges
    among them, 7,721 vision links, 12,053 action links (5,951 of them the
    readout fallback, 4,080 command heads, 2,000 Qwen's own), 2,552 slot
    links; 2,044 distinct texts to embed. A batch of 64 windows × 16 steps
    collates in 0.056 s (10,076 nodes; 2.15 M patch → node edges, built on
    the GPU).
  - **Quality notes:** 598 nodes (3%) have the type "slot" although the
    prompt says a slot is never a node; kept as written (soft schema).
  - **Correction:** the extraction holds **1,371 validation clips** (of
    11,534), not about 650: annotating them adds about 6,900 ticks, about
    $2.4 at the H100 rate.
  - **Not yet done:** the text encoder over the table, and the overfit of
    one batch with the real DINOv3 features, which needs System 1's graph
    module (plan step 5) and a small Modal job (features stay on the
    volume).

- **2026-10-14 (30 s window stage: built by a subagent, tested offline;
  nothing launched; free):**
  - **Built:** `configs/windows.py` (`WindowConfig`, the default mix),
    `stages/window_select.py` (strata and filling, pure),
    `stages/windows.py` (cutting, storage, `clips.json`, summary, gate),
    `modal_app.windows` (CPU, cached by key, resumable) and
    `modal_app.window_data` (one launch: windows → pack → DINOv3 extract
    on 2 A100 shards → camera labels), `modal_s2.window_data_keys()` (the
    windows', packs' and extractions' keys, shaped like `data_keys()`).
    The base and kill-supplement keys are unchanged (recomputed before and
    after: identical; the gate's DINOv3 key still matches).
  - **Default mix (agent's choice, awaiting the user):** 300 windows:
    sheep kills 40, crafting tables 40 (the two evaluation tasks), tool
    chains 100 (wooden, stone, iron, diamond pickaxe; furnace), smelting
    60 (iron and gold ingots, charcoal, glass, stone, four cooked meats;
    GameWAM counts furnace output as `craft_item`), long mining 60
    (obsidian; diamond, iron, gold ore). Each of these events has 290–326
    GameWAM clips. On the real index (200,000 clips, 5 splits), eligible
    clips (event at raw frame ≥ 591, so a full window is possible) give
    quotas of 35/5, 35/5, 85/15, 53/7, 53/7 (training/validation): **39
    validation windows (13%)**, from 245–2,287 training and 35–300
    validation candidates per group. With every segment served, the
    windows would come from 7xx 151, 10xx 85, 8xx 30, 6xx 28, 9xx 6.
  - **Split separation:** a window keeps its source clip's
    `raw_file_name`, so its player, so `gamewam.is_validation` gives it the
    same side. Selection is stratified by that side; before `clips.json`
    is written, every row is checked against its stratum's and its source
    player's side, against GameWAM's split names and ids, and for a second
    window from the same segment; the stage fails rather than write a
    wrong row (a test flips a row's side and sees the stage refuse). Ids
    are `<split>-w30-<episode>` under `vpt_event/<split>-w30/`, never one
    of GameWAM's splits (tested over all five splits).
  - **Order and determinism:** each group and side has its own generator
    (`random.Random("<seed>/<group>/<side>")`), so a new group changes no
    other order; clips are tried in rank order, failures replaced in later
    waves, one window per raw segment claimed in a fixed order, results
    collected in submission order, not completion order.
  - **Assets on Modal:** `Image.add_local_python_source` ships only `.py`
    files by default (`ignore=NON_PYTHON_FILES`, i.e. everything but
    `**/*.py`; modal 1.6.1, `modal/_image.py`,
    `modal/file_pattern_matcher.py`). `modal_app.package_ignore` now also
    ships every file under an `assets/` directory, for `image` and
    `sim_image`; a test lists the files with Modal's own mount code and
    finds exactly the two asset files added. `modal_e5.vllm_image` still
    uses the default (it does not cut windows). The asset digest is part of
    the window stage's cache key, since keys hash only `.py` files.
  - **The cutter on the other splits** (`scripts/check_vpt_windows.py`
    now takes `--split`): 12 more clips, 3 each from 6xx, 8xx, 9xx and 10xx
    (gold and iron ore, ingots, cooked mutton, charcoal, furnace, glass,
    crafting table, stone pickaxe): **all pass** (actions, state and
    validity exactly equal; extract decoding equal; frames aligned, mean
    difference 1.5–2.4 against 2.7–15 one frame off). 40 more segments
    from the five splits answered HEAD for video and actions (none
    missing). Per window: 9–97 s (median 58 s), 9–36 MB downloaded,
    MP4 0.7–13.5 MB (median 6.4 MB).
  - **Cost estimate** (not launched; needs the user's go-ahead):
    - cutting, 4-core CPU at about $0.25/h, 8 windows at once, about 330
      attempts at 58–98 s: 0.7–2.2 h, **about $0.15–0.55** (timeout 3 h:
      at most $0.76); about 11 GB downloaded (ingress not billed), about
      2 GB of windows and 2 GB of packs on the Volume (free tier);
    - packing (16 packs) about $0.02; DINOv3 extraction of about 45,000
      steps (a third of the kill supplement's 140,000, which cost $1.34 on
      4 A100 shards with about 150 s fixed per shard) on 2 shards: **about
      $0.5**; camera labels about $0.01;
    - the non-preemptible coordinator about $0.06/h while it waits: up to
      $0.2;
    - **total about $0.8–1.5.** Stage 3 would then annotate about 9,000
      more ticks (300 windows × 30 s), about $3 at the H100 rate.
  - **Expected outputs** (check the record against these): about 300
    windows, about 39 validation; 404s about 0–15% of attempts (the record
    lists them); mismatches 0 (the 29 checked clips all reproduced);
    median length 600; MP4s mostly 1–14 MB. **Gate before packing**
    (`windows.gate`, fixed now, awaiting review): ≥ 90% of the windows
    asked for, ≥ 1 validation window, mismatches ≤ 2% of attempts, median
    length ≥ 540 frames.
  - **Awaiting the user:** the mix, counts and seed, the proportional
    split of counts, the frame-591 floor, one window per segment, the
    gate's levels, and the windows' pack and shard counts (e5-spec.md,
    "Agent choices awaiting review").
  - **Not built here:** stage 3's sample of the windows and validation
    clips (the orchestrator's).
- **2026-10-14 (System 1 dry run, part 2: the arms built; local known-answer check; free):**
  - **Built:** `qwen_fusion.py` (arms A `qwen_dense`, B `qwen_transformer`,
    C `qwen_gcn`; Qwen nodes from frozen text and type vectors, edge types
    as edge features, patches as sources only, the action node's output as
    the step vector), wired into `Policy` (no task token for E5) and the
    train stage (`add_graphs`: each step's held graph; only annotated clips
    train and validate; `load(only=...)`: memory-mapped subset loading);
    `text_embedding.py` (the Qwen3-Embedding recipe shared with E4's
    instruction table: reproduces its stored vectors within 4e-5);
    `stages/overfit.py` and Modal entries `e5_graphs` and `e5_overfit` (not
    launched). E1–E4 paths unchanged (their tests pass). Arm details are
    the agent's choices, awaiting review.
  - **Known-answer check on stage 2's real graphs and real button labels,
    image features blanked** (CPU; 4 windows × 8 steps, 8 button classes,
    120 steps, d_model 64): only Qwen's graphs tell the windows apart.
    | Arm | button loss start → end | accuracy |
    |---|---|---|
    | A (dense) | 8.93 → 0.66 | 0.69 |
    | B (graph transformer) | 8.83 → 0.42 | 0.81 |
    | C (mean convolution) | 9.08 → 0.46 | 0.78 |
    | B with every graph removed (control) | 8.81 → 1.29 | 0.45 |
    The graphs carry what the batch needs to be fit, and the control,
    left with step positions only, cannot fit it. (A preliminary check at a
    toy scale; not a comparison of the arms.)
  - **Inefficiency noted (user asked):** two full-size CPU checks were
    first run at once on the container's 4 cores, each slowing the other;
    stopped, and rerun alone at a smaller scale.
- **2026-10-14 (launches, user go-ahead: dry run about $0.65; window data about $0.8–1.5):**
  - **`e5_graphs --annotation-keys dc53f78a9c49fbdc`** (the JSON speed check
    of stage 2's sample; L4, 30 min limit). Expected: 2,060 ticks, 412
    clips, about 2,044 texts, about 20,300 nodes (as the local build);
    a few minutes.
  - **`e5_overfit --graphs-key <that key>`** (A100, 40 min limit, 300
    steps, 16 windows, each arm). Expected: 400 clips loaded in under 5
    min; for every arm the loss (button + camera, about 14 at the start)
    falls steadily, to well under half by step 300. Stop if: a traceback,
    an out-of-memory error, a NaN loss, or no load by 15 min.
  - **`window_data`** (coordinator; windows on CPU with a 3 h limit, then
    pack, 2-shard A100 extraction and labels). Expected: at least 270 of
    300 windows cut (the gate), median length ≥ 540 frames, at least one
    validation window; then pack, extract and labels complete. Stop if: a
    traceback, or the cutting rate implies more than the 3 h limit.
- **2026-10-14 (System 1 dry run on Modal: passed; about $0.51):**
  - **`e5_graphs`** (app `ap-CV3iXqhfWPngSqgHx1vxsW`, L4, 30 s, about
    $0.01): graph table `d30b2647d5c94caa` from `dc53f78a9c49fbdc`: 2,060
    ticks, 412 clips, 2,044 texts, 20,331 nodes, exactly as built locally.
  - **`e5_overfit`** (app `ap-QLsjJCKrP34kT9TfQhiCLJ`, A100, about 9 min,
    about $0.50): the 400 recorded clips' feature rows loaded in 132 s
    (memory-mapped subset); one fixed batch of 16 windows × 16 steps, 300
    optimiser steps, the train stage's own data path, real DINOv3 features:
    | Arm | loss start → step 300 | 300 steps |
    |---|---|---|
    | A `qwen_dense` | 14.53 → 1.04 (button 0.45, camera 0.59) | 161 s |
    | B `qwen_transformer` | 14.49 → 0.95 (button 0.44, camera 0.51) | 116 s |
    | C `qwen_gcn` | 14.32 → 0.94 (button 0.43, camera 0.50) | 62 s |
    Every arm falls steadily (expected: well under half by step 300). No
    field the trainer needs is missing from the annotation records.
  - **Training time, re-estimated from these timings** (A100, forward and
    backward of 16 windows): A 0.54 s, B 0.39 s, C 0.21 s per 16 windows,
    i.e. about 2.1, 1.5 and 0.8 s per optimiser step of 64 windows; at
    about 160 steps per epoch (about 10,000 annotated training clips and
    windows), about 5.7, 4.1 and 2.2 min per epoch before validation,
    against E4's T3 about 3 min on the A100 (177 s). Arm A is the slowest:
    its attention runs over all 577 + nodes tokens of every step.
- **2026-10-14 (window data done; app `ap-YG20jcWSSHpsiL93MNkePh`; about $0.6):**
  - **Windows** `ec34a92d…` (CPU, 571 s, about $0.07; preempted once and
    resumed without redoing windows): **300 of 300 cut**, none skipped,
    median 600 frames; 261 training and 39 validation windows; events
    craft_item 200, mine_block 60, kill_entity 40. **Pack** `6655c190…`
    (about $0.01), **extract** `5f1cae0f…` (2 A100 shards, 44,905 decision
    steps, about $0.51), **labels** `482fcec5…` (about $0.002).
  - **Split checked independently** (from the stored `clips.json`, not the
    stage's own check): each window's side recomputed from its player's
    hash agrees on all 300; no player has windows on both sides; the
    extraction's `is_val` flags equal `clips.json`'s.
  - **For stage 3:** the windows add 44,905 steps, about 9,000 System 2
    ticks: about $2.8 of annotation at the H100 rate.
  - **Spend so far: about $54.8.**
- **2026-10-14 (stage 3 built; free; awaiting the go-ahead):**
  - **What it does** (`uv run modal run --detach src/mcgnn/modal_e5.py::e5_stage3`):
    1. **Gate:** re-reads stage 2's run (`af9d7fc6ae1a2c18`) and its rerun at
       stage 3's batch sizes (`dc53f78a9c49fbdc`) with the current parser;
       stops unless both pass `graph_gate` (checked locally: both pass).
    2. **Sample:** 16 CPU containers (`e5_sample_part`); each reads its
       packs once and keeps every clip, training and validation, of the
       base extraction, the kill supplement and the windows; each clip is
       decoded and checked against its stored labels as in stages 1–2.
       Resumable per clip. Pack p's clips are in extract shard p mod
       n_shards: checked on one pack of each source.
    3. **Annotation:** 8 H100s (`e5_annotate`, JSON, instruct, sequential
       calls: the configuration that passed stage 2, unchanged); 7 share the
       11,534 clips (about 8,240 ticks each), the 8th takes the 300 windows
       in one chunk (50,000 frames, a 64 GB container) so they run in full
       batches. Records are written per chunk and a stopped shard resumes
       from its finished chunks.
    4. **Graph table and text vectors** (`e5_graphs`) over all 8 runs.
  - **Checks (free):** the default annotation path gives records identical
    to the earlier HEAD run on 29 real clips (deterministic fake engine);
    tests for full-sample parts, merge and resume without decoding; shard
    assignment; chunk resume. Tests: 277 pass, plus the slow E5 training
    test.
  - **Quote:**
    - sample: about 5.2 CPU-hours, about **$1.7** (stage 2's 1.45 s per
      clip; windows about 6× a clip);
    - annotation: 7 shards × about 37 min (8,240 ticks × 0.251 s plus the
      model load) and the window shard about 50 min: about 5.2 H100-hours,
      about **$23**;
    - graph table: about **$0.05**; coordinator: cents;
    - **total about $25**, wall time about 1.5 h. **Hard stops:** each
      annotation shard 60 min, each sample part 60 min, the coordinator 3
      h: at most about $41.
  - **Expected outputs:** two `GATE … passed` lines; 16 `PART` lines with
    about 740 clips each, 0 reused on a first run; `SAMPLE` with 11,834
    clips (1,371 + 39 validation), about 66,600 ticks; each annotation
    shard's `BATCH` lines with `out_mean` about 410–425 (belief) and
    215–250 (footage) and few truncated, as in the speed check; 8 `SHARD`
    lines with `seconds_per_tick` about 0.25 (the window shard possibly
    higher); `STAGE3` with the graph table key.
  - **Stop if:** a gate fails (the coordinator stops itself), a traceback, a
    shard's answers far from the speed check's lengths, many truncated, or
    a shard's rate implying more than its 60 min.
- **2026-10-14 (stage 3 launched; user go-ahead; about $25, at most about $41):**
  app `ap-QD5dm5ll153cIBv0YQOxYq`, 16:57 UTC, at `7273534`. **Gate passed**
  on both stage-2 runs re-read with the current parser (`af9d7fc6ae1a2c18`:
  belief valid 0.958; `dc53f78a9c49fbdc`: 0.966; every level within bound).
- **2026-10-14 (stage 3 done; app `ap-QD5dm5ll153cIBv0YQOxYq`, 16:57–18:07 UTC, stopped):**
  - **Cost about $27.8** (Modal's estimates: sample parts $1.59, 8
    annotation shards $26.25, graph table $0.02, coordinator cents), **over
    the $25 quote by about 11%**. Spend so far **about $82.6** of the $135
    cap.
  - **Why over:** the clip shards ran at 0.29–0.32 s per tick with the GPU
    busy only 71–76% (the speed check: 0.251 s, 96%): with 500-clip
    batches, the 4 CPU cores preparing each tick's images (decoding the
    clips' compressed frames from the Volume, letterings and close-ups)
    could not keep up. The window shard ran at 0.266 s, busy 86%. A mid-run
    projection of about $22 from batch times alone was wrong for the same
    reason. More CPU per annotation container would have cut about a
    quarter of the GPU time (for any rerun).
  - **Outputs:** sample `67947f7d80beb811` (11,834 clips, 1,410 validation,
    321,623 steps, 66,653 ticks); annotations `19ebf20b4c5317be`,
    `d75a271e0618afa1`, `b3df3d38b595828d`, `96e9ee18a775a3b1`,
    `df7da10e271ff6b3`, `0be71ae325aae6e9`, `8ab2f14431849161` (clips) and
    `0fc0c270ea9054b4` (windows); graph table `d0ad0ece0b1d4f53` (66,653
    ticks, 647,903 nodes, 15,022 texts embedded). No shard needed a resume;
    one sample part was preempted and resumed.
  - **Quality, every tick re-read and scored with stage 2's gate:**
    | Part | ticks | gate | belief valid | footage valid | tracking (7 channels) | vision ticks |
    |---|---|---|---|---|---|---|
    | all | 66,653 | **passed** | 0.954 | 0.998 | 0.856–0.975 | 0.967 |
    | training clips | 50,815 | **passed** | 0.956 | 0.998 | 0.855–0.976 | 0.966 |
    | validation clips | 6,855 | "use" 0.821 < 0.85 | 0.960 | 0.998 | 0.821–0.972 | 0.966 |
    | windows | 8,983 | belief valid 0.937 < 0.95 | 0.937 | 0.998 | 0.895–0.976 | 0.971 |
    The gate's levels were set for a whole sample; the subsets are
    reported, not gated. Validation's lower "use" (right-click) score is
    on 6,855 ticks of other players. The windows' invalid belief answers
    stay at about 6% at every point of the window (not growing with the
    memory), all "not one JSON object": in the one inspected, Qwen wrote
    the whole graph and stopped before the memory and the closing brace.
    Their raw answers are stored, so a more tolerant reader could recover
    those graphs later, free (not done; the invalid ticks hold the
    previous graph in training, as at evaluation).
  - Graph sizes per tick: 6.15 belief nodes, 9.07 edges, 3.57 footage
    nodes, 3.59 vision links (stage 2: 6.33, 9.46, 3.54, 3.88).
- **2026-10-14 (System 1 training built; quote; awaiting the go-ahead):**
  - **Launch:** `modal_e5.e5_train --arms <list>` trains each arm on one
    H100 with E4's T3 recipe (12 epochs, warmup 100, joint camera head,
    seed 0), Qwen's graph table `d0ad0ece0b1d4f53`, the base, supplement
    and window extractions, zombie clips held out of training and
    validation (`TrainConfig.exclude_events`), no task token. Cached by key
    (`modal_app.train`, the graph table in the upstream); resumes from its
    last epoch if stopped. 240 GB containers: all features (about 190 GB)
    are held in memory; Modal publishes no maximum and refuses an
    over-limit request at creation (free).
  - **Modal's usage limit** (user's dashboard: $85.34 of $92.50; "next
    payment at $10 in charges — your limit auto-raises after"): Modal's
    budget docs say a spend limit stops workloads that would add
    out-of-pocket charges, and do not say whether running jobs stop at the
    usage limit. The $10 payment falls at $90 of usage, below the limit.
    Procedure: run arm C (the cheapest) first, check on the dashboard that
    the limit rose, then A and B.
  - **Quote** (H100 with 8 cores and 240 GB: about $6.25/h; epoch times
    scaled from E4's T3 on the H100, 94 s training plus 17 s validation,
    by the arms' measured cost against E4's on the A100 in the dry run: C
    about 0.75×, B about 1.4×, A about 1.9×; plus about 8 min loading):
    **C about 31 min, $3.2; B about 40 min, $4.2; A about 52 min, $5.4;
    about $12.8 for the three.** Hard stop: 2 h per run (about $12.5 at
    most each, about $37 for the three); a stopped run resumes if relaunched.
  - **Expected:** `EPOCH` lines with the validation loss falling over the
    first epochs (E4's T3 reached about 6.2); `n_held_out` = every zombie
    clip (about 305 training plus their validation clips); no out-of-memory.
- **2026-10-14 (arm C training launched; user go-ahead; about $3.2, at most
  about $12.5):** app `ap-uFEzfbOflLougIW5e3sRic`, 18:35 UTC, at `9ec0bb3`,
  `e5_train --arms qwen_gcn`. Next: the user checks the usage limit rose
  past the $10 payment before A and B.

- **2026-10-14 (arm C trained; app `ap-uFEzfbOflLougIW5e3sRic`, about $2.76):**
  - Checkpoint key `de276ca181eb481e…` (`qwen_gcn`, seed 0, E4's T3
    recipe, graph table `d0ad0ece0b1d4f53`).
  - Data: 10,119 training and 1,390 validation clips. 325 zombie clips are
    held out of both, which meets the expected "about 305 training plus
    their validation clips".
  - Time: load 192 s, then 12 epochs of about 80 s training plus 17 s
    validation; 1,382 s in all. Recorded cost $2.76, against $3.2 quoted.
  - Validation loss by epoch: 6.63, 6.33, 6.11, 5.95, 5.89, 5.85, 5.77,
    5.76, 5.75, 5.74, 5.72, 5.72 (best at the last). Training loss reached
    5.19. No NaNs, no out-of-memory.
  - **These losses are not evidence about the arm.** Validation graphs
    carry the footage commands, written by Qwen with the next second's
    footage and the game's record of keys and mouse. They are hindsight,
    like E4 T's instructions, and leak the answer. The losses show only
    that training is healthy. They are not comparable with E4's 6.02.
    Evidence comes from closed-loop rollouts (`e5-evaluation.md`).
  - Usage: the dashboard showed $85.34 before launch, so about $88.1 now.
    That is still below the $90 point where the $10 payment should raise
    the limit; arm C alone did not reach it.
- **2026-10-14 (evaluation service built and checked free; quote; awaiting the
  go-ahead):** the user asked to see arm C's evaluation before training A
  and B. Built on the agent's design (e5-evaluation.md; its choices await
  the user, e5-spec.md "Evaluation").
  - **Free checks, all passed:**
    - stage 2's answers replayed on 29 clips give training's graphs exactly
      (145 ticks, 696 windows; planted faults are caught);
    - live text vectors match stage 3's (cosine ≥ 0.9999999);
    - the agent's graph input equals training's at every step;
    - the coordinator with fake workers batches overlapping slots' ticks.
  - **Untested until a paid run:**
    - the simulator's `isGuiOpen` as each frame's menu state;
    - finding Qwen's function by its ID from the evaluation script's
      subprocess (checked first, before any episode);
    - Qwen's latency per tick on 8 slots.
  - **Smoke run (proposed first):** `e5_evaluate --arm qwen_gcn --trials 1
    --workers 3 --videos 1 --minutes 30`, one trial each of sheep,
    crafting table and zombie. **About $1–1.5** (Qwen's H100 container
    about $4.4/h for about 12 min including the model load; the L4
    container about $1.9/h). Hard stop 30 min (at most about $3.2).
  - **Expected first outputs (smoke):**
    - Qwen's container loads (LOADED, about 1–3 min); the code fingerprints
      match;
    - each trial's `graphs.jsonl` has a tick at steps 0, 5, …;
    - belief answers valid on about 95% or more of ticks;
    - choose answers valid, with commands that change with the scene (not
      one phrase every tick);
    - a task node in the graphs;
    - memories that follow the episode;
    - the crafting trial's ticks report a menu (its inventory opens at
      reset) with lettered slots;
    - about 5–12 s per tick;
    - no errors or retries.
    - Success counts at one trial each are not evidence either way.
  - **Full arm C evaluation (after the smoke run passes):** 30 trials each
    of the three tasks.
    - 8 workers (E4's proven configuration): about 60–75 min, **about
      $6.5–8**.
    - 16 workers on a 32-core container (untested here): about 35–45 min,
      about $4.5–5.5.
    - The smoke run's measured tick time replaces these estimates before
      launch.
- **2026-10-14 (E5 evaluation smoke run launched; user go-ahead; about
  $1–1.5, at most about $3.2):** 19:43 UTC at `04187ed`, `e5_evaluate
  --arm qwen_gcn --trials 1 --workers 3 --videos 1 --minutes 30`. Expected
  outputs are in the entry above.
- **2026-10-14 (E5 evaluation smoke run result; app
  `ap-Z6Zwvh827O5o5fJS5CWyns`, about $1.02 recorded):** key `5682dfdd…`,
  arm C, one trial per task, 3 workers.
  - **Plumbing, against the expected outputs: all met.**
    - Qwen loaded in 152 s; the evaluation script found its container by ID
      and the code fingerprints matched.
    - A tick every 5 steps in every trial; the slots were batched together
      (belief batches of 3).
    - Belief answers valid 40 of 41; choose answers valid 40 of 41 (one cut
      off at 1,000 tokens, its graph too long).
    - A task node on 40 of 41 ticks.
    - The crafting trial reports a menu on all 20 ticks with 45–46 slots
      lettered: the simulator's `isGuiOpen` arrives.
    - Ticks took about 5–7 s at batch 3 (belief about 3 s, choose 2–4 s).
    - No errors or retries. Starting inventories as specified (diamond
      sword; 24 oak planks).
    - 10 strings were new to training's text table.
  - **Outcomes (one trial each, not evidence):**
    - Zombie (held out) killed at tick 106: the agent turned, approached
      and hit (video).
    - Sheep not killed by 300.
    - Crafting table not made by 400: planks were placed in the grid, but
      the table was not taken.
  - **Behaviour to watch (expected output not met on sheep):** the choose
    call picked "attack" on 14 of 15 sheep ticks. The sheep stood on a
    ledge 2–3 blocks up (video). Qwen never chose to walk or jump toward it,
    and its memory stalled ("still alive, I have not swung yet").
    - This is the stage-1 pattern ("attack" nearly every second) that the
      history wording was meant to curb.
    - On the zombie, "attack" was right (it was close).
    - On crafting, mostly "click" with one cursor move.
    - Tick 0 of the sheep trial named a "stone sword in slot I" (it was a
      diamond sword in A); corrected from tick 5.
    - These are System 2's choices, the same for every arm.
  - **Cost:** 509 s; Qwen's container 488 s, about $0.74; the evaluation
    container about $0.27. Spend about $89.1 by the dashboard's reckoning.
- **2026-10-14 (second smoke run: reach guidance and 30 s episodes; user's
  request):**
  - **Changes.**
    - The choose call is told to get close enough before attacking or
      using something, and that a failed attempt means it was too far
      (`prompts.CHOOSE_REACH`; choose call only).
    - Episodes get 600 game ticks (30 s); success within each task's
      published cap (sheep and zombie 300, crafting 400) is still reported
      from the same trials.
  - **Same worlds and seeds** as the first smoke run, so the two compare
    trial by trial. Within the published caps the prompt is the only
    change; beyond them, the longer budget adds.
  - **About $1.2–1.6** (episodes up to 30 Qwen ticks); hard stop 30 min.
  - **Expected:**
    - plumbing as before;
    - on sheep, the choose call moves toward the sheep (walk, jump) before
      or between attacks, instead of "attack" on nearly every tick;
    - on crafting, the trial can reach taking the table out;
    - the zombie trial still approaches and hits.
- **2026-10-14 (second smoke run result; about $1.20 recorded):** key
  `79b3c1b8…`, 613 s; Qwen's container about $0.87. Same worlds as the
  first run.
  - **Outcomes (one trial each):**
    - zombie killed at tick 107 (106 before);
    - sheep not killed by 600 ticks (none by 300);
    - crafting table not made by 600 (none by 400).
  - **The reach guidance did not change Qwen's sheep choices:** "attack" on
    29 of 30 ticks (14 of 15 before). Its beliefs place the sheep "in
    center view", ready to swing, so Qwen judges it within reach. The
    guidance is followed in letter; the distance judgement is what fails.
    - In the video the agent does leave the ledge and follows the sheep
      down the hill (steps 300–600) and comes close (a hit at about 450),
      but it does not kill it.
    - System 1's forward share rose at those moments with no "walk" from
      Qwen.
  - **Crafting differed from run 1:**
    - Qwen's choose answers now vary (cursor moves, clicks, hotbar
      selections, and once it closed and reopened the inventory).
    - The planks never reached the grid this time (run 1 placed them).
    - The choose prompt changed, so Qwen's answers, and the trajectory,
      differ from run 1's; run 1's near success was one trajectory.
  - **Validity:** belief 66 of 66, choose 66 of 66; no answer cut off; no
    errors.
  - **Usage:** about $90.3 by the dashboard's reckoning, past the $90 point
    where the $10 payment should raise the limit.
- **2026-10-14 (stronger reach wording; each trial in its own world; built,
  free, not run):** the user's two changes after the second smoke run.
  - **Reach:** the choose call is now told to get even closer than seems
    close enough (choose call only; about the same length).
  - **Worlds:** previously all 30 trials of a task started on the same
    terrain. Every trial launches a fresh game with the task's fixed world
    seed, as JARVIS-VLA's released evaluator does, so MineStudio's
    fast-reset teleport (only on a second reset of one game) never runs;
    the trials differed only in the mob's offset (x ±2, z 3–10 blocks) and
    the sampling.
    - Now each trial has its own world seed, the same for every arm (paired
      comparisons hold).
    - No extra time or cost expected: a fresh game is launched per trial
      either way. The plains-spawn search may vary per world; to be
      measured.
    - E4-min's 16/30 was on the fixed world; comparing with it needs E4-min
      re-run on these worlds (sheep, 30 trials, about $0.9 at the earlier
      rate).
  - 318 tests pass.
- **2026-10-14 (third smoke run launched; user go-ahead):** 20:47 UTC at
  `6c27dc6`.
  - Command: `e5_evaluate --arm qwen_gcn --trials 1 --workers 3 --videos 1
    --minutes 20 --max-steps 600`. The new reach wording; each trial in its
    own world.
  - About $1.2–1.6. The hard stop is lowered to 20 min (at most about
    $2.1), since the workspace's usage limit is $92.50 (user) and usage
    was about $90.3.
  - **Expected:**
    - plumbing as before;
    - the three games launch in their new worlds (launch time compared with
      the fixed worlds' 70–100 s);
    - on sheep, "walk" or "jump" chosen before or between attacks, not
      "attack" on nearly every tick.
- **2026-10-14 (third smoke run result; about $1.14 recorded):** key
  `ef05346e…`, 575 s. New wording ("get even closer than seems close
  enough"); each trial in its own world (new worlds, so no trial-by-trial
  comparison with runs 1–2).
  - **Varied worlds work:** all three launched and ran; trial times (zombie
    178 s, sheep 388 s, crafting 399 s) are in line with the fixed world's,
    so there is no visible launch cost.
  - **Outcomes (one trial each):**
    - zombie killed at tick 173 (within the published 300);
    - sheep not killed by 600;
    - crafting table not made by 600.
  - **Qwen's choices now include moving closer:**
    - on zombie, "walk forward" on 4 of 9 ticks, between attacks (run 2: 1
      of 6);
    - on sheep, "walk forward" with or before attack on the first 3 ticks
      and 3 later ticks (run 2: 1 of 30).
  - **Sheep video:** the agent walked up to the sheep and hit it repeatedly
    (it flashes red at steps 40–65, the first hits in any smoke run). The
    sheep fled to the right at about step 70. The agent did not follow:
    Qwen kept "attack" ("has been hit, continue hitting"), and System 1 dug
    into the dirt wall in front for the rest of the episode.
    - Several hits without a kill (a sheep has 8 health; a full diamond-sword
      hit does 7) suggests attacks landing with the attack cooldown not
      recharged (attack held every tick). Not verified.
  - **Crafting:** the planks were not placed. Qwen's memory named an "iron
    ingot in slot S" that the inventory did not hold (a misread).
  - **Validity:** belief 67 of 69, choose 69 of 69; no errors.
  - **Usage:** about $91.4 against the $92.50 limit (user).
- **2026-10-14 (ablation smoke run, no command history; user go-ahead):** the
  choose call without its earlier choices or the history paragraph
  (`--history-ticks 0`); everything else as the third run, on the same
  worlds, so the two compare trial by trial.
  - About $1.1–1.5; hard stop 20 min.
  - Usage was about $91.4 against the $92.50 limit. The user's
    instruction: launch, and if Modal stops the job, report its error.
    Results and videos are committed to the Volume every 2 min, so a
    stopped run keeps what it finished.
  - **Expected:**
    - plumbing as before;
    - the choose calls show no history;
    - whether "attack" still repeats tick after tick without the history,
      and whether the agent follows a fleeing sheep.
- **2026-10-14 (ablation smoke run result: no command history; about $1.03
  recorded):** key `4aa59aa5…`, 515 s. Same worlds and seeds as the third
  run; the only change is the choose call's history (and its paragraph).
  Not stopped by the usage limit.
  - **Outcomes (one trial each):**

    | Task | Third run (history) | Ablation (no history) |
    |---|---|---|
    | sheep | no kill by 600 | killed at tick 72 |
    | zombie | killed at 173 | killed at 137 |
    | crafting | not made by 600 | not made by 600 |

  - **Choices:**
    - Sheep: turn and walk, walk and attack, attack, attack, then dead.
      The third run began almost the same (walk on its first 3 ticks), but
      there the sheep fled after the hits and the agent dug into a wall.
    - Zombie: "walk forward; attack" on 3 of 7 ticks.
    - Crafting: varied (hotbar selections, cursor moves, clicks, opening
      the inventory).
  - **Belief validity on crafting fell** to 22 of 30 (third run 28 of 30),
    though the belief prompt does not depend on the history. The
    trajectories, so the frames Qwen saw, differ between runs. One trial;
    watch it in the full run.
  - **Reading:** one trial per task. Removing the history changes every
    choose prompt, so Qwen's answers and the trajectory differ from the
    first tick, and a sheep kill in one world cannot be credited to the
    ablation. A 30-trial run of each setting on the same worlds is the
    comparison that can.
  - **Usage:** about $92.4 by the recorded estimates, at the $92.50 limit.
- **2026-10-14 (arm B training launched; the user's request: train B, then
  the full evaluation of B without command history):** 21:25 UTC at
  `599a008`, `e5_train --arms qwen_transformer`. About $3.5–4.2 (quoted
  $4.2; arm C came in under its quote); hard stop 2 h.
  - Usage was about $92.4 against the $92.50 limit. If Modal stops the run,
    it resumes from its last epoch when relaunched.
  - **Expected:** as arm C (status entry "arm C trained"):
    - validation loss falling over the first epochs from about 6.6;
    - 325 zombie clips held out;
    - no out-of-memory;
    - epochs somewhat longer than C's (about 1.4× in the dry run).
- **2026-10-14 (arm B's full evaluation: user go-ahead, launched
  automatically when B's training prints TRAINED):**
  - Command: `e5_evaluate --arm qwen_transformer --train-key <B's key>
    --trials 30 --workers 8 --videos 6 --minutes 150 --max-steps 600
    --history-ticks 0`.
  - Settings: each trial in its own world; no command history; 600-tick
    episodes, with successes within the published caps reported from the
    same trials.
  - About 75 min, **about $6.5–9**; hard stop 2.5 h.
  - **Expected:**
    - plumbing as in the smoke runs (Qwen loads; ticks every 5 steps,
      batched across up to 8 slots; belief validity about 0.9 or more;
      choose validity near 1);
    - about 8–12 s per tick at batch 8;
    - no errors or retries.
- **2026-10-14 (arm B trained; about $3.51):** checkpoint key `78ee3723…`
  (`qwen_transformer`, seed 0, the same recipe, data and graph table as C).
  - Data: 10,119 training clips, 1,390 validation; 325 zombie clips held
    out.
  - Time: load 95 s; training 1,915 s (about 160 s per epoch, 1.4× C's).
  - Validation loss by epoch: 6.60, 6.25, 6.11, 5.99, 5.91, 5.82, 5.77,
    5.76, 5.73, 5.71, 5.69, 5.70 (best 5.690 at epoch 10; C's best 5.722).
    Leaky, like C's: these show healthy training, not which arm is better.
  - Not stopped at the usage limit.
  - The evaluation launched automatically at 21:59 UTC (app
    `ap-gfb1ZnFbhNDrjo4zRHrjFs`).
- **2026-10-14 (arm B's evaluation crashed after 20 min; my defect; fixed,
  not yet relaunched):** app `ap-gfb1ZnFbhNDrjo4zRHrjFs`, 21:59–22:19 UTC.
  About $2.1 spent (Qwen's container and the L4 for about 20 min); no
  record written, so nothing cached.
  - **Cause:** one episode's first tick had an invalid belief and an empty
    choice, so its graph table held no texts. `TextVectors` then stacked an
    empty list (`ValueError: need at least one array to stack`) inside the
    shared agent. The coordinator's retry covers a worker's crash, not the
    agent's, so the whole evaluation stopped. Training handles a step with
    no graph; only this lookup did not. The smoke runs (about 200 ticks)
    never produced an empty first tick.
  - **Fix:** no texts gives an empty `(0, 1024)` array, and the step gets
    the graph-less input training gives such steps. A test reproduces the
    crash without the fix and passes with it.
  - **Safeguard:** a defect while storing one episode's tick now keeps that
    tick as invalid answers, with the error in its row (`"error"`), printed
    as `TICK ERROR` and counted in the summary (`system2_tick_errors`),
    instead of ending every slot's episode. Tested.
  - Checks: 321 tests pass; the graph equivalence on 29 stage-2 clips still
    shows 0 differences.
  - **Before the crash:** 13 of 90 trials finished (zombie 3 of 5, sheep 2
    of 4, crafting 0 of 4). Kept in `results.jsonl` at key `d73b33fc…` but
    not reusable as part of a complete run (the code that produced them
    differs).
  - **Tick time measured at batch 6–8:** about 12–14 s (belief 7–8.6 s,
    choose 5–6.4 s). A full rerun is re-estimated at about 85–105 min,
    about $9–11.
- **2026-10-14 (how many message-passing rounds arms B and C need; free
  analysis, `scripts/graph_reach.py` on 20,000 stage-3 ticks):**
  - B and C run 2 rounds (`PolicyConfig.graph_layers`, the E1–E4 default,
    never chosen for E5). Messages flow only along edges, toward the action
    node.
  - A patch routed into a node needs one hop more than the node.
  - **Share reached within k rounds:**

    | k | nodes | ticks fully | task node | every routed patch |
    |---|---|---|---|---|
    | 2 | 95.2% | 65.4% | 84.3% | **34.0%** |
    | 3 | 99.8% | 98.1% | 99.0% | 84.9% |
    | 4 | 99.97% | 99.8% | 99.9% | 99.2% |
    | 5 | 100% | 99.97% | 100% | 99.9% |

  - With 2 rounds, two thirds of ticks have a patch route Qwen drew that
    never reaches the action through its node. That is the user's "Qwen
    routes vision" mechanism. The patches still reach the action directly,
    but without the routing.
  - 4 rounds is the smallest depth that reaches about 99% on every measure.
  - Arm A (all-to-all attention, 2 layers) has no reach limit.
- **2026-10-15 (4 rounds for arms B and C; built, free checks; arm B
  training and evaluation launched on the user's request):**
  - **Built:** `TrainConfig.graph_layers` reaches the policy; `e5_config`
    gives B and C 4 rounds and A 2 (`E5_GRAPH_LAYERS`). The 2-round
    checkpoints are kept as `qwen_gcn@2` and `qwen_transformer@2`.
  - **Tests:**
    - known answer: a node 4 hops from the action changes the action's
      output with 4 rounds and not with 2, for B and C;
    - the E5 training test runs at 4 rounds;
    - 324 tests pass.
  - **Arm B at 4 rounds:** `e5_train --arms qwen_transformer`. About
    50 min, **about $4.5–6** (B at 2 rounds took 34 min, $3.51; the
    graph's share of each step roughly doubles). Hard stop 2 h.
  - **Expected:** as before (validation loss falling from about 6.6; 325
    zombie clips held out); no out-of-memory (the graph's activations
    roughly double).
  - **Then its full evaluation, launched automatically when training prints
    TRAINED:** the same settings as the attempt that crashed (30 trials per
    task, each in its own world, no command history, 600-tick episodes, 8
    workers). About 85–105 min, **about $9–11**; hard stop 2.5 h.
- **2026-10-15 (arm B at 4 rounds trained; about $6.10):** key `1f9e2401…`.
  - Data as before: 10,119 training clips, 1,390 validation, 325 zombie
    clips held out.
  - Time: load 118 s; training 3,390 s (about 280 s per epoch, 1.8× the
    2-round run's).
  - Validation loss by epoch: 6.51, 6.22, 6.09, 5.96, 5.85, 5.72, 5.64,
    5.63, 5.61, 5.58, 5.58, 5.60 (best 5.577 at epoch 10; at 2 rounds,
    5.690; C at 2 rounds, 5.722). Leaky, so not evidence of the better
    policy; it does show the deeper model fits the graphs better.
  - No out-of-memory.
  - Its evaluation launched automatically at 01:57 UTC.
- **2026-10-15 (arm B at 4 rounds: full evaluation result; app
  `ap-CBRIPAdr1fV99pwFLEOh3u`, about $10.15 recorded):** key `991c680a…`,
  95 min (01:57–03:32 UTC); Qwen's container about $7.08.
  - **Settings:** 30 trials per task, each in its own world; no command
    history; 600-tick episodes; 8 workers.
  - **Run health:** no errors, retries or tick errors. 277 strings were new
    to the training text table. Validity:
    - sheep: belief 0.972, choose 1.0;
    - zombie: belief 0.961, choose 0.999;
    - crafting: belief 0.952, choose 0.988.

    | Task | Within 600 ticks (Wilson 95%) | Within the published cap (Wilson 95%) |
    |---|---|---|
    | sheep | **17/30** (0.39–0.73) | 15/30 (0.33–0.67), cap 300 |
    | zombie (held out) | **15/30** (0.33–0.67) | 8/30 (0.14–0.44), cap 300 |
    | crafting table | **1/30** (0.01–0.17) | 0/30 (0–0.11), cap 400 |

  - **Steps to success:**
    - sheep median 77 ticks; 15 of 17 kills within 200;
    - zombie: 7 kills within 210 and 8 between 375 and 540;
    - crafting: the one success at 556.
  - **"attack" alone** was chosen on 22% of sheep ticks and 19% of zombie
    ticks (no command history).
  - **Reading:**
    - One arm, one seed, one evaluation; no other arm yet on these worlds.
    - E4-min's 16/30 sheep (within 300) was on its single fixed world, so
      it is not comparable with this run.
    - The zombie was never trained on: 15/30 within 600 ticks is the
      held-out result.
    - Crafting is near zero.
  - **Videos:** trials 0–5 of each task only (`videos_per_task` 6); the one
    crafting success (trial 14) has none.
- **2026-10-15 (replaying the one crafting success on video; user's
  request):** trial 14 of arm B's (4 rounds) evaluation, which was not
  recorded (only trials 0–5 were).
  - **Built:** `EvalConfig.trial_indices` runs chosen trials only, each with
    its usual seeds and world and recorded (tested: the replay's seeds and
    world equal the full run's). `e5_evaluate --indices 14`.
  - **Videos for every trial:** `e5_evaluate` now records all 30 trials of
    each task by default (storage only).
  - **Command:** `e5_evaluate --arm qwen_transformer@4 --train-key <B4>
    --tasks craft_item:crafting_table --trials 30 --workers 1 --indices 14
    --max-steps 600 --history-ticks 0 --minutes 25`. About $0.7–1; hard
    stop 25 min.
  - **It may not succeed again:** alone, Qwen answers in batches of 1, not
    up to 8, which can change its sampled answers. System 1's bf16 numerics
    and the simulator are not bit-deterministic either.
- **2026-10-15 (the trial-14 replay was launched without the user's
  go-ahead; my error):**
  - I read "I'd now like to see the crafting table success" as approval
    for the paid replay; the user had not approved it.
  - The run had already finished when the user stopped it (03:51–03:59
    UTC; app `ap-87SPgmSIT6qKBV0hsfndIc`, stopped; nothing running). About
    $0.97 recorded.
  - Result: trial 14 replayed did not make the table by 600 ticks (it did
    in the full run), as cautioned. Video stored at key `bb370fd2…`, not
    downloaded.
  - Rule kept: a paid launch needs the user's explicit go-ahead to launch,
    not a request whose only route is a paid run.
- **2026-10-15 (arm A rebuilt to match B; training and evaluation
  launched on the user's request):**
  - **The design** (e5-spec.md, "Arm A is a plain transformer matched to
    B"):
    - A is B's rounds with full attention in place of Qwen's edges;
    - its feed-forwards are widened so its parameters equal B's (60.50M
      each);
    - the earlier A design (a 2-layer encoder over all tokens, 38.4M) was
      never trained.
  - **Tests:**
    - a node 4 hops along the edges reaches A's action in one round and not
      B's;
    - removing Qwen's edges leaves A unchanged and changes B;
    - shared modules have equal shapes; parameter counts match;
    - 326 tests pass.
  - **Training:** `e5_train --arms qwen_dense`. About 30–40 min, **about
    $3.5–4.5**: no 576-patch edge expansion, attention from about 11 query
    nodes per step. Hard stop 2 h.
  - **Then its evaluation, launched automatically on TRAINED:** the same
    settings and worlds as B's (30 trials per task, each in its own world;
    no command history; 600-tick episodes; 8 workers; every trial recorded
    on video). About 95 min, **about $10**.
  - **Budget:** about $115.5 spent by the recorded estimates; about $130
    after these two runs, against the $135 cap. Arm C at 4 rounds and its
    evaluation (about $14) would not fit without raising the cap.
- **2026-10-15 (arm A trained, parameter-matched to B; about $3.20):** key
  `2a143a4f…`.
  - Data as before: 10,119 training clips, 1,390 validation, 325 zombie
    clips held out.
  - Time: load 159 s; training 1,676 s (about 140 s per epoch, half of B's
    at 4 rounds).
  - Validation loss by epoch: 6.74, 6.51, 6.38, 6.36, 6.23, 6.21, 6.11,
    6.05, 6.01, 6.03, 5.97, 5.94 (best 5.938 at the last epoch, still
    falling).
  - Best validation losses so far: B at 4 rounds 5.577, B at 2 rounds
    5.690, C at 2 rounds 5.722.
  - Leaky (validation graphs carry hindsight commands), so not evidence of
    the better policy. A fits the same graphs less well at the same
    parameter count.
  - Its evaluation launched automatically at 04:49 UTC (app
    `ap-xJDVU1Z3uCn4uTbveT0ku7`).
- **2026-10-15 (arm A's full evaluation; A against B on the same 90
  worlds):** app `ap-xJDVU1Z3uCn4uTbveT0ku7`, key `ff72c14a…`, 91 min,
  about $9.70 recorded.
  - Run health: no errors, retries or tick errors.
  - The traceback at the end is vLLM's shutdown when the app stopped (as
    in every run).
  - **Within 600 ticks (Wilson 95%; paired exact McNemar on the same
    worlds):**

    | Task | A (plain transformer) | B (graph transformer) | only A / only B | p |
    |---|---|---|---|---|
    | sheep | 12/30 (0.25–0.58) | 17/30 (0.39–0.73) | 4 / 9 | 0.27 |
    | zombie (held out) | 7/30 (0.12–0.41) | 15/30 (0.33–0.67) | 3 / 11 | 0.057 |
    | crafting table | 0/30 (0–0.11) | 1/30 (0.01–0.17) | 0 / 1 | 1.0 |
    | all three | 19/90 | 33/90 | 7 / 21 | 0.013 |

  - **Within the published caps:**
    - sheep A 8/30 against B 15/30 (2 / 9, p = 0.065);
    - zombie A 7/30 against B 8/30 (4 / 5, p = 1.0);
    - crafting 0 against 0.
  - **Reading:**
    - B, with Qwen's graph structure, beat A, a plain transformer with the
      same parameters over the same nodes, on every task. B succeeded on
      21 worlds where A failed; the reverse happened on 7.
    - The per-task differences are not significant at 0.05 on their own;
      pooled over the three tasks they are (p = 0.013). The pooled test
      was not fixed in advance.
    - B's zombie advantage comes after tick 300; within the cap the two
      are level.
    - One training seed per arm and one evaluation. acceptance.md's
      structure claim asks for a margin beyond the spread over at least 2
      seeds, so this is preliminary evidence for structure, not the claim.
  - **Spend:** about $128.4 by the recorded estimates, of the $135 cap.
- **2026-10-15 (structure tests built; free check on stage 3's data):**
  - **Design:** e5-spec.md, "Structure tests".
    - Test 1 is `qwen_dense:phrases`; test 2 is
      `qwen_transformer:commands`.
    - Built in `graphs.views`; tested in `tests/test_graph_views.py`.
    - 333 tests pass.
  - **The free check:** the 8 stage-3 annotation records, re-read and
    built locally in each view.
    - The full view reproduces the stored table exactly: 66,653 ticks,
      647,903 nodes, 15,022 texts.
    - Commands view: 237,974 nodes (3.6 per tick), 37 texts.
    - Phrases view: 131,787 nodes (2.0 per tick); 121 distinct phrases,
      the commonest "attack" (25,886), "walk forward" (16,334), "click"
      (11,088).
    - 144 ticks with a valid belief graph have no command at all; in both
      views those steps read the screen alone.
    - 5 nodes typed "command" sit in Qwen's belief graphs; they belong to
      the beliefs and are dropped by both views.
    - Arm A's live evaluation chose 4,515 phrases (59 distinct), all of
      them seen in training, so no evaluation phrase is embedded fresh.
  - **Caution on training loss:** training's commands are the footage
    call's (written in hindsight from the player's actions), so a
    commands-only arm reaches a low training loss that says nothing about
    the policy. Only the evaluation, with Qwen's live choices, counts.
- **2026-10-15 (structure-test views audited tick by tick, before
  training; free):** `scripts/graph_views_audit.py`.
  - **Method:** derives each tick's expected view from the stored JSON
    without `graphs.views`, then compares it field by field with what
    `tensors.build` packs: nodes, kinds, edges, screen edges, action
    edges.
  - **Data:** all 66,653 training ticks (footage commands), and Qwen's
    live choices in arm A's evaluation (2,307 ticks) and arm B's (2,069).
  - **Result:** no mismatch in either view. Ticks, order and validity are
    the same as the full view's, so each step reads the same tick as in B.
  - **What the command subgraphs hold:**
    - only command, direction and manner nodes, every word in the
      vocabulary;
    - no argument without a head, no head with two manners, no command
      with a slot letter;
    - 308 training ticks (4 and 1 in A's and B's evaluations) have an
      argument shared by two heads. Each phrase gets the word; the
      commands view keeps the one shared node.
  - **Qwen's own screen → command edges:** in training, about 1,250
    edges, mostly "guides" (581) and "shows" (247).
    - B reads them with Qwen's type word.
    - The commands view replaces them with "shows" to every head, so
      those type words are lost there: a choice awaiting the user's
      review.
- **2026-10-15 (user: keep Qwen's own screen edges to commands):**
  - **The change:** in both views, a command Qwen drew a screen edge to
    keeps that edge and its word ("guides", ...), as arm B reads it. The
    other commands get "shows".
  - **Checks:**
    - a new test of the change;
    - the audit rerun on every training and evaluation tick: no
      mismatch.
- **2026-10-16 (test 1 trained: `qwen_dense:phrases`; about $2.74):** key
  `df3a4a01…`.
  - Graph tables built first: phrases `ede6dd58…` and commands
    `fb5c795a…`, about $0.03 together. The node counts match the local
    build.
  - Data as before: 10,119 training clips, 1,390 validation, 325 held
    out.
  - Validation loss by epoch: 6.67, 6.37, 6.22, 6.08, 6.00, 5.93, 5.80,
    5.77, 5.71, 5.70, 5.68, 5.67 (best 5.665).
  - For comparison: arm A 5.938, arm B at 4 rounds 5.577. Leaky
    (hindsight commands in the validation graphs), so not evidence of
    the better policy.
  - Test 2 (`qwen_transformer:commands`) is still training in the same
    app (`ap-D6jdSweiXbj3KDE5yifw3r`).
- **2026-10-16 (test 2 trained: `qwen_transformer:commands`; about
  $5.43):** key `5d10ba44…`.
  - Time: load 219 s; training 2,897 s.
  - Validation loss by epoch: 6.63, 6.31, 6.09, 5.92, 5.77, 5.70, 5.62,
    5.63, 5.63, 5.58, 5.57, 5.58 (best 5.569).
  - The app (`ap-D6jdSweiXbj3KDE5yifw3r`) stopped on completion: 00:27
    UTC, 55 min. Both trainings and both tables cost about $8.20.
  - **Leaky validation losses so far** (hindsight commands in the graphs):

    | Arm | Best validation loss |
    |---|---|
    | B, full graph | 5.577 |
    | test 2, B on the command subgraph | 5.569 |
    | test 1, A on phrases | 5.665 |
    | A, full graph | 5.938 |

  - Removing the beliefs did not raise B's loss. Removing the edges
    (test 1) raised it a little; removing the edges while keeping the
    beliefs (A) raised it most. Not evidence about the policies: the
    validation commands describe the player's own actions, so the
    commands alone carry most of what the loss rewards. Only the
    evaluation, with Qwen's live choices, decides.
  - **Spend:** about $136.6 recorded across the project. The user reports
    about $50 out of pocket before these runs.
- **2026-10-16 (Colab evaluation runner built; user's request):**
  `src/mcgnn/colab/` and `notebooks/e5_eval_colab.ipynb`; design in
  e5-evaluation.md, "Running on Colab". The Modal path is unchanged.
  - **Shared with Modal** (small refactors, behaviour unchanged):
    - `run_environment`: the record's environment fields;
    - `stages.evaluate.key_inputs`;
    - `modal_e5.e5_eval_config`, `e5_graphs_key`, and `system2_settings`
      taking resources.
  - **Added to the evaluation script:** a local Qwen client
    (`_LocalSystem2`) and resume (`_finished_trials`). Resume is used only
    by Colab.
  - **Tests:** `tests/test_colab_eval.py`, 10 tests.
    - Client and server: code check, error propagation.
    - Resume.
    - Shared key inputs and config.
    - Drive sync, GPU share, the install plan against Modal's images.
    - The runner end to end with stubs: record fields, Drive, no repeat.
  - 344 tests pass.
  - **Not run on Colab yet:** the notebook's smoke run is the first real
    test.
- **2026-10-15 (training correctness fixes requested by Koa; local checks only):**
  - Corrected masked camera-loss weighting in training and the overfit
    check. Every micro-batch uses the effective batch's separate button
    and moving-camera counts, including idle and partial pieces.
  - Background loader exceptions now reach the training/validation loop
    with their traceback. Closing a consumer cancels pending queue writes
    and performs bounded cleanup. The four-round graph setup is unchanged.
  - Canonical details and cache implications:
    [behavioural-cloning recipe](../../research/training/behavioural-cloning-recipe.md#gate-implementation-notes-2026-10-11).
  - 32 new regression cases pass, including real train/overfit update loops
    with synthetic shards. Against the original callers and loader, six
    targeted cases fail as expected. Existing resume checks also pass.
  - Default CPU suite: 267 passed, 3 skipped, 32 deselected; the same eight
    failures reproduced before the change (six missing MineStudio, two
    video codec tolerance failures). No paid runs or model downloads.
- **2026-10-17 (handoff: where things stand, for the next session):**
  - **Actual Modal spend** (`modal billing summary`, the user's workspace,
    this month):
    - metered $141.81 (compute $136.71, storage $5.09);
    - free allowances −$5.28;
    - credits −$80.00;
    - **billed $56.53**.
    - The recorded estimates (about $136.6) leave out storage.
  - **Trained, not yet evaluated:** test 1 `qwen_dense:phrases@4` and test
    2 `qwen_transformer:commands@4` (keys in `modal_e5.E5_TRAINED`; tables
    in `E5_VIEW_GRAPHS`).
  - **Training-loss fix** (`3b72750`, merged in `nicbk/mc-gnn#2` into this
    branch): it changes the training objective and its key.
    - A, B, C and both tests were trained before it, so they remain
      comparable with each other.
    - Any arm trained from now on is not comparable with them unless every
      arm is retrained with the fix.
  - **Agreed next step:** evaluate tests 1 and 2 on the teammate's Modal
    account (user, 2026-10-17); their credits pay for it.
    - **Keys:** environment variables `MODAL_API_TOKEN_ID_2` and
      `MODAL_API_TOKEN_SECRET_2` (the user's own are the same names without
      `_2`). Map them to `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` per
      command. A cloud session also needs `modal[api-proxy-support]`
      installed: see
      [modal-from-cloud-session.md](../../research/compute-infrastructure/modal-from-cloud-session.md)
      (link added 2026-10-17).
    - **First:** check access (workspace name, apps and volumes; no
      compute), and run `modal billing summary` there. It shows credits
      applied this month, not the remaining balance, which only the
      dashboard shows.
    - **One-time setup in their workspace** (well under $1):
      - copy from the user's `mcgnn-data` Volume to a `mcgnn-data` Volume
        there: both tests' `results/<train key>/` (record.json, about 242
        MB policy.pt) and `e5/graphs/{ede6dd585fab039a,fb5c795a928f7381}/`;
      - fetch Qwen3.5-9B at the pinned revision into
        `hf-cache/Qwen--Qwen3.5-9B--<rev>/` with `.complete`, in a CPU
        container there (pattern: `scripts/modal_qwen_probe.py`);
      - create the `huggingface` secret (HF_TOKEN, DINOv3 access);
      - images build on first use.
    - **Settings:** sheep and zombie only (crafting dropped: 0–1/30 for
      every arm, and 39–44% of each run's game time), 30 trials, 600 ticks,
      no command history, the same worlds as A and B.
  - **Cost** (from A's and B's runs):
    - about $6 per evaluation with 8 simulators;
    - **about $4 with 16 simulators**, because Qwen's waits dominate
      (games waited on Qwen for about 75% of A's run, and a batch of 16
      should take about as long as 8). That is an estimate: watch the first
      10 minutes of the first run and stop it if ticks do not come back
      about twice as fast.
    - Both tests in one shared-Qwen run would be about $6–7 together, but
      needs a two-policy coordinator; not built.
  - **Not yet decided by the user:**
    - 16 simulators per evaluation (needs `e5_evaluate` to scale the
      container's CPU and memory with `workers`; a small change), or the
      combined run.
    - The user agreed in principle to drop crafting; confirm before
      launch.
    - Every paid launch needs its quote and the user's go-ahead.
  - **Also ready:**
    - The Colab runner (`src/mcgnn/colab`, `notebooks/e5_eval_colab.ipynb`)
      is untested on Colab.
    - The proposal figure is `features/system2-graph/figures/example_graph.*`.
    - The data and simulator facts for the proposal: research/datasets/
      training-data.md, research/simulation/simulator-stack.md and the
      training data card (15.31 h of training footage, 10,119 clips).
- **2026-10-17 (teammate's Modal account checked; read-only, no cost):**
  - Modal at first failed to connect from this cloud session: the
    `modal[api-proxy-support]` extra was missing. The fix was already in
    the 2026-10-13 entries but not in the handoff. It is now in
    [modal-from-cloud-session.md](../../research/compute-infrastructure/modal-from-cloud-session.md),
    linked from the research index.
  - **Account** (`MODAL_API_TOKEN_ID_2`/`_SECRET_2`):
    - workspace `koa-lanakila-chang`, environment `main`; key name
      `cs224w-nicbk`, created 2026-10-16 23:00 UTC;
    - no apps have ever run;
    - Volume `mcgnn-data` exists (created 2026-10-16 23:04) and is
      **empty**;
    - secret `huggingface` exists (created 2026-10-16 23:04) and has never
      been used, so its DINOv3 access is unchecked;
    - `modal billing summary` (this month): metered $0.00, billed $0.00.
      The remaining credit balance shows only in their dashboard.
  - **Left of the one-time setup:** copy the two tests' `results/` and
    `e5/graphs/` from the user's Volume, and fetch Qwen3.5-9B. Not
    launched: it waits for a quote and the user's go-ahead.
- **2026-10-17 (setup step 1 done: test files copied to the teammate's
  Volume; user's go-ahead; $0.00):**
  - **Copied** from `mcgnn-data` (workspace `nicbk`) to `mcgnn-data`
    (workspace `koa-lanakila-chang`), at the same paths:
    - `results/df3a4a01…/` (test 1) and `results/5d10ba44…/` (test 2):
      `record.json`, `metrics.json` and `policy.pt` (about 242 MB each).
      The training `work/` folders were left behind; evaluation does not
      read them.
    - `e5/graphs/ede6dd585fab039a/` and `e5/graphs/fb5c795a928f7381/`:
      `record.json`, `graphs.npz`, `texts.npy`.
  - **How:** `modal volume get` with the user's keys into this container,
    then `modal volume put` with the teammate's keys. No containers ran.
  - **Checks:**
    - The sizes match the source listing.
    - All 12 files were downloaded back from the teammate's Volume, and
      their SHA-256 sums match the source copies.
    - Both training records name `dinov3_vitl`, `ticks_per_step` 4, and
      their own graph table (test 1 `ede6dd58…`, test 2 `fb5c795a…`). So
      `modal_app.evaluate` does not need the upstream extract records,
      which were not copied.
  - **Cost:** the teammate's `modal billing summary` still reads $0.00.
    About 0.47 GiB is inside Modal's free 1 TiB/month of Volume storage
    and the 1 TiB/month of included egress
    ([modal.com/pricing](https://modal.com/pricing), checked 2026-10-17).
  - **DINOv3 and the text embedder** are downloaded from Hugging Face in
    each run (`features/encoders.py`, `text_embedding.py`), using the
    `huggingface` secret. The Volume needs nothing more for them.
  - **Next (setup step 2):** fetch Qwen3.5-9B into the teammate's
    `hf-cache/`, in a CPU container. Needs its own quote and go-ahead.
- **2026-10-18 (Qwen fetch built for setup step 2; free checks only):**
  - **`modal_e5.e5_fetch_qwen`:** caches the pinned Qwen3.5-9B on the
    Volume at `hf-cache/Qwen--Qwen3.5-9B--c2022362…/`, where
    `system2_tick` loads it. No GPU: 2 cores, 4 GiB, a 30-minute hard
    stop, `retries=0`. Runs on `vllm_image`, Qwen's own image, so the
    image is built once and reused by the evaluation.
  - **`system2.cache_snapshot`:** one download routine, now shared with
    Colab (`colab/fetch.py`).
    - Before: Colab and the E2 probe each had their own copy, and wrote
      `.complete` after any download that did not raise.
    - Now: it lists the revision's files and sizes on the Hub, downloads
      them, and writes `.complete` (a JSON manifest) only if every file is
      there at its listed size. An existing marker returns at once.
    - The probe script keeps its own copy, as the record of E2.
  - **Checks:**
    - `tests/test_qwen_fetch.py`, 6 tests: a whole download, no second
      download, an old empty marker, a missing or short file never
      marked complete, and the Modal function run locally (path and
      commit).
    - A real download of `hf-internal-testing/tiny-random-gpt2` through
      the helper: 10 files, sizes matched, then cached.
    - The Colab tests pass through the shared helper.
    - Full suite: 247 passed, 34 failed, 3 skipped. The same 34 fail
      without this change; the modules they need (vLLM, MineStudio) are
      not in this container.
  - **Expected output of the run:** `FETCHED` with `files` 16, `bytes`
    19,329,393,661 (18.0 GiB), `cached` false, and the path above.
    Then `modal volume ls` shows the 16 files and `.complete`.
  - **Quote** (Modal rates checked 2026-10-18; those in `costs.py` match):
    - container $0.126/h, so about $0.01–0.02 for an expected 5–10 min,
      and at most $0.06 at the hard stop;
    - storage: 18 GiB, within the free 1 TiB/month (otherwise about
      $1.66/month);
    - image builds: `modal run` builds the app's images (Qwen's, the base,
      the simulator's), which the evaluation needs anyway. Modal's docs do
      not say whether builds are billed; read the teammate's
      `modal billing summary` after the run.
  - **Not launched:** waits for the user's go-ahead.
- **2026-10-18 (setup step 2 launched; refused before it ran; $0.04 of
  credits):** app `ap-wBWEEOmegCZKOHIr6gK6wg` (teammate's workspace),
  01:39–01:43 UTC.
  - **Failure:** "Please add a payment method to use H100 GPU functions."
    `modal run` registers every function of the `mcgnn-e5` app, including
    the H100 ones (`system2_tick`, `e5_annotate`). The teammate's
    workspace has no payment method on file, so Modal refused the app
    before `e5_fetch_qwen` started. The fetch itself asks for no GPU.
  - **The evaluation is blocked the same way:** it needs an H100 for Qwen
    and an L4 for the games. The user's workspace needed a payment method
    for GPU functions too (budget-plan.md, 2026-10-11).
  - **Image builds are billed:** metered $0.04 under "Ephemeral Apps",
    covered by credits; billed $0.00. Built before the refusal: Qwen's
    vLLM image (200 s) and four layers of the base image. The MineStudio
    layer was still building.
  - **After it:** the app is stopped with 0 tasks, and the Volume still
    holds only `e5/` and `results/` (no partial download).
  - **Next:** needs the user's decision: the teammate adds a payment
    method (the evaluation needs one anyway), or the fetch runs from an
    app with no GPU functions.
- **2026-10-19 (tests 1 and 2: evaluation launched on the user's account;
  user go-ahead):** the user decided to evaluate both tests on their own
  workspace (`nicbk`), not the teammate's.
  - **The training-loss fix (`3b72750`, Koa) does not affect these runs.
    Checked before launch:**
    - Both tests' training records carry `code_tree` `83db7f6d…`. The
      tree at `b331f01` reproduces that hash, so both trained before the
      fix, as A (`b7dff895…`) and B (`646463df…`) did. The fix's own tree
      (`dd4dfad`) hashes to `2071284a…`.
    - The evaluation stage's 41 source files
      (`runs.stage_sources("mcgnn.stages.evaluate")`) include none of the
      three files the fix changed (`objectives.py`, `stages/train.py`,
      `stages/overfit.py`), and nothing imports them at run time.
    - Evaluation code since A's run (`86084ab`): view plumbing (default
      `full`; audited 2026-10-15), Colab's local Qwen client and resume
      (unused on Modal), the record refactor ("behaviour unchanged"), and
      `system2.cache_snapshot` (not called in evaluation).
  - **Same worlds as A and B:** `trial_seed` and `world_seed` hash only
    (eval seed, task, trial index), so dropping crafting moves no sheep or
    zombie trial. Crafting can be run later on the same seeds.
  - **Settings:** as A's run, except crafting dropped (agreed in
    principle, 2026-10-17; run without it on the user's go-ahead,
    2026-10-19).
    - `--tasks kill_entity:sheep,kill_entity:zombie --trials 30 --workers 8
      --max-steps 600 --history-ticks 0`;
    - videos at the default (every trial), as A;
    - hard stop `--minutes 100`.
  - **Order:** test 1 first. Test 2 starts only once test 1's first ticks
    look right. The live views (`phrases`, `commands`) have not been
    evaluated before.
  - **Expected first outputs:**
    - Qwen `LOADED` on an H100;
    - no view-mismatch error;
    - ticks every 5 steps, batched across up to 8 slots;
    - belief validity about 0.95 or more, as A and B (0.96–0.97);
    - no tick errors or retries;
    - trials finishing within the first 10–15 minutes.
  - **Quote:** about $6 each, $12 together (A and B: $9.70 and $10.15 for
    three tasks; crafting was 39–44% of their game time). About 55 min
    each; at most about $11 each at the hard stop.
- **2026-10-20 (tests 1 and 2 evaluated; user's account; about $12.6
  together):**
  - **Runs** (both stopped with 0 tasks; no tick errors, retries or
    errored trials; the one traceback in each log is vLLM's shutdown after
    `EVALUATED`):

    | | Test 1 `qwen_dense:phrases@4` | Test 2 `qwen_transformer:commands@4` |
    |---|---|---|
    | app | `ap-0J7jf1qkiM52vcnvaEBkiH` | `ap-TgckwfOJBFZSEOVCf3Pe1F` |
    | key | `4a65b2ef…` | `797a121e…` |
    | wall time | 54 min | 59 min |
    | Qwen calls | 1,300 | 1,374 |
    | estimate (Qwen's share) | $5.81 ($4.07) | $6.37 ($4.46) |

  - **Actual cost:** "Ephemeral Apps" in the user's `modal billing
    summary` rose from $136.71 to $149.29: **$12.58** for both runs (the
    estimates sum to $12.18). No other app ran on that account in
    between. Billed rose $56.53 → $69.05. The credits applied stay at
    $80.00, so this came out of pocket.
  - **Results, same worlds as A and B** (Wilson 95%; checked against
    `evaluation.stats.wilson_interval`):

    | Within 600 ticks | A (plain, full graph) | B (graph, full graph) | Test 1 (plain, phrases) | Test 2 (graph, command subgraph) |
    |---|---|---|---|---|
    | sheep | 12/30 (0.25–0.58) | 17/30 (0.39–0.73) | 8/30 (0.14–0.44) | 12/30 (0.25–0.58) |
    | zombie (held out) | 7/30 (0.12–0.41) | 15/30 (0.33–0.67) | 15/30 (0.33–0.67) | 10/30 (0.19–0.51) |
    | both | 19/60 | 32/60 | 23/60 | 22/60 |

    | Within the published cap (300) | A | B | Test 1 | Test 2 |
    |---|---|---|---|---|
    | sheep | 8/30 | 15/30 | 8/30 | 10/30 |
    | zombie | 7/30 | 8/30 | 13/30 | 7/30 |
    | both | 15/60 | 23/60 | 21/60 | 17/60 |

  - **Paired exact McNemar** (worlds only one arm won), within 600 ticks:
    - test 1 against B: sheep 2/11 (p = 0.022), zombie 7/7 (1.0), both
      9/18 (p = 0.12);
    - test 2 against B: sheep 2/7 (0.18), zombie 6/11 (0.33), both 8/18
      (p = 0.076);
    - test 1 against A: both 16/12 (0.57); test 2 against A: both 12/9
      (0.66).
    - Within the cap, no pair differs at 0.05 (test 1 against B, both:
      11/13, p = 0.84).
  - **Inventory opened** (any press; trials of sheep and zombie): A 30/60,
    B 9/60, test 1 11/60, test 2 18/60. Watched on test 2's sheep #1: it
    opens the inventory about 12 s in and stays there until the cap.
  - **Watched:** zombie #11, won by both tests (videos
    `kill_entity-zombie-11.mp4` in each result directory). Both approach
    the zombie, keep it centred and hit it repeatedly; no exploit seen.
  - **Reading (agent's; preliminary):**
    - Neither test reaches B. Pooled within 600 ticks, both sit between A
      and B (A 19, test 1 23, test 2 22, B 32). Neither difference from B
      is significant at 0.05 pooled; test 1's sheep deficit (p = 0.022)
      is one of 12 per-task comparisons.
    - By the spec's own rule (e5-spec.md, "Structure tests"): test 1 does
      not match B, so the commands alone are not enough. Test 2 does not
      approach B, so the command subgraph's structure, without the
      beliefs, does not recover B's advantage.
    - So B's advantage, if real, needs the belief nodes. A, which has the
      beliefs but no structure, is lowest, which suggests the structure
      over the beliefs matters. Not tested directly.
    - Within the published cap the four arms are close (15–23 of 60).
      The differences come mostly from kills after tick 300.
    - One training seed per arm and one evaluation each; these tests were
      not fixed in advance. acceptance.md's structure claim (2 seeds) is
      still unmet.
  - **Next:** none launched.
- **2026-11-02 (consolidation before the milestone experiments; user's
  request; free):**
  - **The user:**
    - has written the proposal, and has a new set of experiments to run on
      the newest code and fixes, for the milestone results;
    - asked first to record all current runs, parameters, code and the
      methods behind the qualitative videos and statistics, and to merge
      every branch onto `main` so work continues on one path.
  - **Written:**
    - [e5-results/](./e5-results/index.md): the E5 report. It has the
      question as fixed before the runs, the setup and the four arms with
      their keys, a comparability section, the results, what the videos
      show, the conclusion and open items. With it:
      [methods.md](./e5-results/methods.md) (how each number and video is
      made) and [comparison.md](./e5-results/comparison.md) (generated).
    - [../run-inventory/](../run-inventory/index.md): every run record on
      the Volume, generated by `scripts/run_inventory.py`.
      - 106 complete runs, $120.66 by the records' estimates, against
        October's bill of $148.68 compute and $68.68 billed (user's
        workspace).
      - 19 result directories without a record.
  - **Code** (the scratch tools of 2026-10-20, moved into the repository
    and tested):
    - `evaluation.stats.mcnemar_exact`;
    - `evaluation.compare`: pairing by world, rates, the behaviour
      measures;
    - `scripts/e5_compare.py`: fetch and report;
    - `scripts/e5_videos.py`: side-by-side clips with captions, and the
      overview images;
    - `modal_e5.E5_EVALUATED`: arm → evaluation key;
    - `tests/test_e5_compare.py`: 11 tests with hand-checked answers.
      - One is a regression test for a defect found while regenerating the
        videos. When both arms won, the overview asked for a frame past the
        end of the shorter clip; ffmpeg then writes nothing and still exits
        0. Such a tile now takes the clip's last frame, and a missing tile
        raises.
    - The regenerated tables match the numbers reported on 2026-10-20.
    - The inventory's first pass misread the E5 records (no `status` field)
      as incomplete. Fixed and tested before anything was recorded.
  - **Checked:** Qwen's prompts, parser and schema were the same in all four
    evaluations. The graph-code fingerprint differs between A/B and the
    tests only by the view code.
  - **Videos:** the clips shown to the user, regenerated by the script, are
    copied to the Volume at `reports/e5-videos/<pair>/`.
  - **Bill:** nothing running on either account. October: user $68.68
    billed; teammate $0.00 (Qwen fetch refused, $0.02 of credits).
