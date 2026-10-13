# E4 Design: Qwen-Written Text Graph with Memory

Design record for experiment E4 of [description.md](./description.md). It
collects the original design, the user's decisions of 2026-10-12, the
critique, and the open questions. Nothing here has been built or run.
Thresholds are not agreed yet; [acceptance.md](./acceptance.md) holds only
the original E4 arms.

## Why now

- **E3's 3-trial check (2026-10-12):** `graph_full` with the 9B pointer won
  1/3 sheep trials and B0 0/3. Both play the same worlds.
- **The user's reading of the videos:**
  - the agent turns to the sheep too slowly;
  - once the sheep leaves the frame, the agent cannot turn in a principled
    direction to find it.
- **The user's proposal:** build E4 now. Qwen's reasoning, written as text
  nodes in the graph, should tell the agent where the sheep went, so it can
  turn around and keep tracking it.
- **Gate override:** `acceptance.md` makes E4 conditional on E3 passing,
  which has not been tested at n = 30. Building E4 first is the user's
  decision (2026-10-12).

## The design

### System 2 (Qwen3.5, every 5 steps = 1 s)

1. **Inputs:** the text memory plus the frames since the last call, and only
   those. Causality is enforced by what the code passes in (see "Causality
   and the judge").
2. **Outputs:**
   - **Text nodes:** typed. Each is embedded by a frozen Qwen3-Embedding;
     sizes are 0.6B, 4B and 8B, and 0.6B is the default.
   - **Edges** chosen by Qwen.
   - **An updated text memory,** carried across calls.
3. **The graph is grounded.** Entity nodes carry a point. The tracker turns
   each point into a patch mask between calls, and the mask defines the
   entity-to-patch edges. Menu targets are nodes too.
4. **Direction must be explicit in the text.** For example: "the sheep left
   the view to the left and is behind-left". Coarse directions ("left",
   "behind") are used rather than degrees. Our recorded camera degrees and
   on-screen motion disagree (2.65 against 4.49 px per degree); the
   simulator's scale is unchecked.

### System 1 (every step, 5 Hz)

5. **Vision nodes:**
   - all 576 DINOv3 patch tokens;
   - **plus the class token and the 4 register tokens.** User decision,
     2026-10-12: keep these outputs, and regenerate the cache if needed.
     Today the extract stage drops them (`features/encoders.py`, the
     `last_hidden_state[:, -576:]` slice).
6. **A PyG graph network** runs over vision, text, target and action nodes.
   The action node feeds the existing action heads.

### Training

7. **Stage P, pre-training (user decision, 2026-10-12).**
   - The graph network and the action heads learn how System 1 should
     respond to *combinations* of semantic text and vision, over many kinds
     of behaviour.
   - This answers the data concern: the target-task clips rarely show a
     sheep leaving the view and being found again.
   - See "Pre-training".
8. **Stage F, fine-tuning** on causal Qwen annotations of the clips.
9. **Training and evaluation inputs match exactly:**
   - the same prompt, embedder, tracker and period;
   - only the source of the frames differs (recorded clips against the
     simulator).

### Arms and metrics

10. **Arms** (each is one change against the previous one, all in the same
    harness):
    - **R**, the ROCKET-1-like baseline: fully connected, one tracked
      object, no text nodes. `graph_full` from E1 is the closest existing
      arm, and the user wants it built properly.
    - **T:** R plus text nodes, fully connected.
    - **T-Q:** T with Qwen's edges in place of full connection.
    - **T with or without stage P:** the claim that pre-training produces
      the turn-around.
    - **Selected against unselected annotation:** the leakage measure, if
      a judge selects.
11. **Metrics: closed loop only.**
    - Success, steps to the kill, and rollout videos.
    - No human-agreement metrics, not even as sanity checks (user,
      2026-10-12).
    - 30 trials per arm; at n = 30 only differences above about 0.3 are
      clear.

## Causality and the judge (user proposal, 2026-10-12)

**The proposal:**
- In training mode, prompt Qwen to write a graph that is causal, so its
  nodes do not leak label information.
- Then prompt Qwen again as a judge to confirm.
- This would replace sampling K graphs and keeping the one the clip's
  future confirms.

**Response:**
- **Causality is a property of the inputs, not the instructions.** A model
  shown future frames cannot be told to un-see them. A leak can be subtle,
  e.g. naming the sheep that will be attacked, and no judge can rule it out.
- So causality is enforced in code. The annotation stage passes Qwen exactly
  what the agent would have at that moment:
  - frames up to the current step;
  - its own earlier causal memory.
  - A test asserts it. The graph is then causal by construction.
- **What the judge can add depends on what it sees:**
  - **It sees only causal inputs:** a consistency filter; it cannot leak.
    It shares the writer's blind spots (same model), so it catches format
    and contradiction errors, not grounding errors.
  - **It sees the future:** then it is a hindsight selector, the same idea
    as the K-sample selection, with an LLM in place of the objective check.
    - Leakage is at most log2(K) bits per call, or 1 bit for accept/reject.
    - Dropping rejected graphs means the policy never trains on a wrong
      graph, but at test time Qwen's wrong graphs reach it unfiltered.
- **Recommendation:**
  - causal inputs, enforced in code;
  - objective checks wherever they exist (the tracked interacted object,
    the next clicked slot);
  - the Qwen judge only for semantic nodes with no objective check (e.g.
    "the sheep went left");
  - keep the selected-against-random leakage measure.
- **Judge reliability is measured, not assumed.** E2b found 10/150 genuine
  sheep-pointing errors for the 9B, and no grounding of the crafting result
  slot (a slope of about 0).
- **Cost:** a judge doubles the annotation calls.
- **Open:** whether the user accepts code-enforced causal inputs with the
  judge as a semantic filter.

## Pre-training (user decision, 2026-10-12)

**Precedents** (checked 2026-10-12):
- **RT-H** (Belkhale et al., arXiv 2403.01823): the policy first predicts a
  "language motion" (e.g. "move arm forward"), then the action from the
  motion plus the task. The motions share structure across tasks that look
  different, and a human can correct the motion in text.
- **STEVE-1** (Lifshitz et al., NeurIPS 2023, arXiv 2306.00937): VPT
  instruction-tuned with hindsight relabelling in MineCLIP's latent space,
  with no human text annotation. The authors report that pre-training,
  classifier-free guidance and data scaling matter.

**Two sources of pre-training text:**
- **(a) Programmatic, free.** Text generated from the clips' own labels:
  - "language motions" from the camera and keys: turn left or right by a
    coarse amount, look up or down, walk, attack, open the inventory;
  - target relations from the tracker: "the sheep is left, out of view,
    behind";
  - this covers all about 11,500 cached clips and many event types.
  - Turning is plentiful in every clip, which is the skill the turn-around
    needs.
- **(b) Qwen-written.** Causal annotation of many clips:
  - about 11,500 clips × about 5 calls ≈ 57k calls;
  - at E2b's measured rate, about 0.4 s per single-frame call at batch 8 on
    an L4, that is about $8;
  - multi-frame input and memory cost more. Fixing the fla import could cut
    this.

**The design consequence:**
- Text that describes the *next* motion comes from hindsight, so in stage P
  System 1 learns to *follow instructions*.
- That is legitimate only if System 2 at test time writes the same kinds of
  text. Then System 1's competence depends on Qwen choosing the right
  instruction, which must be probed first:
  - given causal frames and memory, does Qwen say "turn left" when the sheep
    left to the left?
  - This is testable on the 77 SAM calibration clips, where exits from the
    view are visible.
- **Train/test shift:** hindsight instructions are always right, and Qwen's
  are sometimes wrong. Mitigation:
  - drop and noise text in training, as was done for targets;
  - then stage F on Qwen's own causal annotations.

## Pitfalls

- **Bug found in E3 (fix before any rerun).** The grounding prompt cannot
  answer "no sheep visible".
  - When the sheep leaves the view, Qwen still points somewhere, and
    `TargetSet.refresh` starts a new target there.
  - That discards the dead-reckoned bearing to the real sheep within 1 s,
    so E3 told the policy to go to grass or trees exactly when it needed to
    turn around.
  - E2b could not catch it: every sheep frame in it had a sheep.
- **Data length.** GameWAM clips are 4.4–4.8 s windows ending at the event,
  so the memory rolls over only about 4–5 calls per clip.
- **Turning speed is a System 1 motor skill.** Text gives a goal, not
  speed. Motions with a magnitude ("turn left, about 90°") may help.
  Whether the failures are slow turns or wrong directions should be
  measured from the E3 videos.
- **GPU memory on the L4 (22.5 GiB):**
  - the 9B needs 18.8 GiB, the embedder about 1.2 GB, plus DINOv3;
  - multi-frame input adds more;
  - E4 likely needs the 4B or a larger GPU.
- **Training data loading:** 164 GB took 176 s in E1 but more than 20 min on
  2026-10-12. This is a cost risk for every training arm.
- **Free-form edges over a handful of nodes** are probably no better than
  full attention. That is why T against T-Q is its own comparison.

## Cost (rough; each launch is quoted from measured rates first)

**Spend:** about $34.5. Working cap $42; project ceiling $50.

| Item | Cost |
|---|---|
| Class and register tokens: re-extraction for both cached extractions (a sidecar file, so patch tokens and existing keys stay valid) | about $2–2.5 |
| Qwen annotation of the target-task clips (doubled with a judge) | about $0.5–2 |
| Training, per arm | about $1.6 at E1's load speed; up to about $4 at today's |
| Online evaluation, 30 trials per arm | about $0.4 |

- R, T, T-Q, and T without stage P together come to about $10–15. That
  reaches or passes the $50 ceiling.
- So the arms need a priority order, or the course's compute credits
  (`high-level-research/course-requirements.md`).

## Scrutiny and the fast, gated plan (E4-min, proposed 2026-10-12)

The user asked that E4 be scrutinised part by part so that it works, and that
results come fast. A hypothesis cannot be guaranteed. What can be guaranteed
is that every part is checked against a known answer before money goes to the
next, and that each check fails fast.

### Free data checks (77 SAM calibration clips; `/private/tmp/claude-501/e4_checks.py`)

- **Large turns are abundant.** Of 1,540 one-second windows (5 steps), 37%
  have a net yaw of at least 30°, and 15% at least 60°. Text that says "turn"
  has plenty of training examples in every clip.
- **Sheep leaving the frame edge is rare and inconsistent.**
  - 20 exits in 77 clips, all before the hit step, where SAM is reliable.
  - Over the next second the player turned at least 10° toward the exit
    side 12 times, away 6 times, and less than 10° twice.
  - SAM saw the sheep again within 2 s in 18 of the 20.
- **Consequence:**
  - A policy cannot learn "the sheep went left, so turn left" from the
    target-task clips: too few examples, half of them contradictory.
  - It can learn "told to turn left, so turn left" from every clip, if the
    instruction is computed from the player's own next camera move. That is
    RT-H's language motion.
  - Qwen's job is then to choose the instruction from what it saw.

### E4-min: the components

| # | Component | How it is checked before the next spend |
|---|---|---|
| 1 | **Null fix:** the grounding prompt may answer "not visible", which keeps the tracker's bearing | Unit test: a null answer leaves slot 0's bearing unchanged |
| 2 | **Instruction node:** a text node from a fixed vocabulary of motion phrases (e.g. "turn left a lot", "turn left", "keep looking ahead", "turn right", "turn right a lot", "look up", "look down"), embedded once with Qwen3-Embedding-0.6B (Apache-2.0; transformers ≥ 4.51; last-token pooling, L2-normalised) and stored with the checkpoint, so evaluation needs no embedder | Unit tests: binning of known camera moves; the node reaches the action node in the PyG graph |
| 3 | **Stage P labels:** at each System 2 tick, the instruction is the bin of the player's net camera move over the next 1 s, held for 5 steps. It is dropped with probability 0.3, so the policy also acts with no instruction | Unit test on known action arrays; a small batch overfits locally |
| 4 | **Training:** `graph_full` plus the instruction node, on the same data and recipe as E1 | **Gate G2 (free, CPU, on the checkpoint):** with frames held fixed, switching the instruction must move the predicted yaw the instructed way on ≥ 90% of held-out frames, and "a lot" must turn more than the plain instruction. Steering metric, not human agreement. If it fails, nothing goes online |
| 5 | **Instruction at test time from Qwen:** each call sees the frames since the last call plus a short memory ("where the sheep was last seen"), and answers whether the sheep is visible (point) or which side it left by; code maps the answer to the vocabulary | **Gate G1 (about $0.2):** on the 20 SAM exit events plus visible-sheep controls, Qwen names the exit side correctly on ≥ 80%; otherwise the Qwen arm is dropped |
| 6 | **The same instruction from the tracker's bearing,** with no Qwen reasoning (the cheap seeder idea) | Same model; differs only at evaluation |
| 7 | **Online, 30 sheep trials per arm, same worlds:** R (`graph_full` with the null fix) / T + Qwen instructions / T + tracker instructions | Success, steps to the kill, videos; Wilson intervals |

### Scope cuts, for speed (to be agreed)

- **Class and register tokens:** deferred. They do not address turning,
  and they cost about $2.5, about 20 min, and retraining every arm.
- **Free-form text nodes, Qwen-chosen edges, the judge:** deferred.
  - Training text in E4-min is programmatic hindsight, not Qwen's, so there
    is nothing for a judge to check and no annotation leakage.
  - Qwen speaks only at test time, through the fixed vocabulary.
  - These come back if E4-min shows that text instructions steer the agent.

### Known risks that remain

- **Over-reliance.** The instruction predicts the next second of camera
  moves, so the policy may ignore vision while an instruction is present.
  Mitigations: drop it 30% of the time; at test, Qwen gives "keep looking
  ahead" once the sheep is visible, so the target mask drives the fine aim.
- **Train/test shift.** Training instructions are always right; Qwen's may
  be wrong. Gate G1 bounds this.
- **Training data load.** 164 GB took 176 s in E1, but 20+ min on
  2026-10-12. Training is quoted at $1.6–4.
- **Instruction bins** use the recorded camera degrees, the same units the
  policy acts in, so the simulator scale question does not change them.

### Cost and time (estimate)

| Item | Cost |
|---|---|
| Building | free; about 3–4 h of agent work |
| Training | $1.6–4 |
| Gate G1 | about $0.2 |
| Online, 3 arms × 30 trials | about $1.2–1.5 |
| **Total** | **about $3–6** (spend about $34.5 → $37.5–40.5, within the $42 cap) |

Paid wall time is about 1–1.5 h.

## Open questions for the user

1. Is the judge's role code-enforced causal inputs, with the judge as a
   semantic filter (recommended)? Or a hindsight selector, with leakage
   measured?
2. Stage P text: programmatic (free), Qwen-written (about $8), or both?
3. Arm priority within the budget. The recommended first comparison is R
   against T, both pre-trained.
4. 4B or 9B for E4 (GPU memory).
5. Should the E3 null bug fix and a 30-trial E3 rerun (about $0.8) come
   before E4, so R has an online number?

## E4.1: System 2 fixes after the 30-trial run (2026-10-13)

Built and tested; nothing launched. The full record, with the free analysis
that motivated each change, is in [status.md](./status.md) (2026-10-13).

- **System 2 is authoritative over the tracker** (`TargetSet(reacquire=False)`,
  `TargetSet.lose`). The tracker only follows what Qwen confirmed, so it
  cannot lock onto another object against Qwen's instruction.
- **Search memory in code** (`mcgnn/evaluation/search.py`). Qwen says whether
  the target is seen and which edge it left by; code keeps the bearing of the
  last sighting and how far the agent has turned while sweeping. This
  replaces the two-tick exit limit.
- **"Attack." from Qwen's box height** (≥ 100 px, calibrated on SAM masks at
  the hit), not the uncalibrated 6-patch tracker size that sent the agent
  swinging at far sheep.
- **Longer tick budget,** with success within the published cap still
  reported (`research/benchmarks/task-suite.md`).
- **Blank-instruction control** (`T+none`) and optional **classifier-free
  guidance** on the instruction (`mcgnn/guidance.py`, measured on G2 first).
