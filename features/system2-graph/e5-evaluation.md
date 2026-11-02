# E5 Evaluation Service: Design and Checks

**Status: built 2026-10-14 on the agent's proposal below; the free checks
pass (section "Built and checked"); nothing paid has run.** The user asked
to see arm C's evaluation before training arms A and B (2026-10-14); the
design choices below are the agent's and await the user's confirmation
(listed in [e5-spec.md](./e5-spec.md), "Evaluation"). Step 6 of
[e5-plan.md](./e5-plan.md). The decided design it builds on is in
e5-spec.md, in the "System 2 (Qwen)", "Commands" and "System 1" sections.

## What it must do

This follows from decisions already in e5-spec.md:

- Closed-loop rollouts in the simulator.
- **System 2 runs every 5 decision steps (1 s), with two calls per tick:**
  1. **The belief call.** It sees the last second's 3 frames and a lettered
     close-up, plus the memory chained over the episode.
  2. **The choose call.** It sees the same images, the belief graph, and
     the episode's last 3 ticks of chosen commands.
- **The graph is assembled and held until the next tick.** It is built from
  the beliefs, the chosen commands and the slots lettered on the frame. If a
  belief answer is invalid, the previous valid graph is held.
- **System 1 acts every step.** It reads the DINOv3 patches and the held
  graph's nodes, which are embedded by the frozen text encoder.
- **The episode starts with Qwen's memory set to the task plus "I have just
  started".**
- **One System 2 for annotation and evaluation.** The same model, prompts,
  frame sampling, period and decoding.

## Proposal

### 1. Reuse the harness; do not write a second one

- **The arms run in E4's evaluation stage** (`stages/evaluate.py`) with its
  existing worker, tasks, trial seeds, step caps, success checks, videos and
  Wilson intervals.
  - This is the AGENTS.md rule that a new method is evaluated through the
    baseline's harness.
  - The trials are the same worlds as E4-min's, so paired comparisons hold.
- **What changes is the agent.** When the checkpoint's `fusion` is one of
  `QWEN_ARMS`, `Agent` keeps a per-slot System 2 state (memory, command
  history, held graph rows, hotbar scale) instead of E4's targets and
  instructions.
  - The vocabulary check in `Agent.start` is skipped: an E5 policy has no
    task token, so any task (zombie included) can be given.
- **The graph is built by the annotation's own code, not a copy:**
  - the belief and choose answers are parsed by `prompts.parse_*`;
  - `keep_shown_slots` drops slots that were not lettered;
  - the tick becomes a row in `TickRecord.to_json`'s format, with the choice
    in place of the footage commands;
  - rows are packed by `graphs.tensors.build` and indexed by `step_ticks`,
    including its hold-invalid rule;
  - `graphs.batch.collate` builds the batch.
  - So an assembly difference between training and evaluation is impossible
    by construction.
  - Images come from `annotate.causal_images` and `watch_frame_steps` on an
    episode `ClipInput`. Its `menu_open` is the simulator's `isGuiOpen`.
    **The worker must now send `isGuiOpen` with each frame**, a one-line
    change to the worker's message.
- **Text embedding stays in the evaluation container.** It uses
  `mcgnn.text_embedding.embed`, the same function, revision and base-image
  libraries that embedded the training table. Each string is cached per run,
  so the encoder sees only new strings.

### 2. Time stops while Qwen thinks (as in E4)

- The simulator waits for its next action, so Qwen's latency never costs
  game time. E4-min's Watcher was evaluated the same way.
- The alternative is a real-time budget, where the game keeps running during
  a call. That would make results depend on GPU speed and batch size, which
  is a property of the hardware, not of the method.

### 3. Qwen as its own Modal service

- **Qwen runs as a Modal class on its own H100**, wrapping the unchanged
  `VllmEngine`: the vLLM image, the pinned revision and the default H100
  settings that annotated the data.
  - The simulator image (Python 3.10, MineStudio) and the vLLM image
    (Python 3.12, vLLM 0.30.0) cannot share a process. This keeps both
    images unchanged.
- **The evaluation container keeps its L4**, for the simulators, DINOv3 and
  System 1.
- **Episodes tick together.** A worker that finishes a trial starts the next
  one at the next tick boundary, at most 4 steps of idle. Every slot's tick
  then falls on the same coordinator round, and Qwen answers all of them in
  one batch.
  - This only schedules work; no episode sees anything different.
  - Without it, slots drift out of phase and Qwen answers batches of 1–2.

### 4. What the run records

- Per slot and tick, appended to `steps.jsonl`:
  - both raw answers, the memory and the chosen commands;
  - the assembled graph and which tick it holds.
- This feeds `scripts/overlay_video.py` and the review sheets.
- This is how "watched, not only counted" (acceptance.md, E5) is checked: a
  success must come from acting on the target, not from an exploit.

## Checks before any paid run (free, CPU)

Each check has a known answer.

1. **Graph equivalence.** Feed a stored annotation's own answers (the belief
   plus the footage commands) through the evaluation path, tick by tick. The
   graph tensors must equal the training table's rows for those ticks
   exactly.
2. **Embedding equivalence.** Embed the training table's texts through the
   evaluation path. The result must match the stored vectors to within a
   cosine of 0.999 or better.
   - The batch composition differs because of left padding, so this is
     measured, not assumed.
3. **Action equivalence.** On a recorded clip's frames and stored graphs,
   the agent's logits at each step must equal the training forward's logits
   for the same 16-step window, within bf16 tolerance.
   - This catches an off-by-one in the window or in the held graph.
4. **Fake-Qwen dry run** of the whole agent loop on CPU: a scripted engine
   returning stored answers, and frames from a stored clip.

## The paid runs

The prices below are estimates. The smoke run measures them before the
full quote.

### Rates used

| Container | Hardware | Cost per hour |
|---|---|---|
| Qwen service | H100 plus about 8 cores and 64 GB | about $4.8 |
| Evaluation (current) | L4, 16 cores, 48 GB | about $1.9 |
| Evaluation (larger) | L4, 32 cores, 96 GB | about $3.1 |

### Qwen ticks per arm

- **Episode caps** are in 20 Hz game ticks, 4 per decision step:
  - sheep: 400 ticks = 100 steps = 20 Qwen ticks;
  - crafting table: 300 ticks = 75 steps = 15 Qwen ticks;
  - zombie: 300 ticks = 75 steps = 15 Qwen ticks.
- **At most 1,500 slot-ticks** for 30 trials of each, fewer when episodes
  succeed early.

### Steps

1. **Smoke run.** One trial per task with one arm, and the first two
   sheep trials recorded on video.
   - Purpose: measure Qwen's time per tick at small batch and the simulator
     time.
   - Expected first outputs:
     - belief validity near the annotation's (about 0.97);
     - choose answers valid;
     - graphs with a task node;
     - commands that change with the scene.
   - Cost: about $0.5–1.
2. **Full evaluation.** 30 trials each of sheep, crafting table and zombie
   (held out) per arm, all three arms. Rough costs:

| Option | What changes | Three arms |
|---|---|---|
| a. 8 workers, one H100 per arm | nothing beyond the above | about $24 |
| b. 16 workers per arm (32-core container) | Qwen batches of 16; half the rounds | about $16 |
| c. the three arms share one H100 | Qwen batches of up to 48; H100 time about one arm's | about $11 |

- **How option c could work.** Either Modal's `@modal.batched` would gather
  each container's tick into one generate call, or one evaluation run would
  host all three policies.
  - `@modal.batched` collects individual calls into a list. Modal's docs do
    not say whether calls from different containers share a batch, so this
    would be verified in the smoke run.
  - The arms' episodes stay separate: each has its own frames, Qwen calls
    and results.

### Budget

- About $89 has been spent once arm C finishes.
- Arms A and B cost about $9.6 → about $99.
- That leaves about $36 under the $135 cap.
- The structure claim (acceptance.md) needs at least 2 seeds per arm: about
  $13 more training, plus a second evaluation.

## For the user to decide

1. **Frozen time** (section 2): recommended.
2. **Qwen as a separate H100 service, reusing `VllmEngine` unchanged**
   (section 3): recommended.
3. **Which cost option** (a, b or c). Recommended: build b, then try c on
   the smoke run and use it if the shared batching works.
4. **The comparison with E4-min is on sheep only.**
   - E4-min's Watcher is written for sheep (`GROUND_QUERIES`) and refuses
     other tasks.
   - Its sheep result (16/30, same worlds) is already stored and is reused,
     not paid for again.
   - Crafting and zombie are reported for the E5 arms with intervals.
   - The plan said "sheep and crafting"; this narrows it.
5. **Tasks:** sheep, crafting table and zombie (held out), 30 trials each,
   as acceptance.md proposes.

## Choices nobody has decided yet

These are listed for review; they are not presented as decisions.

- **The choose call's images** are the belief call's own, with no further
  frames.
- **An invalid choose answer** is handled like an invalid footage answer in
  training: whatever the parser kept is used, through the same path. It
  counts as an empty entry in the history, as e5-spec.md says for the
  history.
- **The lockstep start rule** (at most 4 idle steps per trial).
- **The 0.999 cosine bound** for embedding equivalence.

## Built and checked (2026-10-14)

**Code.**

- `graphs/live.py`: one episode's System 2 state (`LiveEpisode`) and a
  tick across episodes (`tick`, `answer_tick`), using the annotation's
  `causal_images`, `watch_frame_steps`, `TickRecord`, the parsers and
  `tensors.build` / `step_ticks`; the tick's plain-data form across the
  process boundary (PNG frames, graphs as stored JSON) and a fingerprint of
  the graph code, which both sides must share.
- `evaluation/live_graphs.py`: every slot's episode, the batched tick, and
  each step's graph input for the policy (`collate`, `to_device`).
- `evaluation/agent.py`: an E5 checkpoint (`fusion` in `QWEN_ARMS`) reads
  the live graphs, no task token (any task allowed, zombie included), no
  targets or instructions; Qwen's held tick in the step log.
- `evaluation/worker.py`: each frame now travels with the simulator's
  `isGuiOpen` (menu slots are lettered from it).
- `stages/evaluate.py`: `_Lockstep` (slots step together; a new trial
  waits for the next tick boundary), `graphs.jsonl` (every tick of every
  trial, in the annotation's row format), Qwen's container time in the
  summary, and the remote System 2 found by its function ID and checked by
  the code fingerprint before any episode.
- `text_embedding.TextVectors`: a string seen in training gets exactly its
  stored vector; a new string is embedded once (same recipe, float16).
- `modal_e5.system2_tick` (the annotation's engine and settings: H100,
  instruct decoding, JSON answers; one container; 120 s idle before it
  stops) and `modal_e5.e5_evaluate` (the E4 evaluation stage with these
  inputs; Qwen's settings and the graph table in its key; 3 h limit).

**Checks** (free, CPU):

1. **Graph equivalence** (`scripts/check_live_graphs.py`): stage 2's stored
   answers replayed on their 29 clips (frames and menu states as stored),
   the clips stepped and ticked together: 145 ticks, 696 step windows, **0
   differences** from training's graphs (texts resolved to strings), and
   the memory chain, slots, frame steps and command history as stored.
   The check catches planted faults: an off-by-one in the window (667
   differences), a wiped memory (64), a fourth history tick.
2. **Text vectors:** 366 stage-3 strings embedded live in batches of 1, 7
   and 20 (CPU) against stage 3's stored float16 vectors (L4): cosine
   at least 0.9999999. Strings seen in training reuse the stored vectors
   exactly.
3. **Action input:** the agent's graph input at every step equals
   training's for a window ending there (`tests/test_live_graphs.py`).
4. **The loop end to end** with fake simulator workers: lockstep batches
   overlapping slots' ticks (the test fails without it), every tick is
   logged, outcomes counted.

## Running on Colab (user, 2026-10-16)

The user asked for a Colab runner beside the Modal path, to evaluate on their
Colab Pro compute units instead of paid Modal time. It is built in
`src/mcgnn/colab/` and driven by `notebooks/e5_eval_colab.ipynb`. The Modal path
(`modal_e5.e5_evaluate`) is unchanged and still works.

- **What is shared:**
  - Both runners use the same evaluation script (`stages.evaluate`) under
    `xvfb-run`.
  - The same `EvalConfig` (`modal_e5.e5_eval_config`), so both play the same
    trials, worlds and seeds.
  - The same key inputs (`stages.evaluate.key_inputs`) and the same record
    fields (`run_environment`).
- **What differs:**
  - **Qwen** runs in a local server (`colab.system2_server`) in its own
    vLLM environment, reached through `stages.evaluate._LocalSystem2`. It
    takes `run.qwen_share` of an A100 or H100, because the policy shares
    the GPU.
  - **The simulator side** runs in a Python 3.10 environment pinned to the
    versions Modal's evaluation recorded (`colab.install.SIM_PINS`).
  - **Results** go to Google Drive, and a cut-short session resumes from
    its finished trials (`stages.evaluate`'s `resume`, off on Modal).
  - **Keys:** a Colab key names the runner and the GPU, so a Colab result
    never stands in for a Modal one.
- **Not yet known, awaiting the first Colab run:**
  - **Qwen's library versions:** Modal's Qwen image does not pin them, and
    no record lists them. The Colab record lists its own
    (`environment.system2_packages`).
  - **The game-engine hash:** a Colab key includes the jar hash as Modal's
    does. Whether the two hashes are equal is not checked; MineStudio 1.1.6
    downloads one engine.
- **Before any Colab result counts:**
  - Run the notebook's smoke run first: one trial per task, recorded on
    video.
  - Watch those videos.
  - Check the simulator side's recorded package versions against Modal's.
- **Fewer simulators:** a Colab runtime has fewer cores than Modal's 16, so
  it runs fewer simulators (`run.default_workers`). That changes only the
  wall time: trials are independent, and the game waits for each answer.
- Colab's FAQ lifts the free tier's restrictions while a paid balance is
  positive. Sessions last at most 12 hours.
