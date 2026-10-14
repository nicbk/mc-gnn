# E5 Evaluation Service: Design Proposal (for review)

**Status: proposal by the agent, 2026-10-14. Nothing here is decided or
built.** Step 6 of [e5-plan.md](./e5-plan.md). Once the user decides, the
decisions move to [e5-spec.md](./e5-spec.md) and this page keeps the reasoning.
The decided design it builds on is in e5-spec.md, in the "System 2 (Qwen)",
"Commands" and "System 1" sections.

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
