# E5 Results: Methods

How every number and video in [index.md](./index.md) is produced, so a rerun
on new evaluations gives the same kind of table by the same rules. All of it
is free: it reads stored evaluation files and does arithmetic, and the video
step only re-encodes stored recordings.

## Getting the data

```bash
# Modal from a cloud session: research/compute-infrastructure/modal-from-cloud-session.md
export MODAL_TOKEN_ID="$MODAL_API_TOKEN_ID" MODAL_TOKEN_SECRET="$MODAL_API_TOKEN_SECRET"
uv run --no-sync python scripts/e5_compare.py --fetch --out features/system2-graph/e5-results/comparison.md
```

- **Which runs:** the arms in `modal_e5.E5_EVALUATED` (arm name → evaluation
  key) and the training runs they evaluated (`modal_e5.E5_TRAINED`). A new
  evaluation is added there, then the command above is rerun.
- **What is fetched** into `outputs/e5/<arm>/` (git-ignored; results live on
  the Volume, never in git):
  - `record.json`: the evaluation's config, summary, Qwen settings, cost;
  - `results.jsonl`: one line per trial (`worker.TrialResult`);
  - `steps.jsonl`: every decision step's action and the Qwen tick it read;
  - `graphs.jsonl`: every Qwen tick's belief graph, commands and phrases;
  - `train_record.json`: the training run's record (its module and view).
- **Labels** are fixed in `scripts/e5_compare.py` (`LABELS`): A
  (`qwen_dense@4`), B (`qwen_transformer@4`), test 1
  (`qwen_dense:phrases@4`), test 2 (`qwen_transformer:commands@4`). The
  same label means the same arm in every table, video and document.

## Pairing trials across arms

- A trial is identified by (task, trial index). Its world seed and its
  sampling seed are hashes of (evaluation seed, task, index) alone
  (`stages.evaluate.world_seed`, `trial_seed`). So trial 7 of sheep is the
  same world, with the same seed, in every arm, and dropping a task (the
  tests did not play crafting) moves no other trial.
- Everything below that pairs arms uses only the trials both arms ran
  (`compare.paired`).

## Success

- **Within the budget:** success within the run's episode budget,
  600 ticks of 20 Hz (30 s) for every E5 evaluation
  (`EvalConfig.max_steps_override`).
- **Within the published cap:** success within the benchmark's own cap,
  300 ticks for both kill tasks (`evaluation.tasks`), counted from the same
  trials (`Trial.won(cap)`). The protocol requires this one to be reported
  (acceptance.md, E5); the longer budget is reported alongside, never
  instead.
- **Interval:** 95% Wilson score interval
  (`evaluation.stats.wilson_interval`, as research/benchmarks/task-suite.md
  decides), on each task and pooled over sheep and zombie.

## Paired test

- **Exact two-sided McNemar** on the paired trials
  (`evaluation.stats.mcnemar_exact`): only the trials exactly one arm won
  carry information. The p-value is twice the binomial tail of the smaller
  count at one half, capped at 1. Checked against hand-computed values
  (`tests/test_e5_compare.py`).
- **No correction for multiple comparisons.** The report lists every pair,
  per task and pooled (6 pairs × 3 = 18 tests per budget), so a single
  p < 0.05 among them is weak evidence by itself.
- **Pre-specified or not:** acceptance.md (E5, written before the runs)
  fixes the structure claim as "B or C beats A by more than the spread over
  at least 2 seeds, on the held-out tasks". No p-value test was fixed in
  advance; the pooled tests in particular were chosen after the results.

## Behaviour measures (`evaluation.compare`)

Over the sheep and zombie trials. Each is a cheap, automatic proxy for
something seen in the videos; none is ground truth.

| Measure | Definition | Caveat |
|---|---|---|
| Inventory press | a trial with any step whose `inventory` share (of the step's 4 ticks) is above 0; one tick reads 0.25 | a press is not always a stuck trial; some close the screen again |
| Attack when told / otherwise | the mean `attack` share over steps whose current Qwen command includes the word "attack", and over the other steps | the command a step reads is the last Qwen tick's (`qwen.tick`); steps before the first tick read none |
| Target on screen | the share of a trial's valid Qwen ticks whose belief graph links an object named like the target ("sheep", "zombie") from the screen (`vision`) | Qwen's report, not ground truth; the same reporter in every arm |
| Target on screen, failed trials | the same over failed trials only | successful trials end early, often with the target in front, which inflates the all-trials figure; every failed trial runs the whole budget |

**Not automated:** the agent being killed. On zombie trials the chat shows
"MineRLAgent0 was slain by Zombie" and the game respawns the agent, so a
death does not end the episode and never shows in the success count. It was
seen on A's zombie trials 1 and 3 (index.md). Counting it needs reading the
chat from the frames (OCR, not installed in the cloud container) or a death
event in the per-step log (not recorded).

## Videos

### Recording (at evaluation)

- `stages.evaluate` records the first `videos_per_task` trials of each task
  to `results/<eval key>/videos/kill_entity-<task>-<NN>.mp4` on the Volume:
  640×360, one frame per 20 Hz tick. A won trial's video ends at the kill.
- A, test 1 and test 2 recorded every trial (30). **B recorded trials 0–5
  only** (`--videos 6`), so only those of B's worlds can be shown side by
  side; replaying B on other trials costs about $1 per trial.

### Side-by-side clips (`scripts/e5_videos.py`)

```bash
uv run --no-sync python scripts/e5_videos.py B A --task zombie                 # worlds B won, A lost
uv run --no-sync python scripts/e5_videos.py B A --task sheep
uv run --no-sync python scripts/e5_videos.py A "test 1" --task sheep
uv run --no-sync python scripts/e5_videos.py B "test 2" --task sheep
uv run --no-sync python scripts/e5_videos.py "test 1" "test 2" --task zombie --which both
```

- **Which worlds:** `--which first-only` (default) takes the worlds the
  first arm won and the second did not (`compare.discordant`); also
  `second-only` and `both`.
- **Layout:** first arm left, second right. A panel whose trial ended
  (the kill) holds its last frame until the other panel ends, under
  "KILLED - last frame held". The right panel shows the game tick (frame
  number) so moments can be cited. A trial with no recording is a grey card
  (B beyond trial 5).
- **Captions,** from each arm's own `graphs.jsonl`, one per Qwen tick,
  shown from that tick's step (step × 4 frames ÷ 20 fps) until the next:
  - arms reading the full graph: Qwen's belief nodes; for a graph module
    (B), the edges among them in yellow ("attack zombie -targets-> zombie",
    and how many nodes the screen links); then the commands. The plain
    transformer (A) gets "Nodes (no edges)", because it reads the same nodes
    and ignores every edge;
  - reduced views (tests 1 and 2): the commands the policy reads, then, in
    grey, the beliefs Qwen also wrote that this policy never reads.
  - The two panels of a world show different Qwen answers: each arm's game
    went differently, so Qwen saw different screens.
- **Overview image** (`overview-<task>-<which>.png`): one row per world,
  the first arm's last frame, then the second arm at 3, 8, 13, 18, 23 and
  29 s (ticks 60 … 580).
- **Where they are kept:** written to `outputs/e5/videos/<first>_vs_<second>/`
  and copied to the Volume at `reports/e5-videos/<first>_vs_<second>/`
  (index.md lists them). Needs `ffmpeg` with libass and the DejaVu fonts
  (present in the cloud container).
- **How they were watched:** the overview first, to see each world's
  course at a glance; then the clips of the worlds that stood out; then a
  measure from the table above, computed over all trials, to check whether
  what the clips suggest holds beyond them (index.md, "What the videos
  show", records each check).
