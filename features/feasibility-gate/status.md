# Status: Feasibility Gate

**State:** In progress (user + Claude Code session, 2026-10-11).

## Log

- **2026-10-11:**
  - Created the repository skeleton (git init, uv package `mcgnn`).
  - Wrote the modules in `src/mcgnn/` and the CPU tests: 14 pass, 1
    skipped because it needs MineStudio.
  - MineStudio was moved out of the uv lock, since it pins a yanked opencv
    release. The Modal image installs it directly.
  - This folder was created after the code, an oversight now corrected.
- **2026-10-11 (pre-flight, free):**
  - The action round-trip test passes against real MineStudio 1.1.6, run in a
    native scratch environment. uv installs MineStudio's yanked opencv pin when
    it is pinned explicitly: 18 tests pass.
  - CPU dry run on 3 real GameWAM clips: 2 crafting table, 1 iron ingot
    (validation).
    - It runs end to end: prepare, then `extract.run` with V-JEPA 2, then
      `train.run` for 2 epochs.
    - Frames decode as 640×360 RGB, and a crafting-table clip shows the
      crafting GUI.
    - The labels look as expected: GUI-open fraction is 0.96–1.0 on the
      crafting clips, and null camera (60) is the most common camera class.
    - Rerunning gives identical features. Resuming training runs only the
      remaining epochs.
    - The DINOv2 path gives finite `(S, 17, 1024)` features.
  - Index facts: 200k clips, lengths 88–96 frames, so S = 22 steps after
    truncation. 5,683 clips selected, 10.3% held out.
  - Fixes from the pre-flight:
    - **Stage cache keys hash only the modules each stage imports**
      (`runs.stage_sources`). Editing the policy no longer invalidates the
      cached features.
    - Bounded read-ahead in `extract`, so decoded clips cannot pile up in
      memory.
    - Training: one generator per epoch, derived from the seed, so a resumed
      run shuffles like an uninterrupted one. The epoch-mean training loss is
      recorded instead of the last batch's.
    - Autocast follows the device.
    - Records now include library versions and the GPU name.
    - The launch is `modal run --detach …::gate_offline`. The spawn entry
      point was removed, because Modal documents only client disconnects as
      safe under `--detach`.
    - `huggingface_hub>=1.2`, so Hub rate limits are waited out.
    - GPU containers request 16 GiB instead of 32 GiB.
  - Ruff is clean.
  - **Follow-up:** about 100 basedpyright strict errors remain, mostly
    Unknown types from torch, transformers and MineStudio. Baseline them
    when the pre-push hook is set up; the dev environment needs the `train`
    extra for the checker to see torch.
  - **Deviation:** shapes are documented in comments and dataclass fields,
    not jaxtyping annotations as python-tooling.md decides. Convert after
    the gate.
- **2026-10-11 (offline gate launched):**
  - Launched `modal run --detach src/mcgnn/modal_app.py::gate_offline`
    (both encoders; estimate ~$0.8–1.6, cap $5.50 by timeouts).
  - The first attempt failed locally before reaching Modal, at no cost: the
    Modal CLI cannot parse a `tuple[str, ...]` parameter, so `encoders` is
    now a comma-separated string.
  - The image resolves to torch 2.8.0, numpy 1.26.4, transformers 5.19.0
    and huggingface_hub 2.2.0. MineStudio's dependencies downgrade torch
    from the 2.14.1 installed first. These are the same versions as the
    free dry run.
  - Prepare's key (`d73be77a…`) matches the one computed locally, so the
    cache will find this run's results.
  - **Lesson:** `stages/configs.py` is imported by every offline stage, so
    any edit to it changes all their keys. `EvalConfig` was briefly added
    there after the launch, then moved to `stages/eval_config.py` with
    `configs.py` restored byte for byte. Before changing an offline config,
    split the configs per stage, or leave config modules out of the code
    hash (their values are already in the key). Doing either will force one
    re-extraction or a key alias.
- **2026-10-11 (online evaluation built):**
  - New code: `mcgnn.evaluation` (tasks, worker, agent, stats),
    `stages/evaluate.py`, and the Modal `evaluate` stage and `gate_online`
    entry point. The simulator image has MineStudio's engine built in.
  - Protocol: JARVIS-VLA's released configs.
    - Kill sheep follows the `kill_zombie` pattern, minus the night command
      and the zombie's own world seed.
    - **A fresh simulator per trial**, as JARVIS-VLA's `evaluate.py` does.
      Its first reset is at the seed's spawn point, and a reused simulator
      would teleport randomly instead.
    - Crafting opens the inventory first: one no-op step, then an
      `inventory` press if no menu is open.
    - Sampling at temperature 1.0, with a 22-step context window. Trial
      seeds are the same for every policy evaluated.
  - **Cost note for later:** a fresh simulator per trial costs about 70 s of
    startup. That is fine for the gate (60 trials, ~$0.7 per policy), but
    the full nine-task evaluation would cost about $3 per model, against
    about $1 with reuse. Decide with the user before the full evaluation.
- **2026-10-11 (evaluation dry run, free, Docker on the laptop):**
  - Random policy through the real entry point (`python -m
    mcgnn.stages.evaluate` under `xvfb-run`): 2 workers, 1 trial per task,
    16-tick cap, V-JEPA 2 on the emulated CPU.
  - The first attempt hit a MineStudio race: parallel launches crash the
    thread that drains Minecraft's stdout. Fixed by creating the log
    directory before spawning workers (recorded in
    research/simulation/simulator-stack.md).
  - Rerun: both trials completed with no errors, 0/2 successes as expected
    for a random policy, and the workers exited cleanly.
  - Videos checked by eye:
    - **Crafting:** the inventory is open at the first frame, with 13 oak
      planks in slot 14 (chat: "Replaced a slot … with [Oak Planks]"), and
      the cursor moves under policy actions.
    - **Sheep:** "[Diamond Sword]" is in hotbar slot 1 and a sheep is
      summoned in front of the player. In the first observed frame the
      sword is not yet rendered, which is the same as JARVIS-VLA's first
      observation.
  - About 5.5 min per trial under emulation, mostly game start-up.
- **2026-10-11 (DINOv3 access):**
  - The user was granted access to the gated DINOv3 collection and added a
    token to `.env` as `HUGGINGFACE_TOKEN`. It is mapped to `HF_TOKEN` at
    run time.
  - Verified with the token:
    - access to `facebook/dinov3-vitl16-pretrain-lvd1689m`;
    - on real frames at 256 px, `last_hidden_state` is (N, 261, 1024): CLS,
      then 4 registers, then 256 patches. The pooler output equals token 0,
      so `[:, -256:]` is the patch grid;
    - the features are finite, with a feature std of 0.23 (DINOv2: about
      1.0).
  - Modal secret `huggingface` (holding only `HF_TOKEN`) is attached to
    prepare, extract, train and evaluate.
  - `gate_online` now recomputes each encoder's train key from the configs
    instead of reading `gate_offline_latest.json`. That file would be
    overwritten by a DINOv3-only `gate_offline` run.
  - The DINOv2 extract and train already running are kept as an extra data
    point.
- **2026-10-11 (restart with DINOv3; independent review):**
  - The user approved restarting the gate with DINOv3 in place of DINOv2.
  - The running gate was stopped right after prepare finished: 1,823 s,
    $0.13, 5,683 clips cached on the Volume.
    - `modal app stop` asks for confirmation, so a non-interactive stop needs
      `--yes`. The first attempt aborted, costing about $0.03 of extract time.
  - Two independent reviews (read-only subagents). Confirmed correct on real
    clips:
    - frame/label alignment (`action[t]` is chosen while seeing frame `t`);
    - camera units, sign and axis order (67/67 state deltas match);
    - labels and normalisation;
    - V-JEPA 2 tubelet repeat and DINOv3 token order;
    - the menu cursor is present in GameWAM frames.
  - Fixed, training path:
    - **Split by player:** 68% of validation clips shared a session with
      training clips.
    - **Resume:** a resumed run now matches an uninterrupted one exactly.
      Dropout's global generator is re-seeded each epoch; the regression test
      was shown to fail without the fix.
    - **One config module per stage** (`mcgnn/configs/`).
    - **Random 16-step training windows**, because every clip's event is at
      tick 87 (see the recipe's gate notes).
    - Atomic feature writes.
    - Count-weighted validation metrics.
    - **Pinned revisions** for the dataset and the three encoders.
    - `train` reads its inputs from the extract record.
    - Warmup is 500 steps, per the recipe.
  - Fixed, evaluation path:
    - **Hung game launches:** a per-worker stall deadline, with results
      streamed to `results.jsonl`.
    - **No completion record if any trial is still failing** after its
      retry.
    - Two no-op steps before the inventory check, matching JARVIS-VLA's
      CraftWorker. The earlier "one no-op" note was wrong.
    - Trial seeds are hashed from (seed, task, index).
    - The inventory record shows only filled slots.
    - Errors while closing no longer discard a trial's outcome.
    - The simulator fingerprint (MineStudio version, engine jar) is in the
      evaluate key.
    - The evaluation subprocess gets an explicit interpreter and
      `PYTHONPATH`.
    - A worker that dies between sending a frame and receiving actions
      (broken pipe) is replaced instead of crashing the coordinator.
  - Not changed (noted):
    - `actions.py` holds both codec directions, so editing the eval-only
      decoder re-keys extraction.
    - The CUDA path is not bit-deterministic (atomics in backward).
- **2026-10-11 (offline gate relaunched, app `ap-QystIK35MkDlHaUwSZfGuD`):**
  - Prepare reran in 15 s for $0.001, under the locally computed key
    `64a7f8ab…`. It reused the cached clips; 656 clips are held out.
  - **Extraction measured:**
    - 130 clips/min per encoder; GPU utilisation 26%, while Python uses
      about 475% CPU. CPU-side decoding is the bottleneck.
    - About 44 min per encoder, about $0.95 each: twice the estimate, which
      assumed GPU-bound throughput. Within the 1 h timeout.
    - For future extractions, more decode workers or cores would use the
      GPU better.
  - Modal heartbeat timeouts (61 s, about every 3 min, each recovering)
    while the extract containers decode on 8 threads. Modal's
    troubleshooting guide names long GIL holds as the usual cause; it
    terminates containers whose heartbeat is silent for minutes.
    - Not fixed mid-run: editing `extract.py` changes its key and would
      recompute the features already done. If a container is killed,
      relaunching the same code resumes from the saved clip files.
    - **Follow-up:** decode in a process pool, not threads, the next time
      `extract.py` changes for another reason.
  - The third evaluation dry run confirms the inventory is now recorded
    after setup: `{14: 'oak_planks x24'}` and `{0: 'diamond_sword x1'}`.
- **2026-10-11 (extract out-of-memory restarts, spotted by the user):**
  - The extract containers were killed with `Runner killed (SIGKILL), exit
    code: 137` four times by 23:22 UTC. Modal restarted them, and extraction
    resumed from the saved clip files.
  - My monitor missed this: its filter matched `Killed` and
    `Runner terminated`, not `Runner killed`. It also ignored a
    container uptime (314 s) shorter than the stage's elapsed time.
    - The filter is now case-insensitive and category-based.
    - The lesson is saved in memory.
  - **Cause, confirmed:** a native thread leak from FFmpeg's default
    threading. In the container, `/proc/2` had about 3,800 threads, growing
    by about 14/s, with RSS near 12 GiB against a 16 GiB limit.
    - Local reproduction (8 decode threads, 240 decodes): about 330–390
      threads with default threading, against a flat 18 with
      `stream.thread_type = "NONE"` and `thread_count = 1`.
  - **Effect:** no corrupted features (atomic writes plus resume), about a
    minute lost per restart, and some risk of hitting the 1 h timeout.
  - **Fix deferred until after `gate_online`:** editing `extract.py`
    changes its key, and `gate_online` recomputes keys from the current
    code. Apply it together with the process-pool decoding follow-up.
- **2026-10-11 (extraction complete):**
  - Both extract records were written at 23:38:35 UTC, inside the 1 h limit:
    - V-JEPA 2: `594d9ba4…`;
    - DINOv3: `3cd14f51…`;
    - 0 clips skipped for frame/label mismatch; 7 out-of-memory kills in
      total.
  - **The records under-state cost.** Each restarted container reset
    `started`, so they show only the last attempt ($0.18 and $0.09).
    - The actual cost is about 52 min of L4 per encoder (22:46:41 to
      23:38:35 UTC at $1.30/h), **about $1.13 each, $2.25 together**.
    - Fixed in `modal_app.py` (not part of any key): `_begin_attempt` keeps
      the first start time and an attempt count on the Volume, so records
      cover every attempt.
  - **Spend so far (estimated):**

    | Item | Cost |
    |---|---|
    | First prepare | $0.13 |
    | Delayed stop | $0.03 |
    | Prepare rerun | $0.00 |
    | Extraction | $2.25 |
    | **Total, before training** | **about $2.4** |
- **2026-10-11 (training stopped: Volume small-file reads):**
  - Training never reached epoch 0. After 15 min the V-JEPA 2 train
    container had read 1.1 GB, which would take about 63 min to load all
    5,683 clip files, past the 1 h limit.
  - Measured in the container:
    - one file at a time: 0.6 s per file, about 1.4 MB/s;
    - 32 parallel readers: about 4.9 files/s, about 4 MB/s.
  - The app was stopped at 23:55:41 UTC. The two train containers ran about
    17 min, **about $0.74 wasted**.
  - **My earlier "10–20 min" training estimate omitted loading.** It was
    only ever tested on a local disk.
  - Modal's Volume guide promises up to 2.5 GB/s in general and recommends
    few files (v1 below 50,000); v2 handles many files better but is Beta.
  - **Spend so far: about $3.15 of $10.**
  - **Proposed** (awaiting the user):
    1. A $0.01–0.02 CPU diagnostic of small-file and large-file read rates.
    2. A cached CPU "pack" stage writing one array file per encoder.
    3. Relaunch training.
- **2026-10-11 (Volume diagnostic and pack stage):**
  - Diagnostic, approved by the user, cost under $0.01:
    - small clip files: 10.7 files/s with 16 readers, 4.1 files/s with 64
      (contention);
    - one 1 GiB file read in a fresh container: 735 MB/s.
    - The test file was deleted afterwards.
  - New stage `mcgnn.stages.pack`, on a CPU container: reads each encoder's
    clip files once with 16 readers and writes `features.npy` (memory-mapped,
    renamed when complete) and `labels.npz`.
    - Training reads only the packed arrays.
    - The loader moved from `train.py` to `pack.py`, so it exists in one
      place.
    - Keys chain prepare, extract, pack, train. Verified that the cached
      extract keys (`594d9ba4…` V-JEPA 2, `3cd14f51…` DINOv3) still match.
  - Tests: pack equals the clip files, skips missing clips and leaves no
    `.partial` files; the resume test now goes through pack. 27 pass.
  - Free dry run on the 3 real clips: pack, then train gives the same
    metrics as the old loader (val loss 13.277, then 12.318).
- **2026-10-12 00:02–00:09 UTC (pack failure, fixed):**
  - The first pack/train launch (`ap-HXtly44K…`) read the clip files at
    34–44 MB/s, far faster than the diagnostic's 9 MB/s (probably warm
    caches).
  - It then crashed in `modal_app._finish`: `asdict()` on the pack stage's
    dict config. Stopped at 00:05:54, about $0.03.
  - **Gap:** the dry runs call `mcgnn.stages.*` directly, so the Modal
    wrappers (key lookup, attempts, record writing) had never run before a
    paid launch.
  - **Fixes:**
    - `_finish` accepts dict configs.
    - `write_record` returns the stored record, so a fresh run and a cache
      hit return the same shape.
    - Train's device is the module constant `TRAIN_DEVICE` ("cuda"),
      explicit so a broken GPU fails loudly.
    - The majority camera baseline is `None` rather than a crash when no
      tick has camera movement. Found by the new wrapper test.
  - **New `tests/test_modal_app.py`:** runs `pack.local` and `train.local`
    on a stubbed Volume (pack, then a cache hit, then train on CPU). 29 tests
    pass.
  - Relaunched as `ap-k281G87SOOhWsRqBFWkCdz` (same approved job). Expected
    train keys: `d5b73b41…` (V-JEPA 2), `82176705…` (DINOv3).
- **2026-10-12 (Volume I/O made binding; audit):**
  - At the user's request, the measured Volume behaviour (slow per file,
    fast for large files) is now a binding rule: section "Volume I/O" in
    research/experiment-tracking/run-records-and-caching.md, plus a
    project memory.
  - Audit of every Volume access:
    - `extract` reads 2 small files per clip on a GPU. Moved into the
      feature-cache scope (raw-clip shards).
    - **`train` never commits** its per-epoch `state.pt`, so a killed
      container loses the resume point. Needs a commit hook into
      `train.py`; deferred while training runs.
    - **`evaluate` commits only at the end**, so `results.jsonl` does not
      survive a killed container. Fix in `modal_app.py` (periodic commit)
      before `gate_online`.
  - The V-JEPA 2 pack record: 5,683 clips, S = 22, D = 1,024; 458 s over 2
    attempts (it includes the failed launch), about $0.04.
- **2026-10-12 (offline gate complete, app `ap-k281G87S…`):**
  - Keys: V-JEPA 2 pack `560e88e4…`, train `d5b73b41…`; DINOv3 pack
    `bb331df5…`, train `82176705…`. They match those computed locally.
  - Training: about 290 s and $0.105 per encoder. Loading took seconds, and
    GPU utilisation was 62–91%. Best validation at epochs 12–13, with clear
    overfitting after that.
  - **Results** (best checkpoint, 656 validation clips from held-out
    players):

    | | V-JEPA 2 | DINOv3 | Majority baseline |
    |---|---|---|---|
    | Validation loss | 6.169 | 6.162 | — |
    | Button accuracy | 0.370 | 0.372 | 0.223 |
    | Camera accuracy (moved ticks) | 0.090 | 0.093 | 0.080 |
    | Menu-open probe | 0.997 | 0.997 | 0.644 |

    - Crafting table: button accuracy 0.456 / 0.462, camera 0.170 / 0.167.
    - Sheep: button accuracy 0.232 / 0.249, camera 0.086 / 0.091.
  - **Reading:** buttons are learned well above the majority baseline;
    camera is barely above it. Menus are linearly decodable from either
    encoder. The two encoders are tied offline.
  - **Pre-flight (free):** the real V-JEPA 2 checkpoint has a 528-event
    vocabulary that includes both tasks and `window_steps=16`.
    `Agent.act` on a crafting clip mostly holds `sneak` with clicks
    (shift-click). It pressed `inventory` twice in 80 ticks, which would
    close the menu; watch for this in the videos.
  - The evaluation hard stop was lowered from 2 h to 1.5 h, with about
    32 min expected.
  - **Spend so far: about $3.45.**
- **2026-10-12 (quick online sanity check, app `ap-feTQVNQw…`):**
  - The user asked for a faster sanity check before the full run.
  - Changes: `gate_online(trials, workers)` parameters; evaluation on 16
    cores, 48 GiB and an L4 ($1.94/h) with 8 simulators by default.
  - Run: 3 trials per task per encoder, 6 at once, all on video.
    - **0/12 successes:** V-JEPA 2 0/3 and 0/3, DINOv3 0/3 and 0/3.
    - 281 s and 306 s; **$0.32**; 0 errored after retry.
  - **Two simultaneous launches crashed natively** (`ld-linux-x86-64.so`,
    with six JVMs starting at once). They were retried successfully.
    Suspected cause: concurrent native-library loading. **Follow-up:**
    stagger the first launches.
  - **The videos show the pipeline works:**
    - the setups are correct (sword and sheep; inventory open with planks);
    - actions reach the game.
  - **But the policy is not competent:**
    - sheep: it wanders and stares at dirt walls;
    - crafting: the cursor drifts into the top-left corner and stays there.
  - **Diagnosis (free, V-JEPA 2 checkpoint on a real crafting clip):**
    - menu camera labels are correct (camera vs cursor correlation 1.00 on
      both axes, 6.67 px per degree at 1280×720);
    - no sign bug: the policy's mean camera has the same sign as the labels;
    - **the camera head is near-random:** entropy 3.66 against uniform 4.80,
      top class 0.11, correlation with the labels −0.24 (pitch) and +0.18
      (yaw);
    - sampled moves exceed 5° on 30% of ticks, against 16% in human data,
      so the cursor random-walks into a screen edge and clamps.
  - **Hypothesis:** 4×4 pooling (cells of about 160×90 px) erases the 16 px
    cursor and the 18 px slots. **Proposed free test:** a cursor-position
    probe, comparing the pooled 17 tokens with the full 16×16 grid.
  - **Spend so far: about $3.77.**
- **2026-10-12 (encoder-view videos and spatial probe, free):**
  - **Encoder-view videos** for the user are in `outputs/encoder_view/`
    (git-ignored):
    - `original/`: the 12 sanity rollouts plus one training clip;
    - `encoder_input/`: every 4th frame squash-resized to 256×256, as the
      encoder receives it;
    - `encoder_input_with_grid/`: the same with the 16×16 and 4×4 grid
      overlay;
    - `*_mid_frame_compare.png`: one still per video.
  - **User's reading of the videos:** there is visible learning. The sheep
    agent runs forward and attacks, sometimes turning toward the sheep. One
    crafting episode selected the table recipe but took out a plank. Actions
    are too stochastic and not fine enough, and the agent has not learned
    to follow the sheep.
  - **Spatial probe:** `scripts/probe_spatial.py`, 2,304 frames from 48
    held-out clips (9 players; test set 3 players / 1,152 frames). The same
    attention probe at each grid size; results in the scratchpad copy of
    `probe_results.json`.
    - **Cursor median error** (blind guess 64 px):
      - V-JEPA 2: 54 (4×4), 38 (8×8), 24 px (16×16);
      - DINOv3: 57, 31, **17 px** (16×16; 53% of frames within 18 px).
    - **Pitch MAE** (control; blind guess 12.0°): 7.2–10.2° at every grid
      size, with no resolution trend.
    - **Hotbar slot:** inconclusive. All probes are near or below majority
      (0.135); the highlight is about 8 px after the squash, and players
      favour their own slots.
  - **Conclusion:** the cached 4×4 pooling erases the cursor; finer grids
    recover it, and DINOv3 localises better than V-JEPA 2.
  - **Menu layout:** in about 36 training menu frames, the recipe book is
    open in about 60%. The evaluation's 2×2 layout with the book closed is
    about a quarter. In about 6 of 36 frames the state's GUI flag runs ahead
    of the video by a frame or two.
  - JARVIS-VLA (arXiv 2503.16365): 644×364 input ("high resolution is
    crucial" for GUI tasks), 21 camera bins per axis, and over 100 full
    trajectories per task for its task-fine-tuned baselines.
  - **Proposed next** (awaiting the user): (a) the planned VPT-2x
    reference on the same clips, isolating data, about $1–1.5; or (b) 16×16
    DINOv3 tokens on the same clips, isolating resolution, about $2–3.
- **2026-10-12 (preprocessing sufficiency probes, DINOv3, Modal):**
  - The user declined the VPT-2x reference, since its 128×128 input is also
    too coarse. Goal instead: prove a new preprocessing is sufficient before
    extracting again.
  - **Pass criterion, set before running:** at least 80% of held-out menu
    frames within 18 px (one slot), and a median of at most 9 px.
  - Data: 2,453 menu frames from 60 held-out crafting clips, 14 players, 4
    test players.
  - Scripts: `scripts/probe_resolution.py`, `scripts/probe_compression.py`,
    `scripts/modal_probes.py`. Three L4 containers in parallel, about 8 min
    wall time, **about $0.50** (app `ap-qTRIpOSQ…`). The local run was
    stopped because it would have taken 40–60 min.
  - **Results** (median px / within 18 px):
    - A, 256² squashed, 16×16: 10.2 / 77%, fails;
    - **B, 512×288 native 32×18: 3.9 / 94%, passes;**
    - D, B pooled to 32 px tokens: 12.0 / 70%, fails;
    - E, B + PCA-256: 5.2 / 95%, passes;
    - **C, 640×368 native 40×23: 3.6 / 97%, passes;**
    - F, C pooled to 32 px tokens (JARVIS-VLA density): 10.3 / 77%, fails;
    - F with 8-bit: 11.0 / 76%;
    - F with PCA-256: 14.4 / 58%, despite **97.4% variance retained**.
  - **Conclusions:**
    - 16 px tokens are needed and 32 px tokens fail (our frozen encoders,
      unlike an end-to-end VLM);
    - PCA is risky and inconsistent;
    - 8-bit costs almost nothing.
  - **Recommendation:** B (512×288, native tokens, 8-bit, no PCA), about
    74 GB per encoder.
  - **Awaiting the user:** B or C; DINOv3 only, or V-JEPA 2 too.
  - **Spend so far: about $4.27.**
- **2026-10-12 (pipeline v2 built and verified locally; user chose B and both encoders):**
  - Decision recorded in research/training/behavioural-cloning-recipe.md
    (preprocessing and caching revised) and
    research/model-architecture/pretrained-components.md.
  - Code:
    - `features/encoders.py`: 512×288 (aspect kept), 576 native tokens, no
      pooling; DINOv2 removed.
    - `features/quantize.py`: int8, one absmax scale per token. The agent
      applies the same round trip at evaluation.
    - `stages/extract.py` is now a shard worker:
      - 16 reader threads;
      - a spawn process pool for decoding, with single-threaded FFmpeg
        (fixes the leak);
      - GPU batches across clips;
      - large shard files, labels written last.
      - It runs as `python -m mcgnn.stages.extract args.json`, so the decode
        workers do not re-import Modal's entrypoint.
    - `modal_app`: `extract` coordinates 8 `extract_shard` GPU containers
      in parallel; `_finish(extra_cost=…)` writes the record once.
    - **The pack stage is removed;** train reads the shards.
    - `stages/train.py`: shards in host RAM; a background gather thread
      executes a plan drawn up front on the main thread (so resume stays
      exact); int8 to GPU, dequantised there; micro-batches of 16 within the
      batch of 64; 3 fixed validation windows per clip; 15 epochs.
  - **Tests:** 27 pass, including:
    - an end-to-end shard-worker test (synthetic MP4 and parquet, stub
      encoder);
    - the resume test on fake shards;
    - the `train.local` wrapper test.
  - **Real-data dry run** (3 clips, real DINOv3 on MPS):
    - shard of 72 steps, 0 skipped, 42.5 MB;
    - stored versus directly encoded tokens: cosine ≥ 0.9997, and lower for
      a neighbouring frame, so alignment is right;
    - training and agent work with 576 tokens.
  - **Budget:** both encoders through a full evaluation is estimated at
    about $9–12 total, which may exceed the $10 gate cap. Proposed: a
    $0.20 pilot (one small DINOv3 shard plus short training) to measure
    L4 rates, then decide the scope.
- **2026-10-12 (pilot launched, app `ap-1M64ezoOtPWmIL0luvnaxR`):**
  - `scripts/modal_pilot.py` (separate app `mcgnn-pilot`): one L4
    container (16 cpu, 32 GiB) runs the production shard worker for
    `FeatureConfig(encoder="dinov3_vitl", n_shards=64)`, shard 0, then
    `train.run` for 6 epochs on it. It samples GPU use, GPU memory and the
    process tree's RSS every second, per phase. Result:
    `/vol/pilot/v2-dinov3-shard0of64/pilot.json`. A second attempt (Modal
    restarting a killed container) refuses to run.
  - Timing fields added to the records: the extract summary now has
    `encoder_load_seconds`, `encode_seconds` and `write_seconds`; each
    training epoch has `optimizer_steps`, `train_seconds` and `val_seconds`.
  - The user asked not to run the real encoders on the laptop (too slow on
    its built-in GPU); local checks use stubs, real-model checks go to Modal.
  - Estimate about $0.20; hard stop 15 min (at most $0.45).
  - **Result (101 s, about $0.05; app stopped):**
    - Extract: 89 clips, 2,135 steps, 0 skipped; 66 s in all:
      - encoder load 15.6 s;
      - read, decode and encode 48.8 s, so **0.55 s per clip**;
      - shard write 2.0 s, Volume commit 4.7 s (1.26 GB).
    - **Extraction is not GPU-bound:** GPU use was 42% mean and 0% median;
      CPU was 12% mean on 16 cores. Most likely the Volume's small-file reads
      gate it (1.8 clips/s, about 3.6 files/s).
    - Train: **0.028 s per training window** after epoch 0 (2.3 s per epoch
      of 82 clips); 0.032 s per validation clip; GPU median 96%, 13.7 GB of
      24 GB. The model barely trained, as expected: 12 optimiser steps inside
      the 500-step warmup. Button NLL 9.17 is close to ln(8641) = 9.06
      (uniform), and accuracy is 0. **The pilot measured speed, not
      learning.**
    - The summed RSS of the extract process tree peaked at 78 GiB against a
      32 GiB request. The sum double-counts memory shared between the 14
      decode workers, so true usage is lower but unknown. **Modal bills
      memory and CPU on max(request, actual use)**
      (modal.com/docs/guide/resources, checked 2026-10-12), so the next
      extraction should record container memory, not summed RSS.
  - **Cost model from the pilot, per encoder** (rates from
    `src/mcgnn/costs.py`):
    - extract, 8 shards: about 3,100 s of encoding plus per-shard load,
      write and commit, so about 3,900 L4 s, **about $2.0–2.4** (the upper
      end if memory above the request is billed);
    - train, 15 epochs: about 2,550 s, **about $1.5**;
    - quick online check: **about $0.2**; full evaluation: **about $1.0**
      (not yet measured with v2).
    - Total about $3.9 per encoder to the quick check, or about $4.9 to the
      full evaluation. With $4.32 spent, **DINOv3 alone to the full
      evaluation fits the $10 cap (about $9.2); both encoders do not
      (about $12 to the quick check).**
  - **Cheaper extraction (proposed, not done):** pack the raw clips into
    large files once on cheap CPU containers (the planned raw-clip shards),
    so the GPU is not left waiting on reads. Then right-size the shard's
    CPU request, if the low CPU use is confirmed. Together these could cut
    extraction to about $0.7 per encoder, bringing both encoders to the
    quick check to about $4.8 in all, within the cap.
  - **Spend so far: about $4.32.**
- **2026-10-12 (faster extraction, then the full offline gate; app `ap-8R0RTjdnSm3GqjsTHZ9QeU`):**
  - The user chose to speed up extraction first, skip a small test run, and
    launch both encoders straight away (target: 5–10 min of extraction).
  - Raw clips total only about 4.3 GB (videos average 0.74 MB, parquets
    8 KB), so extraction was bound by per-file latency, not bandwidth.
  - Changes:
    - new stage `stages/pack.py` (config `configs/pack.py`, 64 packs): 64
      CPU containers (`pack_part`, 1 cpu each) each read about 180 small
      files with 16 threads and write one `pack-JJJ.bin` plus its index
      (index last). The key chain is now prepare → pack → extract → train;
    - extract shard `k` reads packs `k, k+8, …` (about 0.5 GB of large
      files). It converts only the frames it encodes (1 in 4) to RGB, and
      `n_shards` must divide `n_packs`;
    - `SHARD_RES` changed from 16 to 10 cpu (8 decode workers); the shard
      timeout from 40 to 20 min;
    - `mcgnn/resource_monitor.py` (moved from the pilot script) records per
      phase: GPU use, GPU memory, summed PSS (shared pages counted once) and
      cgroup memory when exposed. Every extract shard's summary now
      includes it.
  - Tests: 29 pass, including a new pack round-trip test and a wrapper test
    of `pack` → `extract_shard` with a stub encoder.
  - Estimate: about $5.1 (packing about $0.05; extraction about $1.05 and
    training about $1.5 per encoder), so about $9.4 in total afterwards.
  - **Pack result:** 5,683 clips into 5.2 GB, in 102 s; slowest part 84 s;
    median read 3.8 s per pack; about $0.025.
  - **10-GPU account limit:** Modal ran 10 L4s at once, and the other 6
    shards queued. Queued time is neither billed nor counted against a
    function's timeout (modal.com/docs/guide/timeouts), so the run was
    unaffected apart from wall time. One heartbeat warning came during
    packing, probably from a 0.25-cpu coordinator; it did not recur and
    caused no failure.
  - **Extract result (both encoders):** 5,683 clips, 136,341 steps,
    0 skipped, 1 attempt per shard.
    - DINOv3: 606 s wall, **$1.58**. V-JEPA 2: 1,073 s wall (it waited in
      the queue), **$1.63**.
    - Per shard about 500 s:
      - encode 297–342 s;
      - encoder load about 20 s;
      - write about 16 s;
      - Volume commit 83–116 s.
    - **GPU-bound now:** median GPU use is 93–100% in every shard (mean
      62–87%, including the model load), against a 0% median in the pilot.
      The encode rate is about 54 frames/s per L4.
    - Container memory (cgroup) peaked at about 12.5 GiB, under the 32 GiB
      request, so no memory is billed above the request. Summed PSS still
      reports about 55 GiB, so it is not a usable measure here either.
    - **Estimate miss:** $3.21 against $2.1. The L4 encoded slower than the
      pilot implied (18.5 ms per frame, not about 13), and the commit took
      about 100 s, not 37 s.
  - Training started on both encoders: about 150 s per epoch (133 s
    training, 17 s validation), so about 38 min for 15 epochs. After epoch
    0, button accuracy is 0.285 / 0.298 (V-JEPA 2 / DINOv3 order not yet
    known).
  - **Budget:** with spend at about $7.56 and training projected to bring it
    to about $10.30, **the user raised the gate cap to $15** (2026-10-12).
  - **Training result (v2; both 1 attempt; app completed):**
    - Cost $1.36 / $1.37 (V-JEPA 2 / DINOv3), 2,390 s each: shard load
      85–94 s, training 2,295 s. Gate offline total **$5.97**.
    - Validation, best checkpoint:

      | | V-JEPA 2 | DINOv3 | v1 (V-JEPA 2 / DINOv3) | Majority |
      |---|---|---|---|---|
      | Best val loss | 6.110 (epoch 11) | **5.941** (epoch 10) | 6.169 / 6.162 | — |
      | Button acc (epoch of best) | 0.377 | 0.393 | 0.370 / 0.372 | 0.229 |
      | Camera acc, moved ticks | 0.093 | 0.103 | 0.090 / 0.093 | 0.076 |
      | Crafting-table camera acc | 0.171 | 0.185 | 0.170 / 0.167 | — |
      | Sheep button / camera acc | 0.243 / 0.081 | 0.276 / 0.086 | 0.232 / 0.086, 0.249 / 0.091 | — |

    - **Reading:** DINOv3 is ahead of V-JEPA 2 on every metric, and both
      improve on v1. But the camera gain is small: crafting-table camera
      accuracy rose only from 0.167 to 0.185, so the finer tokens did not by
      themselves fix camera prediction offline. One seed, one split:
      preliminary.
    - Validation loss bottomed at epochs 10–11, and the train/val gap grew
      to about 0.9 by epoch 14. Early stopping would have saved about 4
      epochs (follow-up, with a per-epoch commit).
  - The user asked to stop training early at its best. Not done: only the
    last epoch remained; the best checkpoint is kept anyway, but it is
    uncommitted until the stage ends, and `gate_online` needs the
    completed record.
  - **Spend so far: about $10.29** (cap $15).
  - Quick online check launched (`gate_online --trials 3 --workers 6`, about
    $0.35–0.50).
- **2026-10-12 (v2 quick online check, app `ap-5dTF2a69PPvoIrAtIOkqDT`):**
  - Run: `gate_online --trials 3 --workers 6`, all on video. 0 errors (no
    JVM launch crashes this time); 305 s per encoder; **$0.33**.
  - **DINOv3: 2/6** (sheep 1/3, crafting table 1/3; Wilson 95% 0.06–0.79
    each). **V-JEPA 2: 0/6.** The v1 quick check was 0/12.
  - Trial seeds depend only on (eval seed, task, index)
    (`stages/evaluate.trial_seed`), so both encoders played identical
    worlds; sheep #1's first frames match.
  - **Successes checked frame by frame:**
    - DINOv3 crafting #2 (312 steps): the recipe book is open; the 4
      planks go in the 2×2 grid; the cursor hovers on the output ("Crafting
      Table" tooltip) and takes it; the table appears in the inventory.
      Done the intended way.
    - DINOv3 sheep #1 (31 steps): the sheep approaches, the agent hits it,
      and the death animation shows by step 21. The agent then also
      attacks a pig. V-JEPA 2 on the same world walks into the pig, then
      stares at a stone/dirt wall for the rest of the episode.
  - Videos: `outputs/gate_v2_quick_check/{dinov3,vjepa2}/videos/`; frame
    sheets `outputs/gate_v2_quick_check/*.png` (git-ignored).
  - **Reading:** preliminary (3 trials per task). DINOv3 is ahead offline
    and online, which matches the acceptance doc's fail option ("if
    V-JEPA 2 is worse than DINOv3, switch encoders"). The pass decision
    needs the 30-trial evaluation.
  - **Spend so far: about $10.62** (cap $15).
  - **Next, for the user to decide:** the full 30-trial evaluation, either
    DINOv3 only (about $0.9–1.2) or both encoders (about $1.8–2.4).
  - **User's reading of the v2 videos:**
    - The sheep kill looks lucky: whenever the sheep runs around, the agent
      cannot track it.
    - The crafting-table success is noteworthy. After clicking a wrong
      recipe, the agent closes the inventory and reopens it, and on a later
      attempt clicks the crafting-table recipe and takes the table from the
      result box.
    - Cursor movement is still stochastic, and performance is still lacking
      in both tasks.
  - Online evaluation uses JARVIS-VLA's protocol: one fixed world seed
    (19961103) and spawn point for every trial. Trials vary only the sheep
    offset, the plank count and the policy's sampling. Nothing in it comes
    from the training data (human VPT recordings, no seeds). A
    random-worlds variant was offered as an optional extra.
- **2026-10-12: decision (user): drop V-JEPA 2; continue with DINOv3
  only.** Grounds: DINOv3 ahead on every offline metric and 2/6 against
  0/6 in the quick online check (the acceptance doc's fail option). The
  30-trial evaluation is postponed until after the first improvement (the
  checkpoint is cached). The user asked to combine the next improvements to
  save time, and proposed a diffusion or flow-matching action head (under
  research).
- **2026-10-12: plan for the next round (decided with the user):**
  - **Data:** add all ~5,850 remaining GameWAM kill clips (6,755 across 59
    mobs; we used 904). Six random sheep training clips were inspected
    first: 4 of 6 show approach and chase in the 4.4 s before the kill
    (50–280° of total turning), so tracking examples exist, but few.
    Longer windows cut from raw VPT recordings (the metadata has
    `raw_file_name` and `event_anchor_time`; segments are about 115 MB of
    mp4 plus 85 MB of jsonl) are deferred: they need cursor compositing,
    no-op skipping and action conversion.
  - **Hardware:** A100 80 GB for extraction and training (no benchmark, at
    the user's request). Target about 10 min per stage.
  - **Experiments, in parallel:** (1) factorised discrete camera head
    (pitch and yaw, 11 bins each) at camera temperature 0.5; (2) flow-
    matching camera head with noise scale 0.5; (3) the same flow head at
    1.0. Buttons stay at temperature 1.0. This takes 2 trainings, since
    temperature is evaluation-only. The proposed control arm (current head
    on the new data) was declined.
  - The camera head is also the cursor head (one mouse action), so the flow
    head covers both.
  - **Budget:** gate cap raised to **$17** (user, 2026-10-12).
  - Correction: the pink animal in the DINOv3 sheep video may be the sheep's
    damage tint rather than a pig; training clips show the same pink
    tint on hit sheep. Success is scored by the sheep-kill statistic either
    way.
- **2026-10-12 (camera-heads round: built and checked locally):**
  - New code:
    - `camera.py`: tables from MineStudio, mu-law encode/decode, bins;
    - `objectives.py`: losses and validation metrics per head;
    - `policy.FlowCameraHead`: rectified flow over each step's 4 ticks ×
      (pitch, yaw), MLP velocity network, Euler sampling with the noise
      scaled by the camera temperature;
    - `stages/supplement.py`: added clips, direct downloads with 429
      handling;
    - `stages/labels.py`: continuous camera degrees per extracted step.
    - Training reads several extract results; the agent decodes each head;
      `EvalConfig.camera_temperature`; A100-80GB for extraction (16 cpu)
      and training (200 GiB); orchestrator `camera_heads_round`.
  - **Cached results stay valid:** the prepare, pack and DINOv3 extract keys
    recompute to `64a7f8ab…`, `ec62f86f…` and `b9ddf4c6…`. The
    orchestrator refuses to run if the extract key changes.
  - **Checks:**
    - camera tables equal the codec on 2,000 random moves;
    - a flow head learns a known target (deterministic samples within
      0.08);
    - labels reproduce every stored class end to end, and a corrupted
      class is caught;
    - agent decoding per head;
    - wrappers for `train` and `camera_labels`.
    - **40 tests pass.**
  - Real data:
    - the supplement selects **5,851 clips** (715 validation, 57 new
      events, 140k steps, 82.8 GB);
    - a live download through the new downloader worked;
    - Modal accepted an A100-80GB with 200 GiB (check app
      `ap-K3hTo3K7cy8bVNsyNHPNlP`, about $0.04).
  - Supplement extraction uses 4 shards: fixed costs per shard make 8
    about $0.7 dearer.
  - **Estimate:**
    - supplement and pack about $0.1;
    - extraction about $1.5;
    - labels about $0.03;
    - two trainings about $2.1;
    - three quick checks about $0.5.
    - Total about $4.3, bringing spend to about $14.9 (cap $17).
- **2026-10-12 (camera-heads round, first launch failed; relaunched):**
  - App `ap-yvrrZ7sleJAfNgoKvac4rW` stopped after about 3 min, costing
    about $0.02. Cause: the Hub returned a 504 Gateway Timeout for one
    parquet. The downloader retried only 429 and transport errors, so one
    file stopped the supplement. Modal could not reconstruct the remote
    exception locally (it reported a confusing "could not deserialize"
    error).
  - Fixes: retry 408/425/5xx with backoff; commit downloaded files every
    60 s, so a failure keeps them. A test covers 504 → 429 → redirect
    (with no token sent to the storage host). 41 tests pass.
  - Relaunched the same approved round.
- **2026-10-12 (camera-heads round result, app `ap-8rw28BUEXMraMUG2mZbiTv`):**
  - **Cost $3.88** (round) + $0.06 (failed first launch, memory check).
    **Spend so far: about $14.56** (cap $17).
  - Stages:
    - supplement: 5,851 clips, 417 s, 9,941 files, no 429s;
    - pack: 135 s;
    - extract: 4 A100 shards, 502 s, $1.34, 0 skipped. GPU about 50%
      busy: decoding on 14 workers now limits, not the GPU;
    - labels: both results, every class reproduced, about 35 s each.
  - **The coordinator was preempted** and restarted on the same input. Its
    restart cancelled the two running trainings (1 epoch lost each, about
    $0.4). Fixed for future runs: coordinators are now `nonpreemptible`
    (3× CPU and memory price, about $0.06/h), and training commits its
    state every epoch, so a preempted training resumes.
  - The restarted factorised run reproduced the cancelled run's epoch 0
    (validation loss 6.86207 against 6.86231).
  - **A100 training: 0.43 s/step against 1.68 on the L4 (3.9×).** 5 epochs
    (795 steps) took 400–530 s after a 120–150 s load of 163 GB.
  - Offline, best checkpoint, on the gate's own held-out target clips (same
    clips as the earlier joint-head runs):

    | | Joint (earlier, 15 ep, old data) | Factorised (new) | Flow (new) |
    |---|---|---|---|
    | Crafting-table camera acc | 0.185 | 0.170 | 0.010 (deterministic) |
    | Crafting-table camera MAE | — | 1.18° | 1.24° |
    | Sheep camera acc | 0.086 | 0.074 | 0.026 |
    | Sheep camera MAE | — | 2.23° | 2.20° |
    | Sheep button acc | 0.276 | 0.263 | 0.267 |

    The flow head's accuracy falls with training (0.039 to 0.020): its
    deterministic output undershoots and lands in the "no move" bin. Its
    error in degrees is about equal to the factorised head's.
  - **Online (3 trials per task, all on video):**
    - factorised at camera temperature 0.5: sheep 1/3, crafting 0/3;
    - flow at noise 0.5: 0/6;
    - flow at noise 1.0: 0/6.
    - Earlier joint head (old data, 15 epochs): 2/6.
    - The launch crash (`ld-linux` SIGBUS) hit 3 instances; all retried.
  - **Videos** (`outputs/heads_round_quick_check/`):
    - factorised sheep #0 (58 steps): the sheep, hit, flees uphill; the
      agent keeps it centred for about 20 steps and kills it. This is
      tracking a moving target;
    - flow crafting #0 (noise 0.5): the cursor barely moves, staying near
      the player figure. The agent closes and reopens the inventory once,
      and never touches the planks. Small, timid moves rather than jitter;
    - flow sheep #1 (noise 1.0): wanders, then opens the inventory twice
      in the sheep task.
  - **Reading:** no arm beats the earlier joint-head policy offline or
    online. 3 trials per task cannot separate them. The comparison is
    confounded by the shorter training (795 steps against 1,185) and by
    the new data mix: the target tasks are now a smaller share. The flow
    head as built makes timid moves.
- **2026-10-12 (camera predictability analysis, free; `scripts/camera_predictability.py`):**
  - The user asked whether one policy struggles to do both tasks, and what
    most likely causes the poor camera prediction.
  - The policy is one multi-task, task-conditioned policy, trained on every
    selected event. This round's data mix: kill clips 59%, crafting 23%;
    each target task is 2.8%.
  - Labels of the 656 held-out clips, moved ticks only:

    | Predictor | All | Crafting table | Sheep |
    |---|---|---|---|
    | Previous tick's move (oracle) | 18% | 25% | 13% |
    | Previous step's last tick | 10% | 15% | 6% |
    | Policy (gate DINOv3, joint head) | 10% | 19% | 9% |
    | MAE, "never move" | 1.88° | 1.28° | 2.28° |
    | MAE, policy (factorised head) | — | 1.18° | 2.23° |

    - 31–38% of the motion energy is tick-to-tick within a 0.2 s step, so
      unpredictable from 5 Hz frames. Exact per-tick bin accuracy has a low
      ceiling.
    - Step-total turning autocorrelation is 0.3–0.4.
  - **Reading:**
    - Jitter comes from sampling 4 independent per-tick moves from a wide,
      human-like distribution.
    - The fixable deficit is direction skill: on sheep the policy barely
      beats "never move".
  - **Proposed (awaiting the user):**
    - A: a step-level camera head (each step's total move, executed
      smoothly);
    - B: single-task sheep and crafting policies;
    - D: direction metrics for the existing checkpoints and a task-token
      ablation;
    - in one launch, about $0.9.
    - C (more aiming data) is the next lever if direction stays weak.
- **2026-10-12 (discussion: RL, VPT, where a GNN helps; nothing launched):**
  - **RL:** advised against for now. Behavioural cloning is starved of
    data (about 23 min per task against VPT's 70k h), not capped. RL needs
    a competent behavioural-cloning prior: VPT's RL from scratch "barely
    achieves any reward", and its fine-tuning took 6 days on 80 GPUs plus
    56,719 CPUs (16.8B frames). Our harness runs about 8 ticks/s per
    container including launches, so 1M ticks would cost about $65.
  - **VPT as the controller** leaves no internal routing for a GNN.
    Options discussed: (A) a GNN planner over the recipe graph. It is weak:
    search solves recipes exactly; a learned edge (controller reliability)
    needs many rollouts. (B) a GNN adapter into VPT. (C) our own policy
    with a GNN router, plus more data.
  - **The policy is told its task:** a learned event-ID token (not
    language) with 10% dropout. Open checks:
    - whether the policy uses the token (correct / none / wrong-token
      ablation, a few cents);
    - a semantic text task embedding as a possible improvement.
  - **Course novelty requirement, verified in the instructions:** "not
    enough to simply apply an existing GNN model to a new dataset … some
    form of novelty (e.g. developing a new GNN method … improving on
    existing methods in a non-trivial way) **or comprehensive analyses**
    (e.g. ablation studies, comparison between multiple model
    architectures)."
  - **GNN placements, ranked:**
    1. GUI slot graph: slots as nodes, choose the next slot to click,
       then move the cursor to it. Novel; targets the crafting failure;
       labels from GameWAM's cursor state.
    2. GNN router variants over the 18×32 patch grid against the
       transformer, at several data sizes (the analysis route).
    3. An entity scene graph (risky).
  - **Proposed, awaiting the user:**
    - a learning curve: the base recipe on 1/8, 1/4, 1/2 and all of the
      training players, with step-level direction metrics, about $1;
    - plus the task-token ablation.
  - **The user has a new idea for incorporating GNNs** and will raise it
    after compacting.
  - Spend so far: about $14.56 (gate cap $17).
- **2026-10-12 (discussion: System 2 task graph from Qwen3.5; nothing launched):**
  - The user's idea: Qwen3.5 every 0.5–1 s reads a text memory and the video
    since its last call, and writes a task graph (text nodes embedded by
    Qwen3-Embedding, plus a vision node and an action node; edges; updated
    memory). A graph transformer runs over it at every System 1 step, and
    the action node feeds the action heads. Training graphs are generated
    offline, with future video in the prompt.
  - Critique given:
    - **Data mismatch:** GameWAM clips are 4.4–4.8 s windows ending at the
      event, not whole episodes, so the memory rollout covers about 4
      calls. The two target tasks are short-horizon.
    - **Measured deficit is direction skill,** which text nodes carry only
      if they hold spatial information.
    - **Future video in training prompts leaks the labels.** Test-time graphs
      come from a causal prompt, so the policy learns to rely on
      information it will not get.
    - A single pooled vision node would discard the 576 patch tokens.
    - Free-form LLM edges over a handful of nodes are probably no better
      than full attention.
  - Facts checked:
    - Qwen3.5-4B: Apache-2.0, thinking on by default, video input,
      RefCOCO 88.1 and ScreenSpot Pro 60.3; vLLM support needs a recent
      build.
    - Qwen3-Embedding comes in 0.6B, 4B and 8B (no 0.5B).
    - ROCKET-1 trains on hindsight masks (the interacted object at the
      screen centre, tracked backward with SAM-2) and uses Molmo points
      at test time.
  - Proposed: a grounded, typed variant; a cents-scale Qwen3.5 grounding
    and throughput probe first. Awaiting the user.
- **2026-10-12 (System 2 graph, follow-up discussion; nothing launched):**
  - The user agreed with the revisions: a grounded and typed graph, causal
    training prompts, all DINOv3 tokens kept, and a stage-0 probe first.
  - **Aligning causal graphs with the demonstration** (proposed): sample K
    graphs causally and keep the one that the clip's future confirms.
    - The checks are objective, not an LLM judge: the interacted object is
      found by tracking it backward from the event frame (ROCKET-1); the next
      clicked slot comes from the cursor and click labels.
    - This leaks at most log2(K) bits per call. Measure it offline: the
      selected graph against a random candidate.
    - Ablation: snap the target node's point to the hindsight mask
      (ROCKET-1 style).
  - **SAM** (proposed role): Qwen points, then SAM 2 turns the point into a
    mask and tracks it at 5 Hz. The mask defines the entity-to-patch edges.
    The same tracker, run backward, provides the alignment check.
    - Not proposed: feeding SAM proposals to Qwen as Set-of-Mark. Reportedly
      it does not transfer to open-source VLMs, and Qwen3.5 grounds
      natively. The stage-0 probe can test it.
    - SAM 3 (text-prompted) is an alternative to test.
  - The cache holds only the 576 patch tokens; CLS and registers were
    dropped (`encoders.py:108`). Proposed instead: a learned virtual global
    node, with no re-extraction.
- **2026-10-12 (System 2 graph: novelty and the full-attention question; nothing launched):**
  - Novelty against ROCKET-1/2 and Compose by Focus is now recorded in
    research/model-architecture/graph-evidence.md.
  - **Grounding a target is ROCKET's contribution, not ours.** Ours would
    be:
    - several typed, grounded nodes with memory, written by a VLM;
    - menu targets;
    - causal annotation with bounded hindsight selection;
    - **the comparison of how the graph's information is fused**.
  - **Proposed decisive experiment:** the same information fused three
    ways, at two or more data sizes:
    - as features under full attention (ROCKET style);
    - as an attention bias (soft structure);
    - as hard edges (GNN);
    - plus no-structure and random-edge controls.
    - It can run first on hindsight masks, without Qwen, which is cheap.
- **2026-10-12: spend cap raised to $30 cumulative (user).** The $50
  project ceiling is unchanged. The user asked for the System 2 ideas to be
  laid out as experiments, critiqued and adjusted, before feature
  planning and implementation.
  - Facts checked:
    - DINOv3's own video-segmentation evaluation propagates labels by
      patch-feature cosine kNN in a spatial neighbourhood (arXiv
      2508.10104, App. D.5), the tracker proposed here;
    - transformers ≥ 5.2 supports Qwen3.5 natively (secondary source),
      and the image has 5.19;
    - the single Modal image pins torch 2.8.0 (MineStudio), so PyG must
      work with torch 2.8: check locally.
- **Next** (as of 2026-10-12; item 1 is done, see the pilot entry above; awaiting the user's scope decision):
  1. **Done: the pilot** (about $0.20, 15 min hard stop):
     - write `scripts/modal_pilot.py`, following `scripts/modal_probes.py`:
       - run `extract_shard` for `FeatureConfig(encoder="dinov3_vitl",
         n_shards=64)`, shard 0 (about 90 clips), against prepare key
         `64a7f8ab…`;
       - then a short training run on that shard (`train.run`, a few
         epochs).
     - Measure seconds per clip (extract) and per optimiser step (train),
       GPU utilisation, peak memory, and Volume write time.
  2. From the pilot, give a measured cost for both encoders (extract
     n_shards=8, train, quick evaluation). Then the user decides the scope
     (raise the gate cap, or DINOv3 first).
  3. Then `gate_offline` (both encoders, if approved), then `gate_online`
     with `--trials 3 --workers 6` first.
  - Open follow-ups:
    - stagger evaluation launches (concurrent JVM native crashes);
    - commit `train`'s `state.pt` per epoch (needs a commit hook);
    - basedpyright baseline; jaxtyping;
    - the feature-cache alias work is superseded by the v2 re-extraction.
