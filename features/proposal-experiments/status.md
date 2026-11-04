# Proposal Experiments: Status

Dated entries, newest last. The canonical plan is [index.md](./index.md).

- **2026-11-03 (plan decided with the user; built and checked locally; $0,
  nothing launched):**
  - **The plan** is in [index.md](./index.md):
    - experiments 1–5 and their (a) ablations, from the proposal;
    - 600-tick evaluations;
    - every arm trained on the current code;
    - $40 of the teammate's credits, the rest the user's.
  - **How the plan was reached.** The quotes, from the old runs' records:
    - all 12 arms the proposal implies, evaluated to 300 ticks: about
      $110–135 (too much, said the user);
    - 9 arms at 300 ticks: about $62–76;
    - 9 arms at 600 ticks: **about $84–98**, which the user chose;
    - training $33–47 in every case. A Qwen evaluation of 60 trials cost
      $5.81 and $6.37 at 600 ticks (E5's structure tests); 54–58% of the
      simulated ticks fall within 300.
  - **Built:** see [review-guide.md](./review-guide.md).
    - Views `none`, `full_phrases`, `full_json` and `commands_json`.
    - The JSON document and its token vectors.
    - Arms `qwen_gat` and `qwen_json`, each matched to B's parameter count.
    - Evaluation without Qwen for the `none` view.
    - The experiment table and its launchers.
    - The copy to the teammate's Volume.
    - The inventory of both workspaces.
  - **Measured (free):**
    - **JSON document lengths** over stage 3's 66,361 training ticks with a
      graph (`scripts/json_lengths.py`):
      - full view: triples mean 259, 99th percentile 528, max 989 tokens
        (objects with keys: 422, 862, 1,494);
      - commands view: mean 71, max 437;
      - hence 2,048 positions: no training document is cut.
    - **The GAT and edge labels:** 38% of Qwen's own edges arrive alone at
      their target (every 5th tick of the full table), where a GAT's
      attention cannot weigh the edge's label (index.md, interpretation 4).
    - **Parameter counts** of the graph module (d 512, 8 heads, 4 rounds):
      - B 36,250,624;
      - A 36,248,584;
      - GAT 36,252,664;
      - JSON 36,247,560.
  - **Checks:**
    - **New tests:**
      - views (`tests/test_graph_views.py`);
      - JSON document (`tests/test_json_document.py`, including a slow
        check with the real tokenizer);
      - arms (`tests/test_qwen_fusion.py`: GAT edge-label property,
        parameter counts, JSON token order);
      - no-Qwen and JSON evaluation paths (`tests/test_live_graphs.py`);
      - the table (`tests/test_proposal.py`);
      - inventory copies (`tests/test_e5_compare.py`).
    - **End to end:** every arm and view of the table trains on synthetic
      features on the CPU (`tests/test_train.py`, slow; 11 passed). This
      needed MineStudio's Python package and its pure-Python dependencies
      installed in the local environment only; nothing was committed for
      them.
    - **Full suite:**
      - Before MineStudio's packages were installed: 308 passed, 7 failed,
        3 skipped. The same 7 failed on the code before these changes, for
        want of those packages.
      - With them: 385 passed, none failed (41 deselected: the slow,
        simulator and GPU tests).
      - Ruff check and format are clean on every changed file.
    - **The copy script, free:** run on test 1's training run, which was
      copied by hand in October, all six files read back as "already
      there" (SHA-256 compared).
    - **The inventory now reads both workspaces:**
      - 129 directories (125 the user's, 4 the teammate's);
      - the teammate's 4 are the October copies, listed as copies and not
        counted;
      - total still $120.66.
  - **Next:**
    - the user reviews the modules (review-guide.md);
    - then, for each paid launch: a quote, its expected outputs written
      here, and the go-ahead.
- **2026-11-03 (every evaluation keeps all the data a later analysis needs;
  $0):**
  - **Asked by the user:** are all 30 trials on video, and is everything a
    later analysis could need captured, at no added cost?
  - **Videos:** yes. `proposal.EVALUATION` asks for 30 videos per task, so
    every trial is recorded. Checked on test 1's evaluation, whose Volume
    folder holds all 60.
  - **Gaps found and closed** (index.md, "What each evaluation records"):
    - **Steps:** each decision step logged only the camera and the shares of
      attack, forward and inventory. It now also logs every tick's whole
      action, and the policy's sampled button class, its probability and
      entropy, and the camera distribution's entropy and top probability.
    - **World:** nothing the simulator reports about the world was kept.
      Deaths by the zombie had been counted only by watching videos. Now
      `world.jsonl` holds position, view, health, the held item and the
      game's statistics (kills by mob, blocks mined, damage, deaths) at every
      step.
    - **Frames:** the policy's exact inputs were not kept; the mp4 is lossy.
      Every decision step's frame is now kept losslessly, so the policy can
      be replayed later on exactly what it saw.
  - **Measured:**
    - **Frame storage:** a full 150-step trial is 45 MB and 1.5 s at deflate
      level 1 (42 MB and 3.4 s at NumPy's default), from an October video.
      At the 5,803–7,005 decision steps E5's evaluations took, that is about
      2 GB per evaluation.
    - **Cost:** the saving runs on a thread during the next game's launch,
      so it adds no wall time.
  - **Checks:**
    - new `tests/test_worker_recording.py` (6 tests);
    - the coordinator test extended (world.jsonl, the new step fields,
      results.jsonl without the world);
    - full suite 391 passed;
    - ruff clean.
  - **Not verified:** the `info` fields at runtime, because no game can run
    in this container (Java 21; the game needs 8). Expected outputs for the
    first evaluation: every `world.jsonl` row has `pos`, `pitch` and `yaw`,
    and the sheep and zombie kills show in `kill_entity`.

- **2026-11-03 (storage checked; read-only, $0):**
  - **The user's Volume** (`mcgnn-data`, workspace `nicbk`): 420.1 GiB in
    73,869 files.
    - By folder: `results` 298.9 GiB, `e5/samples` 69.9, `hf-cache` 27.0,
      `gamewam` 14.0, the rest under 10.
    - Free tier: 1 TiB a month, then $0.09/GiB-month (modal.com/pricing,
      checked 2026-11-03).
    - Volumes have no fixed capacity (modal.com/docs/guide/volumes). A
      Volume v1 has a hard limit of 500,000 files; the version of this one
      is not shown by `Volume.info()`.
  - **The teammate's Volume:** 0.5 GiB in 12 files (the October copies).
  - **What the experiments add**, from E5's runs:
    - a training run is 0.86 GiB (B's: policy and checkpoint), so 9 make
      about 8 GiB;
    - an evaluation is 0.16 GiB (test 1's: videos and logs) plus about
      2 GiB of frames;
    - in all, about 28 GiB on the user's Volume if every evaluation ran
      there.
    - The teammate's would hold about 33 GiB: Qwen's weights (18 GiB), six
      copied policies, and six evaluations.
  - **About 450 GiB after the experiments: within the free 1 TiB.** About
    1,200 new files.
- **2026-11-03 (the user's review, first round: experiment 1 rebuilt, every
  parameter used, JSON labels numbered; $0):**
  - **Success** counts within the 600-tick episode (user). The code already
    did this (`successes`); `proposal.EVALUATION`'s comment read as if only
    kills by tick 300 counted, and is reworded.
  - **Experiment 1:**
    - **Problem (user):** as first built, arm A's module with no Qwen node
      left 16.8M of its 36.25M parameters unused.
    - **Rebuilt as the user described:** another transformer over the same
      patches, after the shared 2-layer patch transformer, its output in the
      graph module's place (`patch_fusion.PatchTransformer`).
    - **Parameters:** 36,252,176, every patch updated each round.
  - **Unused parameters in every module, found by a new test** (every
    parameter must get a gradient):
    - the last round updated Qwen's nodes (or the patches), which nothing
      read afterwards; in E5's B that was 5.0M of 36.25M;
    - the dense arms created edge features they never read (0.53M).
    - `PolicyConfig.used_parameters_only` (on for new training; off for E5
      checkpoints, which keep loading) builds only used parameters. Every
      module is matched to E5's B count, 36,250,624: the patch transformer,
      plain transformer, JSON and GAT modules are all within 0.02%, every
      parameter used.
  - **Belief → command edges** (user's question), counted over the training
    ticks:
    - belief → belief 55.0%, belief → command 26.6% (`calls_for`,
      `guides`), command → command 18.3% (arguments), command → belief 0;
    - the parser reverses links written from a command into a belief.
  - **JSON:**
    - nodes sharing a label are numbered (user; 7.0% of training ticks have
      such a pair);
    - an example document is in index.md.
  - **The JSON arm's token inputs:** to become Qwen3-Embedding's contextual
    states for every token, plus the `<|endoftext|>` summary state (user;
    not built).
    - Measured: the final-layer states of 8 documents have norms 94 to 125
      (no outliers), against 1 for the L2-normalised vectors every other
      arm reads.
    - Whether to normalise the token states awaits the user.
  - **Review guide:** Part A now gives every experiment's architecture,
    step by step, with its code.
  - **Checks:**
    - full suite 401 passed;
    - every arm and view of the table trains end to end on the CPU (slow
      tests, 11 passed);
    - the real-tokenizer JSON test passes;
    - ruff clean.
- **2026-11-03 (the user's review, second round: JSON token vectors built;
  $0):**
  - **Experiment 1's output** (user's question): one vector per step, the
    action token's, the same shape every module gives the action heads. The
    heads read no patch vectors directly in any experiment; each module reads
    the router's patch outputs itself. No change was needed; the review
    guide now says so.
  - **The JSON arm's token vectors** (user: post-processed as the other
    arms' Qwen embeddings are):
    - every token's final hidden state in Qwen3-Embedding over its whole
      document, L2-normalised, in float32: the recipe of `embed`, at every
      position;
    - the summary token (`<|endoftext|>`, appended by the tokenizer) is the
      last node.
    - **Built:**
      - `text_embedding.document_tokens` and `Embedder.token_states`;
      - `graphs/json_vectors.py`;
      - `batch.qwen_row` and `to_device`'s `node_vectors`;
      - training's `node_vectors.npy`;
      - `e5_graphs`, which writes it for a JSON view (timeout raised to
        90 min);
      - the per-tick embedding in live evaluation.
    - The JSON arm no longer has type or kind inputs.
  - **Checked with the real model** (slow test):
    - the summary token's vector equals `embed` of the document (within
      1e-4);
    - every vector has unit length;
    - one token string gets different vectors in different documents.
  - **Resources:**
    - the JSON arms train with 48 GiB more memory (288 GiB), to hold the
      full view's 35 GB of vectors beside the features (`e5_train_resources`;
      about +$0.40 an hour);
    - every training run's hard stop is now 3 hours (it was 2), for the
      heavier experiment-1 and JSON modules;
    - the Volume will hold about 45 GB more (full and commands views), still
      within the free 1 TiB.
  - **Feed-forward widths at the matched count**, last round trimmed: patch
    transformer 4,464, plain transformer 4,317, JSON 4,244, GAT 2,962. Every
    module is at 36.25M within 0.02%.
  - **Checks:**
    - full suite 402 passed;
    - every arm and view trains end to end on the CPU (slow, 11 passed), the
      JSON arms on per-token vectors;
    - ruff clean.

- **2026-11-03 (the user's review, third round: CLS token, GPS fabrics for every
  experiment, structure for experiment 5; built and checked locally; $0):**
  - **Decided by the user** (index.md, "Decisions"):
    - DINOv3's CLS token, extracted over the existing training data, is the
      base transformer's first token;
    - every fabric is PyG's `GPSConv`;
    - experiments 2–3a read the graph's nodes and edges as tokens, with no
      connectivity and no positional encoding;
    - experiment 5 is the same graph transformer told the structure:
      `GINEConv` local message passing, random-walk and Laplacian encodings,
      distance, direction and path-encoding attention biases, all in
      experiment 5 only;
    - no GAT.
  - **Built:**
    - `features/cls.py`, `stages/cls_extract.py`, and the CLS functions in
      `modal_proposal.py`;
    - the CLS through training, the policy and the agent;
    - `graphs/structure.py`, and the encodings in tables and batches;
    - `fabrics/` (layer, tokens, patches, graph, inputs);
    - E5's `qwen_fusion` restored to its trained form;
    - the retired modules removed: `patch_fusion`, the GAT and JSON arms in
      `qwen_fusion`, `used_parameters_only`.
  - **Checks:**
    - **The cached features' keys are unchanged** (b9ddf4c6, 812311e6,
      5f1cae0f, recomputed from the code): the extraction stage's code is
      untouched.
    - **Every fabric** is at E5's B count (36,250,624) within 0.01%, every
      parameter used (gradient test).
    - **The wiring known answer:**
      - experiment 2's fabric cannot tell "attack → sheep, avoid → zombie"
        from the swap; experiment 5's can;
      - order invariance without positional encodings;
      - micro-batch slices equal their steps collated alone.
    - **Encodings, known values:**
      - a – e – b path: distances 2 and 1, all four directions, the path
        through e;
      - return probabilities 1/2 at a and 1 at e at step 2.
      - 3.2 ms a tick, about 3.5 min for the full table; 32 tokens a step on
        average, 63 at most.
    - **The CLS stage on fakes:**
      - stored row for row;
      - refuses another clip order and a cache of other frames, writing
        nothing;
      - a finished shard is skipped.
    - **Full suite:** 409 passed. **Slow tests:** 20 passed, including every
      arm and view training end to end with the CLS (experiment 5 with
      encodings), and the evaluation coordinator running experiment 5 live.
    - Ruff clean.
  - **Found and fixed on the way:**
    - PyG's `GPSConv` builds its local norm even without a local conv; it is
      no longer built there.
    - The step log rounded probabilities to 4 decimals, logging an untrained
      policy's chosen-button probability (below 1e-4 among 8,641 classes) as
      0. It now keeps 4 significant figures.
  - **Quote for the CLS stage** (not launched):
    - one A100-80GB container per extraction shard, as the extraction used
      (14 shards: 8, 4 and 2);
    - the same decoding and encoding as the extraction, which cost $1.58,
      $1.34 and $0.51 by its records: **about $3.40**, about 10 min wall
      time;
    - hard stop 30 min per shard;
    - storage about 0.3 GB.
  - **Expected outputs:**
    - `n_steps` 136,341, 140,377 and 44,905;
    - `patch_values_equal_share` of 1.0 on every shard (the same GPU type and
      batches);
    - the stage stops itself below 0.99.

- **2026-11-03 (critical review after compaction; $0, nothing launched):**
  the agent's own reading of the fabrics and encodings, and a second
  reviewer's reading of the CLS, training, launch and evaluation code.
  - **Fixed:**
    - **Experiment 5's encodings were built about 25 times slower than
      measured before.**
      - Torch's 4 CPU threads contend on each tick's tiny matrices:
        `AddRandomWalkPE` took 61 ms a tick with 4 threads and 0.5 ms with 1.
      - Over the full table (66,653 ticks) that would have run past
        `e5_graphs`' 90-minute hard stop. The earlier 3.5 min was measured
        where torch had one thread.
      - Now `graphs.structure.encode` runs torch on one thread. The full
        table's encodings built in 4.0 min (201 MB saved).
    - **The CLS stage raised only after encoding a whole shard.** It now
      stops at the first clip that differs from the extraction's, and right
      after the checked batches if the patches differ (a test counts the
      encoder's calls).
    - **Experiment 5's tables re-embedded their texts.** They now reuse the
      plain table's vectors, after checking that every other array is equal
      (`e5_graphs`, `texts_from`).
    - **The JSON views' key did not cover `graphs.json_vectors`.** An edit
      there would have reused stale token vectors. It is now in the key, for
      JSON views only.
    - **The training coordinator's stop (4 h) did not cover the table builds
      that come before the trainings** (up to six, one after another). It is
      now the trainings' stop plus 3 hours.
    - **The evaluation's libraries are checked against its training run's**
      (torch, transformers, numpy, PyG, now recorded too). The second
      workspace builds its own image, unpinned.
    - **Docs:**
      - experiment 5's MLPs are narrower than 2's, because the counts are
        matched;
      - the JSON document's stated reason for leaving out slot links is
        stale, now marked open;
      - the `none` view's and `json_document`'s references to retired
        modules;
      - the review guide's line numbers.
  - **Open (index.md, Budget):**
    - experiment 1's training time against its 3-hour stop (float32, no
      TF32);
    - pinning the image's versions;
    - slot links in the JSON document.
  - **Left as it is:**
    - **The CLS keys are recomputed from code, as the extraction's are.** An
      edit to one of the files they hash, between the CLS stage and the last
      training, makes `train` refuse with "no completed CLS result" before
      training. It is not silently recomputed. Recording the keys once the
      stage has run would remove this.
    - **The training sign flips draw from torch's global generator, as
      dropout does.** The run is still deterministic for its seed.

- **2026-11-03, night (the user's go-ahead: "go ahead with all the stages";
  up to $50 on the user's workspace and $40 on the teammate's; a run in
  progress may pass its threshold, but no new run starts past it):**
  - **Images pinned** (`locks/`, commit `b229c2d`).
    - Each image's last layer installs `pip freeze` of the user's cached
      image.
    - The user's images rebuilt with identical packages (203 and 204).
    - The teammate's image now has all 203 at the same versions, plus 6
      unrelated extras (httpx, uv and similar).
  - **The teammate's workspace:** Qwen3.5-9B fetched (19.3 GB, $0.005); both
    images built.
  - **The CLS stage, first launch: the alignment check stopped it.**
    - The two A100 extractions re-encoded exactly (share 1.0, largest
      difference 0) and finished: `e438e51e…` (kill supplement) and
      `1b3ec6c9…` (windows).
    - Every shard of the gate clips (`b9ddf4c6…`) matched on about 76% of
      values (largest difference 19–25). Each stopped at its 4th batch.
    - The cause: that extraction ran on an L4. Its shards' recorded costs fit
      the L4's rate, not the A100's; the L4 was the shards' GPU until
      2026-10-12. bfloat16 numerics differ between GPU types.
    - Fix (`09fa425`, `modal_proposal.EXTRACTION_GPUS`): each extraction's CLS
      runs on its own extraction's GPU type. Relaunched for the gate clips on
      L4s.
  - **Graph tables** (`modal_proposal::tables`, all at once):
    - `none` `f50218162dd2b630` (0 texts);
    - `full_phrases` `c4111438658f58f4` (15,112 texts, 33 nodes a tick at
      most);
    - the JSON and structure tables were waiting for L4 capacity ("waiting
      to be scheduled on a GPU_L4 worker").
  - **Micro-batches** (`modal_e5.E5_MICRO_BATCH`, an agent's choice; the
    gradient is unchanged).
    - On the CPU, experiment 1's fabric saves about 105 GB of activations
      per 16 windows, more than an H100 holds. It now runs 4 windows per
      forward pass, and the JSON arms 8.
    - Experiments 2 and 5 save about 27 and 29 GB at 16.
  - **Spend so far today** (Modal billing report): user $1.64, teammate
    $0.05.
  - **The CLS stage, second launch: complete** (`modal_proposal.cls`;
    about $3.45 in all, the stopped A100 attempt included).
    - Every extraction's re-encoded patches equalled the cache (share 1.0,
      largest difference 0).
    - Steps as expected before launch: 136,341, 140,377 and 44,905.
    - Keys: `b025823e…`, `e438e51e…` and `1b3ec6c9…`.
  - **Graph tables, all built** (`modal_proposal::tables`):

    | Table | Key | Notes |
    |---|---|---|
    | `full+structure` | `57125afe8692e93d` | 460 s; equal to `d0ad0ece` but for the encodings |
    | `commands+structure` | `b2efcf18b80dc4b8` | |
    | `commands_json` | `727e67fa8f36aa22` | 1,050 s; longest document 528 tokens |
    | `full_json` | `f52f9cedf6e48422` | 3,118 s, $0.97; longest document 1,014 tokens |

  - **Two failures found on the paid runs, each fixed and tested before
    relaunching:**
    - **Every training died building its policy** (about 4 min each, about
      $1.20 for three).
      - PyG's first import happened inside `torch.device("meta")`, where on
        the images' torch 2.8.0 `torch._dynamo` fails to import. Torch 2.14,
        used locally, does not.
      - Fixed (`fabrics._import_fabrics`).
      - Then the fabric, CLS, live-graph and end-to-end tests were run inside
        the training image itself, and passed. The slowest end-to-end cases
        ran out of the container's time on its CPU.
    - **Experiment 4 crashed in its first validation** (a CUDA illegal
      memory access, about $2).
      - 32 windows of documents up to 1,014 tokens in one forward pass
        overflow a kernel's 32-bit indexing.
      - Validation now runs in training's micro-batches (`stages.train`,
        tested to give the same metrics).
  - **Trained** (`proposal.TRAINED`):

    | Experiment | Best val loss | Wall time | Cost | GPU |
    |---|---|---|---|---|
    | 2 | 5.765 | 36 min | $3.70 | H100 |
    | 5 | 5.758 | 41 min | $4.31 | H200 (Modal's choice for "H100") |
    | 2a | 5.664 | 29 min | $3.01 | H100 |
    | 5a | 5.601 | 32 min | $3.29 | H100 |

    - Every run: 10,119 training and 1,390 validation windows; the
      validation loss falls in every epoch but the last one or two.
    - Experiment 1: 711 s an epoch (about 2.45 h, about $15).
    - Experiment 4: relaunched with the validation fix.
    - Not launched, for the budget: 3, 3a, 4a. Their trainings would pass
      the user's $50 on the user's workspace.
  - **Evaluations: blocked on the teammate's workspace.**
    - Experiments 2 and 5 failed at start-up: Hugging Face refuses DINOv3
      (`facebook/dinov3-vitl16-pretrain-lvd1689m`, a gated repository) to
      the token in the teammate's `huggingface` secret (403, "gated repo").
    - Both apps were stopped; nothing is left running there ($0.38 spent).
    - Not done without the user, since each moves the user's access into an
      account the user does not control:
      - copying the user's token into the teammate's secret;
      - copying the gated weights to the teammate's Volume.
    - The fix that needs neither: the teammate accepts DINOv3's terms on
      Hugging Face with the account whose token is in their Modal secret.
    - Ready for it: 2, 5, 2a and 5a are copied to the teammate's Volume,
      with their tables.
  - **Experiment 1 trained:** best val loss 6.098, 2 h 27 min, $15.27, H200.
  - **Experiment 4 trained:** best val loss 5.825, 1 h 50 min, $12.22.
  - **Experiment 1 evaluated** on the user's workspace, without Qwen
    (evaluation `67e282cd…`, $0.81, 25 min; `proposal.EVALUATED`).

    | Task | Kills within 600 ticks | Within 300 ticks | Wilson 95% |
    |---|---|---|---|
    | sheep | 7/30 | 6/30 | 0.12–0.41 |
    | zombie | 26/30 | 15/30 | 0.70–0.95 |

    - **Checked against the game's own statistics** (`world.jsonl`): every
      success has a kill of the target mob in its `kill_entity` statistics,
      and no failure has one (60 of 60 agree).
    - One zombie trial ended in the agent's death. One sheep trial killed a
      horse instead.
    - This policy has no task signal (interpretation 1). It attacks what is
      near, which the zombie, an attacker, makes easy.
    - The frames are lossless at 360 × 640, one per decision step (38 for a
      151-tick trial), about 50 KB a step compressed. The videos play.
    - `world.jsonl` has position, view, health, food, menu, held item and
      the statistics. `mobs` is empty: the game does not report nearby
      mobs.
  - **Spend at the end of the night** (Modal billing, today): user $51.23
    (the threshold is reached, so nothing more starts there), teammate
    $0.54. Nothing is running on either workspace.
  - **Waiting for the user:**
    - the teammate's DINOv3 access, which unblocks the Qwen evaluations of
      2, 2a, 4, 5 and 5a there (all copied, about $6 each, so about $31 of
      the $40);
    - whether to train 3, 3a and 4a (about $3–12 each, on the user's
      workspace).
  - **2026-11-03, 12:00–13:15 UTC (with the user):**
    - The user put their own Hugging Face token, approved for DINOv3, into
      the teammate's `huggingface` secret: by the agent, after adding the
      allow rule to `.claude/settings.json` at the user's request. A
      container on the teammate's workspace then downloaded DINOv3
      (account `nicolasnicbk`).
    - Evaluations of 2, 2a, 4, 5 and 5a launched on the teammate's
      workspace. 4 and 5a ran first; 2, 2a and 5 waited for L4 capacity
      ("waiting to be scheduled on a GPU_L4 worker").
    - The user authorized training 3 and 3a (user's workspace) and
      evaluating them on the teammate's, and raised the teammate limit to
      $50. Trainings launched 13:15 UTC (keys `3ade494b…`, `781230a4…`).
  - **2026-11-03, 13:05–14:10 UTC:**
    - **The evaluations of 4, 5a and 2 stopped mid-run, about 13:05.** The
      cloud session's container was reclaimed, and with it went the local
      `modal run --detach` clients. 4 had 46 of 60 trials.
    - **Fix:** `scripts/spawn_evaluations.py` spawns the same `e5_evaluate`
      calls on the deployed app (`modal deploy`), which outlives the
      launcher. Each run resumes from the trials finished before (same
      key).
    - All seven evaluations (2, 2a, 3, 3a, 4, 5, 5a) are spawned there.
      They were waiting for L4 capacity at 14:10.
    - **Trained:**
      - 3: val 5.768, $3.41;
      - 3a: val 5.649, $3.06.
      - Both have 10,119 / 1,390 windows and are copied to the teammate's
        Volume.
    - **Spend:** user $57.86 (training is over); teammate $8.70.

## Monitoring the evaluations (2026-11-03, the user: "ensure that you can monitor these jobs and that things just don't stall indefinitely again")

- **Where they run.** On the teammate's *deployed* app `mcgnn-proposal`, spawned
  by `scripts/spawn_evaluations.py`. They do not depend on the session that
  launched them. The call ids are in
  [evaluation-calls.txt](./evaluation-calls.txt), the latest line per
  experiment.
- **Status, one command, free:** `scripts/watch_evaluations.py --calls
  features/proposal-experiments/evaluation-calls.txt` (teammate's keys). It
  reads each evaluation's progress from the Volume: DONE, RUNNING (trials
  so far), STALLED (no trial finished in 30 min), NOT STARTED, and each
  call's state.
- **Checked every hour** by the scheduled task "Watch proposal evaluations"
  (bound to this session), with these rules:
  1. **A failed call** (e.g. its coordinator hit its stop) is spawned
     again. It resumes from its finished trials. Not when the teammate's
     spend has reached its $50 limit.
     - **First check that its evaluation container is gone.** A
       coordinator's death does not always stop its evaluation: on
       2026-11-03, 3's went on running. Two copies would write one
       directory. The progress line has stopped moving, or `modal container
       logs <id>` names the evaluation directory.
  2. **Stalled because Modal has no L4** ("waiting to be scheduled on a
     GPU_L4 worker"): wait. If no evaluation progresses for two checks in
     a row, ask the user whether to switch GPU type. That trades
     comparability with experiment 1's and 4's evaluations, so it is the
     user's decision.
  3. **Stalled with its GPUs running** (no trial for 30+ min): stop it and
     spawn it again.
  4. **Each finished evaluation** is checked against the game's kill
     statistics, recorded in `proposal.EVALUATED` and reported.
  5. **When all are done,** the scheduled task deletes itself.
- **Hard stops** keep a stuck job from billing on: the evaluation 3 h,
  its coordinator 3 h 10 min. A queued coordinator costs about $0.06 an
  hour.
- **2026-11-03 15:05 UTC (hourly check):**
  - **The relaunch did not resume.** `modal_app.evaluate` never passed
    `resume` to `stages.evaluate`, so the second attempts of 4 and 5a
    started at trial 0 and overwrote `results.jsonl`. 42 and 22 finished
    trials were lost, about $5 of the teammate's credits.
  - Fixed: `resume: attempts > 1`, commit `fix(evaluate): resume…`; the
    deployed app is redeployed, and 4 and 5a kept running through it.
  - **For analysis:** in 4's and 5a's evaluation directories, `world.jsonl`,
    `steps.jsonl` and `graphs.jsonl` are opened for appending. They hold the
    first attempt's trials as well as the second's. Take the last entry per
    (task, trial). `results.jsonl` and the record hold the second attempt
    only.
  - **Progress:** 4 at 20/60, 5a at 26/60, both advancing. 2, 2a, 3, 3a and 5
    have waited for an L4 since 13:46: only two evaluations have run at once
    on the teammate's workspace all day.
  - **Spend:** teammate $13.05.
- **2026-11-03 16:03 UTC (hourly check): 4 and 5a evaluated** (teammate's
  workspace, L4 + Qwen; `proposal.EVALUATED`).

  | Exp | Sheep (600 / by 300) | Zombie (600 / by 300) | Deaths (zombie trials) |
  |---|---|---|---|
  | 1 (patches, no Qwen) | 7/30 / 6 | 26/30 / 15 | 1 |
  | 4 (JSON) | 14/30 / 11 | 21/30 / 13 | 8 |
  | 5a (structure, commands) | 12/30 / 12 | 16/30 / 11 | 11 |

  - Each success equals the game's kill statistic for the target, in all
    60 trials of each run (the last `world.jsonl` entry per trial). No
    trial errored; Qwen's ticks had 0 errors.
  - Wilson 95%: 4 sheep 0.30–0.64, zombie 0.52–0.83; 5a sheep 0.25–0.58,
    zombie 0.36–0.70.
  - The records' `cost_usd_est` (4: $11.06, 5a: $9.71) counts from the
    first attempt's start, waiting included, so it overstates. The
    teammate's billed total for the day is $20.73.
  - Now running: 2 (4/60), 2a (2/60), 5 (26/60). 3a has started; 3 is
    queued.
- **2026-11-03 17:01–17:15 UTC (hourly check):**
  - **Every coordinator spawned at 13:46–13:58 hit its 3 h 10 min stop:**
    2 (40/60 trials), 2a (35/60), 3 (1/60), 3a (37/60), and 5 (60/60, no
    record). That stop counted the 2+ hours spent waiting for L4s.
  - **Fixed:** the coordinator's stop is now 12 h 10 min (it only waits,
    about $0.06 an hour). The GPU container keeps its own 3 h stop.
    Redeployed.
  - **Experiment 3's evaluation container outlived its coordinator.** In
    nearly 2 h since 15:21 it had finished one trial: starved, most likely
    of Qwen's GPU. Stopped by hand, so the respawn could not run beside it.
  - **Respawned 2, 2a, 3, 3a and 5** (calls in evaluation-calls.txt). Each
    resumes from its finished trials; 5 only writes its record.
- **2026-11-03 17:25 UTC: the resume fix was still not enough.**
  - 2a's and 3's respawns read their attempt counter as 1: the earlier
    attempts' starts never reached the Volume. Their respawns began at
    trial 0 and overwrote 35 and 1 finished trials.
  - Fixed: an evaluation now always resumes. Its directory is keyed by
    every input, and a finished one returns its record without running.
    Redeployed before 3a's new attempt started; 2's resumed correctly (40
    trials kept).
  - 2a is rerunning all 60 trials (about $6 more).
- **2026-11-03 18:40 UTC: the 30 s windows are under-sampled in training (found; not fixed, by the user's decision).**
  - `stages/train.py` draws **one 16-step window per clip per epoch**,
    whatever the clip's length (`starts = rng.integers(0, clip_steps -
    width + 1)`, unchanged since the initial commit). It was written when
    every clip was a 24-step GameWAM clip; nothing was changed when the
    261 training windows of 150 steps (30 s) were added on 2026-10-14, and
    no decision about their sampling was recorded.
  - Effect over the 12 epochs (simulated with these lengths): a 24-step
    clip has 98% of its steps trained on, each about 8 times; a 150-step
    window has **72%** (5th percentile 59%), each about 1.3 times. The
    windows are 14% of the training footage but 2.6% of the samples.
  - Every proposal arm and every E5 arm trained with the same sampler, so
    the comparisons between them stand; all of them saw little of the
    windows' searching and chasing.
  - A fix (e.g. ⌊steps/16⌋ windows per clip per epoch, tiled from a
    random offset: 1 for a short clip as now, 9 for a 30 s window, so
    nearly every step is trained on once an epoch) changes the training
    data, so it needs every compared arm retrained, and about 21% more
    samples per epoch (261 × 8 extra). The user's decision.
  - **Decided (user, 2026-11-03): not fixed.** The budget is spent on the
    current results, so nothing is retrained for this. It stands as a known
    limitation of every arm's training data, to be stated with the results.
- **2026-11-03 19:00–20:30 UTC: experiment 6 built and checked locally (free; nothing launched).**
  - The design and the agent's interpretations are in index.md, "Experiment 6".
  - **Built:** `fabrics.temporal.TemporalGraphFabric`; the policy's no-router
    path (`qwen_fusion.NO_ROUTER_ARMS`); `QwenGraph.select` (which `graphs` now
    calls) and its node text, type and task fields; each clip's task sentence
    vector in training (`stages.train.add_task_text`) and at evaluation
    (`LiveGraphs.task_text`, set by the agent); `proposal.EXPERIMENTS["6"]`.
  - **Checks with known answers** (`tests/test_temporal_fabric.py`, 11 tests):
    - a change to step 0 reaches steps 5, 10 and 15 and no other; a change to
      step 15 reaches no earlier step;
    - with Qwen's node cut off from the action, neither the patches nor the
      CLS change the action (no skip, no summary start);
    - without a vision link, the patches outside the slot (and the CLS) feed
      the task node; with one, there is no fallback;
    - a step without a task node gets the backup, which reads the task sentence;
    - "the same node" pairs by kind, type and text, within a window only;
    - a patch 4 hops out reaches the action with 4 rounds and not 3;
    - windows batched together equal each alone;
    - the whole policy matches experiment 2's count (60,501,562 against
      60,500,038);
    - every parameter gets a gradient but the single past action's attention
      (index.md, "Found while building").
  - The end-to-end training test (fake data, CPU) and the evaluation coordinator
    test (fake simulators and Qwen) run experiment 6. **The full suite passes
    (471 tests, slow ones included).**
  - Activation memory, timing and the one-batch overfit: index.md.
  - **Before anything is paid:** experiment 6 is not yet run in the Modal image
    (torch 2.8 there, 2.14 here; a torch-version defect stopped every training on
    2026-11-03). Redeploying the teammate's app with this code would also change
    the evaluations' code hashes, so 2a's and 3's (still queued for L4s) would no
    longer resume if respawned after it.
- **2026-11-03 20:40–21:52 UTC: experiment 6 trained on the user's workspace (authorized, unattended).**
  - In-image check first (CPU, about $0.05): experiment 6's tests pass under the
    image's torch 2.8. One unrelated test fails there
    (`test_policy::test_int8_round_trip_is_close_and_keeps_shape`, feature
    quantisation, untouched by this work); experiments 1–5 trained on that image.
  - Deployed `mcgnn-proposal` to the user's workspace; trained through it
    (`scripts/spawn_training.py 6`, call `fc-01M6HJF3ADDDRE0KNHP09516J6`).
  - **Key `f51b12d8…`: best validation loss 5.969 (epoch 12), $6.98, 67 min on
    an H100**, 5.1 min an epoch. Every epoch's losses fell (train 8.31 → 6.03,
    validation 7.04 → 5.97). The quote was $3–6: the GPU runs the 4 step groups
    one after another, so it was slower than the CPU timing suggested; it stayed
    under the $8 stop line.
  - Validation keeps every command (leaky, as every arm's), so 5.97 against
    experiments 2–5's 5.60–5.82 says nothing about the policy.
  - Evaluation spawned on the user's workspace at 21:52
    (`evaluation-calls-nicbk.txt`).
- **2026-11-03 21:57 UTC: experiment 6's first evaluation failed at the start.**
  Qwen's container asked for an H100 and got an H200; its check refused it
  (`asked for H100 but the device is NVIDIA H200`). No trial ran. Two of its
  containers were left up after the failure and were stopped by hand at 22:02.
  The user accepted the H200; the check now takes either (`QWEN_EVAL_GPUS`) and
  logs the device. Redeployed and relaunched.
- **2026-11-03 22:01–22:23 UTC: experiment 6's evaluation, stopped by the user after 8 trials ("This policy does not work").**
  - Relaunched with the H200 fix; Qwen in fact got an H100 (`QWEN_DEVICE NVIDIA
    H100 80GB HBM3`), as every other arm's.
  - **8 of 60 trials, 0 kills:** sheep 0/4, zombie 0/4 (evaluation directory
    `0ac62c05…`, partial; no record). At the other arms' rate (about 40%), 0 of 8
    has a chance of about 2%.
  - Per trial: forward on 68–98% of steps, attack on 31–75%; damage dealt in
    3 of 8 (46, 71 on sheep 0 and 2; 35 on zombie 1); 90–585 taken in every
    zombie trial. Sword held, switched away on part of the steps.
  - Policy certainty against experiment 5's evaluation: button entropy 2.13
    against 2.00 nats, camera entropy 3.70 against 3.34. No sign of inputs
    unlike training; no bug found. Which of the bundled changes (no base
    transformer, the temporal graph, command dropout) is responsible is not
    known: they were changed together, for budget.
  - Cancelled with its containers terminated at 22:23; none left. Videos of
    the 8 trials were sent to the user. The user's billed total for the day:
    $67.15 (training $6.98 recorded; the evaluation's share not yet billed in
    full).
- **2026-11-04 06:13–07:05 UTC: experiment 7 training on the user's workspace.**
  - In-image check: every experiment 7 test passes (the unrelated int8 test fails
    there as before).
  - The beliefs-only table waited over an hour for an L4; cancelled at 06:45 (its
    containers stopped) and relaunched with `GRAPHS_GPUS` (user: "allow another
    gpu"). Built on an A10G: plain table `6d0fd8d0…` (61 s, $0.02), with RWSE
    `e16616a0…` (242 s, $0.08). 66,653 ticks, 11,834 clips, 14,884 texts.
  - Training call `fc-01M6JN1A1VRF5N8BF6AT9KZP6K`. Epoch 1: train 8.11,
    validation 6.89 (leak-free: no command in the graph). 7.25 min an epoch,
    so about $9.7 for 12 epochs, over the $9 stop line and the $6–8 quote; the
    user chose to keep it running (07:05).
- **2026-11-04 08:27 UTC: experiment 7 trained; evaluation started on the teammate's workspace.**
  - Key `e48d7a2c…`: best validation loss 6.082 (leak-free; experiment 1's, which
    reads no commands either: 6.098), $9.62, 90 min of training. Recorded settings:
    `gps_dual`, `beliefs`, 4 rounds, CLS, no command dropout, micro-batch 8,
    60,499,422 parameters, graph table `e16616a0…`.
  - Policy and table copied to the teammate's Volume (SHA-256 checked); the
    teammate's app was redeployed with the current code before the spawn.
- **2026-11-04 08:28–10:03 UTC: experiment 7 evaluated on the teammate's workspace.**
  - **sheep 0/30, zombie 7/30** (by tick 300: 0 and 6); evaluation `aca8aa12…`;
    0 mismatches against the game's kill statistics over 60 trials. Qwen on an H100.
  - First 8 worlds against the others on the same worlds: 1/8 against 4–5/8.
    Moved forward on 3% of steps, pressed hotbar keys on 4% (others 1–2%), and
    held an empty hand on most steps of 6 of 8 trials; button entropy 1.25 (the
    most confident of the arms checked).
  - The user was asked at 09:00 whether to stop it; no answer arrived, and it was
    left to finish (the last ~17 trials cost about $1.5–2).
  - No container left on either workspace.
- **2026-11-04: direction changed.** The user set a new direction: fine-tune the
  pretrained VPT policy with graph-conditioned data, training graphs from the
  local Qwen, evaluation through a cloud model. Recorded in
  [../vpt-graph-finetune/index.md](../vpt-graph-finetune/index.md), with the
  lessons of experiments 1–7 in
  [../vpt-graph-finetune/lessons.md](../vpt-graph-finetune/lessons.md). No run
  of the proposal experiments is pending; nothing is running on either workspace.
