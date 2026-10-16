# Behavioural-Cloning Recipe

Researched: 2026-10-11. Decided: 2026-10-11.

How the policy is trained: behavioural cloning on features from frozen
encoders, cached once (see
[../model-architecture/pretrained-components.md](../model-architecture/pretrained-components.md)
and [../model-architecture/baselines.md](../model-architecture/baselines.md)).
This draft is the **v0 recipe for the feasibility gate and the first
baseline**. Later experiments change only what they test (AGENTS.md,
"Change one thing per comparison").

## Decision

- **Behavioural cloning only.** Reinforcement learning is out of scope.
  ROCKET-3's PPO took 8 A800s, 72 game instances and about 3 days per
  experiment, to go from 7% to 28% average success. The budget buys at
  least 100× fewer environment steps.
- **Preprocessing (revised 2026-10-12, after measurement): resize to
  512×288, keeping the 16:9 aspect, for both encoders.**
  - The first version squashed frames to 256×256 and pooled the tokens to
    4×4 (see "Superseded" below). Measured on held-out menu frames, a probe
    on those tokens located the 16 px menu cursor no better than guessing.
    The gate's policies then moved the cursor and camera almost at random.
  - **Probe**, pass criterion fixed in advance (≥ 80% within 18 px, median
    ≤ 9 px): 512×288 with native 16 px tokens (32×18 = 576 per frame)
    reaches 3.9 px and 94%. 640×368 (about JARVIS-VLA's 644×364) reaches
    3.6 px and 97%. Every variant with 32 px tokens fails (70–77%),
    including JARVIS-VLA's token density.
  - 512×288 is chosen over 640×368: nearly the same accuracy, with 63% of
    the tokens to extract, store and route.
  - The default preprocessors' centre-crop is still avoided.
- **Superseded (first version):** squash the whole frame to 256×256 (VPT
  squashes to 128×128); DINOv2 at 224×224.
- **One feature grid per decision step, the official V-JEPA 2-AC
  pattern.** V-JEPA 2-AC encodes each frame alone, repeated to fill the
  2-frame tubelet, giving 16×16 tokens.
  - Variant to test in the gate: feed the real pair (t−1, t) instead of a
    duplicate, at the same cost.
- **What is cached per step (revised 2026-10-12): every native patch token,
  in 8-bit.**
  - 576 tokens × 1,024 dimensions, int8, with one fp16 scale per token
    (absmax). That is about 0.6 MB per step, about 74 GB per encoder for the
    gate's clips.
  - **No spatial pooling and no PCA.** Pooling to 32 px tokens lost the
    cursor. PCA to 256 dimensions kept 97.4% of the variance yet dropped
    the 18 px accuracy from 77% to 58% in one probe, so it is not used.
    8-bit cost about 1 point.
  - At evaluation, the agent applies the same int8 round trip to the live
    tokens, so they are distributed as in training.
  - Superseded: a 4×4 average-pooled grid plus a mean token (17 × 1024,
    fp16).
  - Evidence and scripts: `scripts/probe_spatial.py`,
    `scripts/probe_resolution.py`, `scripts/probe_compression.py`;
    results in features/feasibility-gate/status.md.
- **Policy, about 25M parameters, ROCKET-2-shaped:**
  1. A projection from 1024 to 512.
  2. A **router**: 2 layers over the step's spatial tokens (576 since
     2026-10-12) plus a task token.
     This is the component the GNN variants replace, against a
     parameter-matched transformer or MLP.
  3. A 4-layer causal temporal transformer (d=512, 8 heads).
  4. VPT's action heads (8,641 button classes plus 121 camera classes),
     shared across 4 per-tick queries.
- **Decision rate and context:**
  - The policy decides at 5 Hz and predicts a 4-tick action chunk, which
    is executed without re-planning.
  - Context is 24–32 decision steps (about 5–6 s), matching the ~6.4 s
    (128 frames at 20 Hz) every prior Minecraft policy used.
- **Loss, following VPT:**
  - per-tick cross-entropy on buttons;
  - camera cross-entropy **masked when the camera is idle**;
  - runs of 3 or more consecutive no-op ticks dropped, if the data
    release has not already done so;
  - the task token dropped with p=0.1, as in STEVE-1.
- **Optimisation:**
  - AdamW, learning rate 3e-4 (this project's choice for a small model
    trained from scratch; VPT fine-tuning used 1.8e-4);
  - weight decay 0.04, 500 warmup steps, cosine decay to 10%, gradient
    clipping at 1.0;
  - batches of 64 sequences, about 30 epochs, early-stopped on held-out
    action log-likelihood and top-1 accuracy.
- **Precision:** bf16 autocast on the L4. On free T4s, fp16 with
  GradScaler, because the T4 has no bf16. Run V-JEPA 2 in fp16 on a T4
  only after checking its features match fp32 (cosine similarity on 100
  frames).
- **Mechanics:**
  - Plain PyTorch, a few hundred lines; no training framework.
  - Cached features are stored as one memory-mapped `float16` array plus
    an index of episode boundaries.
  - A checkpoint is saved every ~5 min to a Modal Volume, holding model,
    optimiser, scheduler, RNG and data cursor. Modal GPU functions can be
    preempted and restart on the same input, so the entry point resumes
    automatically.
  - Feature extraction writes one file per clip and skips existing files,
    so it is idempotent.
- **A second reference in the gate: VPT-2x fine-tuned on the same clips.**
  A weak gate result could mean too little data or a poor frozen encoder.
  This comparison separates the two, at 11–13 ms per step for inference
  (measured).
- **Estimated cost (not yet measured):**
  - Caching features costs about $0.35 for 20 h of gameplay at 5 Hz on an
    L4. That assumes V-JEPA 2 ViT-L runs at about 230–340 frames/s, which
    is estimated from FLOPs; no published figure was found. Measure it in
    the first 10 minutes.
  - Each training run takes about 15–30 min (about $0.15–0.40).
  - The whole gate (features, four small models, 2 tasks × 30 online
    trials) costs about $3–5, within Modal's included credits.

## Gate Implementation Notes (2026-10-11)

How the feasibility gate's code (`src/mcgnn/stages/train.py`,
`src/mcgnn/configs/train.py`) applies this recipe, and where it departs.

**Changed after review: random 16-step training windows instead of a 24–32
step context.**
- Every GameWAM clip's event falls at tick 87, which is the last step of a
  22-step window.
- Trained on whole clips, absolute position 21 would always mean "the event
  happens now". At evaluation, the current step sits at the last position of
  a full window, so that position would carry the bias.
- Training therefore uses random crops of 16 steps (3.2 s). Validation
  averages over every crop position. The agent's context at evaluation is
  the same 16 steps, read from the checkpoint.
- The recipe's 24–32 steps needs longer clips than the gate's 4.8 s. That
  is revisited with the longer windows planned after the gate (see
  [../benchmarks/task-suite.md](../benchmarks/task-suite.md), Obsidian).

**Not implemented in the gate** (recorded so they are not mistaken for
done):
- **Dropping runs of 3+ no-op ticks:** GameWAM already skips null actions;
  raw null runs in the clips are at most 2 ticks.
- **Full 16×16 grids for 10% of steps**, the real-pair (t−1, t) variant,
  and the VPT-2x fine-tuned reference.
- **Storage format:** features are stored as one `.npz` per clip, not one
  memory-mapped array.
- **Checkpoint frequency:** checkpoints are written every epoch, not every
  ~5 min, and hold the model, the optimiser and the epoch. Each epoch's
  random draws (dropout, shuffling, crops, task dropout) are derived from
  the seed and the epoch, so a resumed run matches an uninterrupted one
  exactly. This is tested in `tests/test_train.py`.

**Validation split: by player** (the alias in `raw_file_name`), not by file.
One file is a few minutes of a longer session, so splitting by file put
neighbouring minutes of 68% of validation clips on the training side.

**Gradient accumulation and loader failures (corrected 2026-10-15):**
- Scope approved by Koa on 2026-10-15: correct these two training bugs;
  keep Nicolas's existing four-round graph configuration.
- Button loss is averaged over all ticks in the effective batch; camera
  loss is averaged over only its moving-camera ticks. Every micro-batch
  contributes to those same denominators (`objectives.BCCounts`), including
  a smaller final piece or a piece with no camera movement. Training and
  the single-batch overfit check use this rule for all three camera heads.
  The previous window-weighted average of camera means changed the
  objective when movement was uneven across pieces.
- A background batch-loading exception is re-raised in the training or
  validation loop with its original traceback. Early consumer exits cancel
  queue writes and perform bounded cleanup, so a full queue cannot strand
  the producer. An already-running gather cannot be forcibly interrupted.
- These corrections change training's code hash and therefore its cache
  key. Existing checkpoints remain available, but are results of the old
  objective. Compare newly trained arms using the same corrected recipe.
- Regression checks: `tests/test_objectives.py` compares full-batch and
  accumulated losses and gradients (flow uses fixed noise and times), and
  exercises both update loops. `tests/test_train_prefetch.py` checks ordered
  completion, errors, and cancellation with a full queue.

## Reasoning

- **These are the settings with the strongest precedent:**
  - camera-loss masking and no-op filtering (VPT's model output up to 95%
    no-ops without filtering);
  - a few seconds of context;
  - AdamW with weight decay around 0.04;
  - a frozen encoder with a trained spatial/temporal transformer
    (ROCKET-2).
- **The two fixes come from measured or documented facts:** the
  preprocessor's center crop, and the data volume (see
  [../datasets/training-data.md](../datasets/training-data.md)). Neither
  is a preference.
- **Behavioural cloning from scratch on a few hours is this project's
  largest risk.** VPT's own model only began crafting tables after more
  than 5,000 hours. The gate and the VPT-2x reference are there to measure
  this risk cheaply, before the GNN work depends on it (AGENTS.md, "Rule
  out what you can first").

## Sources

- [VPT](https://ar5iv.labs.arxiv.org/html/2206.11795),
  [Video-Pre-Training repository](https://github.com/openai/Video-Pre-Training) —
  128×128 squash, camera masking, no-op filtering, fine-tuning
  hyperparameters, data scaling.
- [STEVE-1](https://ar5iv.labs.arxiv.org/html/2306.00937),
  [GROOT](https://ar5iv.labs.arxiv.org/html/2310.08235),
  [ROCKET-1](https://arxiv.org/html/2410.17856),
  [ROCKET-2](https://arxiv.org/html/2503.02505v2),
  [JARVIS-VLA](https://arxiv.org/html/2503.16365) — context lengths,
  optimisers, frozen DINO encoder, data and compute.
- [ROCKET-3](https://arxiv.org/html/2507.23698v1) — reinforcement-learning
  compute and gains.
- [V-JEPA 2](https://arxiv.org/html/2506.09985),
  [vjepa2 repository (droid training)](https://github.com/facebookresearch/vjepa2),
  [V-JEPA 2 ViT-L preprocessor](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) —
  per-frame repeated tubelet encoding; `do_center_crop: true` in the
  default preprocessor (verified 2026-10-11).
- [VC-1](https://arxiv.org/html/2303.18240),
  [Data-centric revisit of pretrained vision models](https://arxiv.org/pdf/2503.06960) —
  frozen-encoder behavioural cloning and attentive readouts.
- [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/),
  [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/),
  [TorchCodec benchmarks](https://github.com/meta-pytorch/torchcodec/tree/main/benchmarks/decoders),
  [Modal pricing](https://modal.com/pricing) — throughput and cost
  estimates.
- [Modal preemption](https://modal.com/docs/guide/preemption),
  [PyTorch AMP](https://pytorch.org/docs/stable/amp.html),
  [numpy memmap](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) —
  resumable training, mixed precision, data loading.
