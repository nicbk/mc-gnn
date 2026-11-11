# The Trunk Every Arm Shares

Parent: [index.md](./index.md). Code: `src/mcgnn/policy.py` (`Policy`, `PolicyConfig`,
`TransformerRouter`, `bc_loss`), `src/mcgnn/configs/train.py`, `src/mcgnn/modal_e5.py`
(`e5_config`), `src/mcgnn/evaluation/agent.py`.

## Notation

| Symbol | Meaning |
|---|---|
| `B` | windows in a batch |
| `S` | decision steps per window: 16 (3.2 s at 5 Hz) |
| `G = B·S` | step graphs in a batch |
| `d` | 512 |
| `h` | 8 attention heads (64 channels each) |
| `P` | 576 patch tokens per frame (18 rows × 32 columns of 16-pixel patches) |

## Forward pass, per window

1. **Frozen visual features**: DINOv3 ViT-L/16 at 512×288, read from an int8 cache.
   - E5: `features (B, S, 576, 1024)`.
   - The proposal: `(B, S, 1 + 576, 1024)`, with the CLS token first. The CLS is position 0 of
     DINOv3's final hidden states after its final LayerNorm, stored and quantised as the
     patches are.
2. **Projection**:
   - `tokens = Linear(1024 → 512)(features) + spatial_pos`;
   - `spatial_pos` is one learned vector per patch, `(1, 576, 512)`, initialised N(0, 0.02²).
3. **The first token of the base transformer**:
   - **E5:** `task_embed(0)`, a learned 512-vector, the same at every step. E5's policies have
     a task vocabulary of 1 ("no task"): the task reaches them only through Qwen's nodes
     (`stages/train.py`: "E5 has no task token").
   - **Proposal:** `Linear(1024 → 512)(CLS) + cls_pos`, the same projection as the patches,
     plus one learned position.
4. **Base transformer ("router")**, per step, over `[first; 576 patches]` → `(G, 577, 512)`:
   - 2 layers of `nn.TransformerEncoderLayer`;
   - pre-norm (`norm_first=True`), 8 heads, feed-forward 2,048, ReLU (PyTorch's default),
     dropout 0.1;
   - 6,304,768 parameters;
   - outputs: the **summary**, the first token's output `(G, 512)`, and the **patch outputs**
     `(G, 576, 512)`.
   - Experiments 6 and 7 have no base transformer: their graph module reads the projected
     patches and the projected CLS directly.
5. **Graph module**: reads the patch outputs, the summary and the step's graph, and gives one
   **step vector** `(G, 512)`.
   - It runs in float32 with autocast off, because PyG's scatter operations are not
     autocast-safe.
   - The modules are in [e5-arms.md](./e5-arms.md) and the experiment files.
6. **Temporal transformer**:
   - `steps = step_vectors.view(B, S, 512) + temporal_pos[:S]` (learned, 32 positions, N(0, 0.02²));
   - 4 layers of the same encoder layer as the router;
   - a **causal mask**: step t sees steps ≤ t of its window;
   - 12,609,536 parameters.
7. **Heads**, per step and tick (4 ticks of 20 Hz per step):
   - `ticks = LayerNorm(steps[:, :, None] + tick_queries)`, with `tick_queries (1, 1, 4, 512)`
     learned;
   - buttons: `Linear(512 → 8,641)` (VPT's joint button classes; one class also turns the
     camera on);
   - camera: `Linear(512 → 121)` (VPT's joint 11 × 11 mu-law camera bins).
   - Output: `button_logits (B, S, 4, 8641)`, `camera_logits (B, S, 4, 121)`.

## Parameters outside the graph module (identical in every arm)

| Part | Parameters |
|---|---|
| projection | 524,800 |
| spatial positions | 294,912 |
| first token (E5 `task_embed` / proposal `cls_pos`) | 512 |
| base transformer (absent in 6, 7) | 6,304,768 |
| temporal positions | 16,384 |
| temporal transformer | 12,609,536 |
| tick queries | 2,048 |
| head LayerNorm | 1,024 |
| button head | 4,432,833 |
| camera head | 62,073 |
| **total** (with base transformer) | **24,248,890** |

## Loss (`policy.bc_loss`)

- `loss = CE(buttons) + CE(camera)`.
- The button cross-entropy is averaged over every valid tick. The camera cross-entropy counts
  only ticks where the camera moved, as in VPT.
- **Loss fix `3b72750`** (2026-10-15) changed how micro-batches are averaged, not what is
  averaged.
  - With gradient accumulation, buttons and camera each get the effective batch's own
    denominator (button ticks; moving-camera ticks).
  - Before it, camera means were averaged per window.
  - E5's four arms were trained **before** this fix, and the proposal's after.

## Training recipe (`TrainConfig`, `e5_config`)

| Setting | Value |
|---|---|
| Optimiser | `torch.optim.AdamW`, lr 3e-4, weight decay 0.04 |
| Schedule | linear warmup 100 steps, then cosine decay to 10% of the peak |
| Gradient clip | 1.0 |
| Epochs | 12; the best validation checkpoint is kept |
| Batch | 64 windows per optimiser step; micro-batch 16 (experiment 1: 4; 4 and 7: 8) |
| Window | 16 decision steps, a random crop of the clip |
| Seed | 0 (one training run per arm) |
| Data | DINOv3 extracts `b9ddf4c6…`, `812311e6…`, `5f1cae0f…`; 10,119 training and 1,390 validation clips (held-out players); **zombie clips excluded** |
| Graph | each step reads the graph of its Qwen tick (every 5 steps), held between ticks; an invalid tick holds the previous valid graph |
| Experiment 6 only | command dropout 0.5 ([exp6-temporal.md](./exp6-temporal.md)) |
| GPU | H100, except experiments 1 and 5 on H200 (records) |

## Acting at evaluation (`evaluation/agent.py`)

- **Each decision step:**
  - encode the newest frame;
  - run the policy over the last 16 steps;
  - from the last step's outputs, sample 4 ticks of buttons and camera at temperature 1.0.
- **Camera:** it moves only on ticks whose sampled button class turns it on (VPT's
  meta-action), as in training.
- **Qwen:** answers at steps 0, 5, 10, …, while the simulators wait.
