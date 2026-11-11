# Experiment 1: a Matched Transformer over the Patches, No Graph (`gps_patches`)

Parent: [index.md](./index.md). Code: `src/mcgnn/fabrics/patches.py`. Trained at `316179d`.

- **Experiment:** "a transformer from the DINOv3 patches to the action head, with no graph"
  (`proposal.EXPERIMENTS["1"]`).
- **Decided:** "another transformer over the same patches, matched in parameters, one output
  vector per step" (user, 2026-11-03).
- **The mechanism** below is the agent's interpretation 1, awaiting review.

## Computation per step

```
action_0  = summary + v_action                                  # (1, 512): CLS-position output of the base transformer
patch_p   = patch_out_p + offset_proj([dy, dx]_p) + v_patch      # (576, 512)
x         = [action_0; patch_1 … patch_576]                      # 577 tokens
4 × x     = BiasedGPSConv(x)        # no local conv, no bias: global attention over all 577 tokens + MLP (W = 7,813)
step vector = x[0]
```

- **Every token is updated**, the patches included, unlike every other fabric, where patches
  are memory.
- **No task signal at all:**
  - the base transformer's first token is the CLS, and there is no Qwen;
  - so the policy cannot tell the sheep task from the zombie task;
  - it is evaluated without Qwen (`stages.evaluate.NO_QWEN`, view `none`).
- **Compute:** 577 tokens per round, against about 33 in experiment 2. This is the heaviest
  plain arm, hence micro-batch 4 and an H200.

## Parameters

| Part | Parameters |
|---|---|
| 4 × global attention | 4,202,496 |
| 4 × MLP (W = 7,813) | 32,035,348 |
| LayerNorms | 8,192 |
| `offset_proj`, `v_action`, `v_patch` | 2,560 |
| **fabric** | **36,248,596** |
