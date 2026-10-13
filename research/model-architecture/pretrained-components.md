# Pretrained Components

Researched: 2026-10-09. Decided: 2026-10-11.

Which frozen perception and reasoning models the trained policy and routing
connect, as named in [DESIGN.md](../../high-level-research/DESIGN.md). The
user has no licensing constraints, so availability, evidence and cost
decide.

## Decision

- **Perception (fast system): frozen V-JEPA 2, features cached once.**
  - Start with `facebook/vjepa2-vitl-fpc64-256`: ViT-L, 326M parameters.
  - V-JEPA 2.1 (from GitHub or PyTorch Hub) is a drop-in alternative if
    the gate below favours it.
  - Features are computed once over the training clips, and pooled or
    subsampled enough to store (the settings are in
    [../training/behavioural-cloning-recipe.md](../training/behavioural-cloning-recipe.md)).
  - **Frames are resized to 512×288 (aspect kept), not center-cropped,**
    and every native 16 px patch token is kept. This was revised on
    2026-10-12: 256×256 squashed frames pooled to 4×4 could not locate the
    menu cursor (see
    [../training/behavioural-cloning-recipe.md](../training/behavioural-cloning-recipe.md)).
    The model's default preprocessor center-crops, which would cut away
    about half the width of a 640×360 frame, including parts of the hotbar
    and menus.
- **VL-JEPA: access requested (2026-10-09), not assumed.**
  - Its design matches a direction the user wants: a predictor that
    attends jointly to frozen V-JEPA 2 visual tokens and a *text query*.
    Text from the reasoning model can then condition what perception
    extracts.
  - Until access arrives, that role can be filled by a small
    text-conditioned predictor trained on top of frozen V-JEPA 2.
  - If access arrives, VL-JEPA's trained predictor is a candidate
    replacement. VL-JEPA's predictor outputs a *text*-embedding space, so
    for control its hidden states are the likely interface.
- **Reasoning (slow system): a frozen Qwen3.5 model**, called at low
  frequency (per subgoal or every N steps), never per tick. All sizes are
  Apache-2.0, take image and video input, and share Qwen3.6's
  architecture generation.
  - **Default: Qwen3.5-4B** (4.66B parameters, 9.3 GB in bf16). It fits a
    free 16 GB T4 or P100 as is.
  - **Larger variant: Qwen3.5-9B** (9.65B parameters, 19.3 GB in bf16).
    It runs on Kaggle's free dual-T4 option, or on one free GPU quantised
    to 8 or 4 bits. Comparing 4B and 9B is itself a cheap analysis.
  - **Optional: Qwen3.6-35B-A3B**, only if results suggest the reasoner's
    size is the bottleneck. It needs a paid 80 GB GPU (about $2–5 for
    final runs).
  - Use the official checkpoints, quantised by us if needed, not
    unvetted community fine-tunes.
  - Run with thinking mode off and a reduced context window. That GPU
    support for Qwen3.5's attention kernels works on T4/P100 is checked in
    the smoke test.
- **Feasibility gate before committing (about $5–15, weeks 1–2):**
  1. **Offline.** Cache V-JEPA 2 and DINOv2-base features for 10–20 hours
     of contractor clips around the benchmark's events. Train identical
     policies on each, and compare held-out action prediction, including
     frames with the inventory screen open.
  2. **Online.** Run the better policy on two benchmark tasks, 30 trials
     each, and check it lands within the published VPT-BC to STEVE-1
     range (see [../benchmarks/task-suite.md](../benchmarks/task-suite.md)).
  3. **Fallbacks, in order:**
     - If V-JEPA 2 underperforms, swap the encoder for DINOv2 or SigLIP2.
       The pipeline is unchanged; this is the ROCKET-2 pattern.
     - If no frozen encoder works, use the pretrained VPT controller and
       raise it with the user.

## Revision (2026-10-11): DINOv3 Replaces DINOv2 as the Comparison Encoder

The user asked why DINOv2 rather than the newer DINOv3.
- DINOv2 had been set aside earlier only because DINOv3 is gated under a
  custom licence. The user has no licensing constraints, so that reason
  no longer applies.
- **Now:** the comparison and fallback encoder is
  `facebook/dinov3-vitl16-pretrain-lvd1689m` (ViT-L/16).
- **Access:** gated with manual approval. The user requests it on Hugging
  Face, and an HF token is passed to Modal as a secret.
- **Why it fits:**
  - Its 16-pixel patches give the same 16×16 token grid as V-JEPA 2 at
    256 px, so the pooled feature layout is identical for both encoders.
  - A 2026 robotics study found DINOv3 features beat V-JEPA 2's for latent
    planning, which makes it a stronger test of the main encoder.
- **Until access is granted, DINOv2-L stands in,** so the feasibility
  check is not blocked.

## Revision (2026-10-12): Access Granted; Both Encoders at 512×288

- DINOv3 access was granted on 2026-10-11, and the gate uses it instead of
  DINOv2.
- **The user chose to keep both V-JEPA 2 and DINOv3.**
  - Both take 512×288 input, giving 32×18 = 576 native tokens per frame.
  - In the cursor probe, DINOv3 localised better than V-JEPA 2 at every
    grid size on 256² frames (16×16: 17 against 24 px median). Only DINOv3
    was probed at 512×288.

## Reasoning

- **The evidence for frozen modern encoders is indirect but positive:**
  - ROCKET-2 keeps a DINO ViT-B frozen and reaches 0.65 average success
    from behavioural cloning alone in Minecraft.
  - In JARVIS-VLA, a modern pretrained model trained on more than 100
    trajectories per task beats VPT on most tasks, including crafting in
    menus.
  - V-JEPA 2-AC learns control-relevant prediction from under 62 hours of
    unlabelled video, on a frozen encoder.
  - Robotics comparisons between V-JEPA 2 and DINO features are mixed.
    That is why the gate compares them on this task rather than assuming.
- No published work uses V-JEPA on Minecraft. The gate turns that
  unknown into a cheap measurement before the project depends on it
  (AGENTS.md, "Rule out what you can first"). The fallback keeps a single
  failure from sinking the project.
- **Frozen, cached features mean training never passes gradients through a
  large model.** That keeps a run at a few dollars, within the $50 cap
  (see
  [../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)).
- **A frozen large model at low frequency over a fast policy has
  precedent:** ROCKET-1 (GPT-4o and Molmo over a policy) and JARVIS-1
  (GPT-4 over STEVE-1).

## Sources

- [V-JEPA 2 paper](https://arxiv.org/abs/2506.09985),
  [repository](https://github.com/facebookresearch/vjepa2),
  [vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) —
  sizes, frozen-encoder use, and V-JEPA 2-AC trained on under 62 hours.
- [VL-JEPA paper](https://arxiv.org/html/2512.10942),
  [delong-chen/VL-JEPA](https://huggingface.co/delong-chen/VL-JEPA) — a
  predictor initialised from Llama-3.2-1B layers that attends jointly to
  visual and query tokens; gated repository with no weight files listed.
- [ROCKET-2](https://arxiv.org/html/2503.02505) — frozen DINO ViT-B with
  behavioural cloning in Minecraft.
- [JARVIS-VLA](https://arxiv.org/html/2503.16365) — modern backbone versus
  VPT on the benchmark tasks.
- [ROCKET-1](https://arxiv.org/abs/2410.17856),
  [JARVIS-1](https://arxiv.org/abs/2311.05997) — a slow large model over a
  fast policy.
- [DUET-DINO](https://arxiv.org/pdf/2609.10506),
  [EmbodiSwap](https://arxiv.org/html/2510.03706),
  [JEPA-VLA](https://arxiv.org/pdf/2602.11832),
  [JEPA-WAM](https://arxiv.org/abs/2608.09381) — mixed robotics evidence
  on V-JEPA versus DINO features.
- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B),
  [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) —
  reasoner sizes, licences, modalities, the thinking-mode default,
  context-length advice and serving engines. Official quantised releases
  exist only for 27B and larger.
- [DINOv2-base](https://huggingface.co/facebook/dinov2-base),
  [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-256) —
  fallback encoders.
