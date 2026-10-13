# Acceptance: Feasibility Gate

Written before any paid run (research/documentation-conventions/experiment-reports.md).

**Hypothesis:** a ~25M-parameter policy, trained by behavioural cloning on
V-JEPA 2 features of the GameWAM event clips, reaches at least the
published VPT-BC to STEVE-1 success range on two benchmark tasks.

**Setup:**
- **Data:** GameWAM `vpt_event` clips for the 9 target events, plus 3,000
  clips from the same event families. 10% is held out, split by source
  recording.
- **Encoders:** V-JEPA 2 ViT-L (main). DINOv3 ViT-L/16 as comparison, with
  DINOv2-L standing in until access is granted.
- **Training:** the v0 recipe in
  research/training/behavioural-cloning-recipe.md, identical for both
  encoders. Only the encoder differs.
- **Metrics:**
  - offline: held-out button and camera log-likelihood and accuracy,
    against the majority-class baseline; GUI-state probe accuracy;
  - online: success rate over 30 trials on **kill sheep** (reference
    0.30–0.55) and **craft crafting table** (reference 0.30–0.45), with
    95% Wilson intervals.
- **Seeds:** training seed 0; evaluation seeds are held out from training.
- **Budget:** $17 cap (raised from $10 to $15 by the user on 2026-10-12, when the two-encoder pipeline v2 was projected at about $10.30 through training; then to $17 the same day for the data and camera-head round). **Raised to $30 cumulative spend (user, 2026-10-12)** for the System 2 grounded-graph programme; the $50 project ceiling is unchanged. Originally expected about $3–6.

**Pass:** online success rates within or above the reference ranges, and
offline accuracy clearly above the majority baseline.

**Fail options:** if V-JEPA 2 is worse than DINOv3/DINOv2, switch encoders.
If both fail, fall back to the pretrained VPT controller. Either way, the
next step is decided with the user.
