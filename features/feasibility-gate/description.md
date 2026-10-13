# Feasibility Gate

**Kind:** experiment.

**Question:** can a simple non-GNN baseline, a behavioural-cloning policy on
cached frozen-encoder features, be trained to a reasonable policy within the
budget and time? And which frozen encoder should the project use: V-JEPA 2,
or DINOv3/DINOv2?

**Why:** the whole project rests on this baseline. The user asked for it to
be settled first (2026-10-11), so that the GNN experiments are built on a
proven setup.

**Scope:**
- the code in `src/mcgnn/`: action conversion, data, encoders, policy,
  stages, cache keys and run records, and the Modal app;
- an offline run: prepare clips, extract features for both encoders, train
  one policy per encoder;
- an online evaluation on two benchmark tasks.
