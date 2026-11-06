# Object-Graph Controller (Design, 2026-11-06)

**Kind:** experiment design. **Status:** set aside (2026-11-06) for [../relational-crafting/](../relational-crafting/index.md): a star graph of player-to-object edges adds nothing a transformer over the same tokens lacks.

## The user's direction (2026-11-06)

The user stopped stage A' of the graph-contrastive experiment
([../graph-contrastive-training/results-stage-a.md](../graph-contrastive-training/results-stage-a.md))
to pursue the design they brought from a conversation with Google's assistant:
**a perception model finds the objects in each frame and gives them spatial and
semantic tags; a GNN takes those objects as a graph and outputs the actions.**
(The user, correcting the agent: "it's talking about having a model find
objects in the frame and then given spatial/object semantic tags, then a GNN
takes as input those and then outputs actions.")

## How it differs from experiments 2-7 (agent's reading, to confirm)

Experiments 2-7 also had a model (Qwen) find objects and a message-passing
fabric read them, with no gain over set or transformer baselines (lessons in
[../vpt-graph-finetune/lessons.md](../vpt-graph-finetune/lessons.md)). This
design differs in: geometric edges (relative offsets, distance, line of sight)
instead of semantic relations; a fast detector at every step instead of Qwen
every few seconds; no commands in the graph (the leak of experiments 2-5).

## Not decided by anyone

- How detections are made: Qwen grounding labels on a sample of frames to
  train a small detector, MineStudio v110's SAM-2 masks, or simulator labels.
- How depth / 3D offsets are estimated from one frame.
- Node and edge features; graph construction (radius, line of sight).
- The GNN and the baseline it is compared with (a transformer over the same
  detections and features, so a win is the graph's, not the detector's).
- Training data (the 60 s windows with the frames' detections), tasks and
  evaluation (the three tasks, or a target-among-distractors task).
- Compute and cost.
