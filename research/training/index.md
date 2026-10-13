# Research: Training

Status: decided (2026-10-11).

How the policy is trained in PyTorch, as required by
[DESIGN.md](../../high-level-research/DESIGN.md), at roughly $3–5 per
training iteration. That covers both learning from offline data and
updating the policy efficiently to reach competency on new tasks.

## Questions To Answer

- Which methods fit the budget? Candidates include behavioral cloning from
  datasets, RL fine-tuning in the simulator, and combinations of the two.
- Which PyTorch tooling to use for the training loop, mixed precision,
  parameter-efficient fine-tuning, and multi-GPU (if ever needed), and does
  a framework earn its place over a plain loop?
- How much throughput comes from precomputing frozen-encoder features
  versus running encoders online?
- How are checkpoints saved, resumed, and moved between rented machines and
  the laptop?

## Dependencies

- Constrained by [../model-architecture/index.md](../model-architecture/index.md),
  [../datasets/index.md](../datasets/index.md),
  [../simulation/index.md](../simulation/index.md) (for online RL), and
  [../compute-infrastructure/index.md](../compute-infrastructure/index.md).

## Topics

- [behavioural-cloning-recipe.md](./behavioural-cloning-recipe.md) —
  Decided. Behavioural cloning only (RL out of budget); squash-resize
  frames (no center crop); a cached 4×4 grid plus mean token per 5 Hz step;
  a ~25M ROCKET-2-shaped policy whose router the GNN replaces; VPT losses
  with camera masking; a VPT-2x reference in the gate; gate about $3–5.
