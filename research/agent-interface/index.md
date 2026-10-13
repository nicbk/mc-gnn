# Research: Agent Interface

Status: decided (2026-10-11).

The contract through which an agent perceives the world and acts in it.
Per [DESIGN.md](../../high-level-research/DESIGN.md), the primary interface
is human-like: video frames in, keyboard and mouse actions out, which is
what most of the experimental VLAs expect. The interface must still allow
models that consume extra inputs or emit other kinds of control.

## Questions To Answer

- What observation and action spaces do the state-of-the-art VLAs and the
  VPT line use? Cover resolution, frame rate, camera discretization, and
  key/button encoding.
- How do the chosen benchmarks' native spaces differ from that contract,
  and where should the translation live?
- How are optional extra observations (inventory, text goals, position)
  exposed without breaking agents that do not use them?
- What does the interface look like in code? For example, a Gymnasium-style
  API with typed observation/action specs.
- How does the same interface serve live rollouts, offline datasets, and
  evaluation, so that training and evaluation see identical inputs?

## Dependencies

- Constrained by [../benchmarks/index.md](../benchmarks/index.md) and
  [../datasets/index.md](../datasets/index.md).

## Topics

- [observation-action-space.md](./observation-action-space.md) — Decided. The MineRL 1.0 / VPT action dictionary, with VPT's 8,641-button
  + 121-camera head held fixed across compared models. 640×360 at 20 Hz;
  no privileged state by default. The policy's decision rate is owed to
  `model-architecture/`.
