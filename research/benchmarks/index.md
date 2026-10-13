# Research: Benchmarks

Status: decided (2026-10-11).

Which Minecraft agent benchmarks this project evaluates on, and how. The
suites fix the tasks an agent must become competent at, and those tasks
should span increasing time horizon and complexity. They also fix the
protocol against which every baseline and experimental iteration is
compared. MineDojo is named in
[DESIGN.md](../../high-level-research/DESIGN.md) as an example.

## Questions To Answer

- Which suites are current, maintained, and runnable today? Candidates
  include MineDojo and whatever has superseded or extended it.
- Which task subset gives a ladder of increasing horizon and complexity
  that is still affordable to evaluate under the budget?
- What is each suite's evaluation protocol (episode limits, seeds, success
  criteria, number of trials), and what do published baselines report under
  it?
- Which baselines can be reproduced cheaply enough to anchor comparisons?
- Which tasks plausibly reward relational or graph structure, such as
  crafting-dependency chains or long-horizon tasks needing memory? The task
  set should be able to reveal a GNN advantage if one exists. It must also
  be fixed *before* results come in, so it is not chosen to flatter either
  architecture family.
- How many seeds or trials does a significance claim between two
  architectures need, and is that affordable? See
  [../model-architecture/index.md](../model-architecture/index.md), "Fair
  Comparison".
- How expensive is one full evaluation pass in simulator time and GPU time?

## Dependencies

- Fixes or constrains [../simulation/index.md](../simulation/index.md) and
  [../agent-interface/index.md](../agent-interface/index.md), since a suite
  usually ships its own simulator and observation/action spaces.

## Topics

- [task-suite.md](./task-suite.md) — Decided. JARVIS-VLA's
  programmatic MCU evaluation, adopted unchanged: nine tasks (mine, kill,
  craft, smelt), released configs and step caps, success rate over at
  least 30 trials, and published per-task numbers for five reference
  agents.
