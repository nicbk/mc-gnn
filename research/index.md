# Research

This directory holds researched decisions that the `features/` plan and the
implementation build on. Each category is a folder, so concerns within it
can be split into their own file or subfolder as they grow (see
[AGENTS.md](../AGENTS.md)). Every decision is written from web-search
findings with linked sources, not from built-in knowledge (AGENTS.md,
"Research over recall"). Topics within a category are researched and decided
incrementally.

The categories follow the needs in
[DESIGN.md](../high-level-research/DESIGN.md). Secrets are handled under
`compute-infrastructure/`. Several categories also have a `candidates.md`:
conventions proposed for adoption, with sources, that are confirmed,
adapted, or dropped when the category is researched.

Status: every category decided (2026-10-11), except
`model-architecture/graph-evidence.md`, which is evidence for the
user's GNN proposals rather than a decision.

## Time Budget

The course deadlines are: proposal 2026-10-20, milestone 2026-11-10, and
final report 2026-12-10 (see
[course-requirements.md](../high-level-research/course-requirements.md)).
Research is held to that budget. Each topic is
decided as soon as there is enough evidence to choose, and is not surveyed
exhaustively. Topics the limited scope does not need are not opened at all.
The research phase should leave most of the time for implementation and
experiments.

## Categories

### Conventions

Decide first. Every other category's documents are written in this format.

- [documentation-conventions/index.md](./documentation-conventions/index.md) —
  How research, feature, and experiment documents are structured.

### Environment and Evaluation

These categories fix what the agent sees, does, and is scored on, so
architecture and training decisions depend on them.

- [benchmarks/index.md](./benchmarks/index.md) — Which benchmark suites and
  tasks to use, the evaluation protocol, and the baselines to reproduce.
- [simulation/index.md](./simulation/index.md) — How to run Minecraft
  clients efficiently (headless, parallel, fast) for rollouts and
  evaluation.
- [agent-interface/index.md](./agent-interface/index.md) — The
  observation/action contract between an agent and the world, with
  video-in and keyboard/mouse-out as the primary interface.
- [datasets/index.md](./datasets/index.md) — Training data (e.g. MineRL,
  VPT): availability, size, licensing, format, and preprocessing.

### Models and Training

- [model-architecture/index.md](./model-architecture/index.md) — Pretrained
  perception and reasoning components, and the candidate policy and
  information-routing architectures that connect them. This covers both
  the graph-based (GNN) candidates at the centre of this CS 224W project
  and the non-GNN baselines, and how to compare the two fairly.
- [training/index.md](./training/index.md) — Training methods and PyTorch
  tooling that fit the per-iteration budget.

### Infrastructure

- [compute-infrastructure/index.md](./compute-infrastructure/index.md) —
  Where GPU jobs run, what they cost, and how they are launched and
  monitored from the laptop. Running Modal from a Claude Code cloud
  session needs a one-time proxy setup, described there.
- [experiment-tracking/index.md](./experiment-tracking/index.md) — How runs
  are configured, recorded, organized, and compared against baselines.

### Engineering Practice

- [coding-conventions/index.md](./coding-conventions/index.md) — Python
  tooling, style, typing, and repository layout.
- [testing-qa/index.md](./testing-qa/index.md) — How ML, environment, and
  pipeline code is tested.
- [project-management-conventions/index.md](./project-management-conventions/index.md) —
  How work is scoped into `features/`, tracked, and committed.
- [licensing/index.md](./licensing/index.md) — The project's own code and
  content licenses, and what third-party code, checkpoints, datasets, and
  the game itself permit and require.

## Suggested Order

The proposal (due 2026-10-20) needs a public dataset or benchmark, a task
and metric, and a described GNN model. Research is therefore ordered to
reach those first.

1. `documentation-conventions/`, because every other document depends on
   it. This is decided.
2. `benchmarks/`, `datasets/`, `simulation/`, and `agent-interface/`,
   enough to choose the tasks, data, and metric the proposal names. These
   are tightly coupled: a benchmark often fixes its simulator, interface,
   and data.
3. `model-architecture/`, a first pass: the non-GNN baseline and the GNN
   placements the user proposes, described well enough for the proposal.
4. `compute-infrastructure/`, including what the course cloud credits
   cover. Request GPU quota early, since approval can take days.
5. `training/`, then `experiment-tracking/`, `coding-conventions/`,
   `testing-qa/`, `project-management-conventions/`, and `licensing/`. These
   must be decided before implementation starts. Most already have
   candidates, so deciding them should be quick.
