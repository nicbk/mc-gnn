# Baselines

Researched: 2026-10-09. Decided: 2026-10-11.

What the GNN-based models are compared against. This draft covers the
*foundation baseline*: the simple non-GNN model that must first reach
reasonable performance on the benchmark. Experiment-specific baselines are
designed with the experiments, e.g. for the user's GNN-router and
continual-learning idea, which brings its own controls (postponed by the
user on 2026-10-09).

## Decision

- **Foundation baseline: frozen-encoder behavioural cloning, ROCKET-2
  style.** The parts:
  - cached frozen perception features (see
    [pretrained-components.md](./pretrained-components.md));
  - a task embedding as the goal;
  - a trained temporal transformer policy;
  - the fixed VPT action head (see
    [../agent-interface/observation-action-space.md](../agent-interface/observation-action-space.md)).

  It trains by behavioural cloning on contractor data, with task labels
  derived from events. Its job is to land within the published reference
  range (see [../benchmarks/task-suite.md](../benchmarks/task-suite.md))
  before any GNN variant is trained.
- **Every GNN variant changes only the routing,** and is compared against
  the foundation baseline extended with a non-graph router of matched
  parameter count (transformer or MLP). Everything else stays the same:
  - frozen features;
  - data and data split;
  - action head;
  - training budget;
  - tuning budget.
- **Reference agents use published numbers only:** VPT-BC, STEVE-1, GROOT,
  task-fine-tuned Qwen2-VL and JARVIS-VLA on the same nine tasks. Re-running
  them is optional, only if the budget leaves room. Their protocols match
  ours, which is why that benchmark was chosen.

## Reasoning

- **The order of work follows the user's constraint:** prove a simple
  pipeline first, then vary one thing (AGENTS.md, "Change one thing per
  comparison").
- **The ROCKET-2 pattern is the closest proven design to this project's
  perception plan.** It uses a frozen general-purpose encoder and a trained
  temporal transformer, trained by behavioural cloning on contractor data.
- **Equal tuning matters.** Graph-learning benchmarks show that properly
  tuned simple baselines close much of the reported gap.

## Sources

- [ROCKET-2](https://arxiv.org/html/2503.02505) — frozen DINO with a
  trained spatial/temporal transformer; behavioural cloning alone averages
  0.65 success.
- [JARVIS-VLA](https://arxiv.org/html/2503.16365) — reference per-task
  numbers.
- [STEVE-1](https://arxiv.org/html/2306.00937) — event/hindsight goal
  relabelling of contractor data.
- [Tönshoff et al.](https://arxiv.org/abs/2309.00367),
  [Luo et al.](https://arxiv.org/abs/2406.08993) — tuned baselines close
  reported gaps.
