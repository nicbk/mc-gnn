# Research: Model Architecture

Status: decided (2026-10-11).

The research core of the project. Pretrained components handle perception
(e.g. an open-source VL-JEPA checkpoint) and reasoning (e.g. a Qwen3.6
LLM/VLM), and this project designs the policy and the information routing
that connects them to output control. Per
[DESIGN.md](../../high-level-research/DESIGN.md), each candidate must be
trainable at roughly $3–5 per training iteration.

This is the CS 224W final project, so the central question is whether a
significant graph-based (GNN) component in the routing or policy gives a
significant task-performance advantage under that budget. Baselines will
mostly be non-GNN architectures. Both families are built and compared, so
this category decides both, and how to compare them fairly.

## Questions To Answer

### Pretrained Components

- Which perception and reasoning checkpoints are open, current, and small
  enough to run under the budget? What are their licenses?
- Which components stay frozen and which are trained? How are trained parts
  kept small (e.g. adapters, small policy heads)?

### Non-GNN Baselines

- What state-of-the-art Minecraft agent and VLA architectures exist, and how
  do they route information between perception, reasoning, and control?
- Which of them can be reproduced or approximated under the budget to serve
  as baselines?

### Graph-Based Architectures

The specific GNN architectures will be proposed by the user once the
baselines and benchmark tasks are known. Research here supplies the
evidence those proposals draw on, and evaluates them.

- Where does graph structure naturally arise in this problem, and which
  placements look most promising? Starting points:
  - graphs over perception tokens or detected entities within a frame
    (scene graphs)
  - spatial graphs over the surrounding world
  - temporal or episodic memory graphs across a long episode
  - knowledge graphs of recipes and tech-tree dependencies
  - graphs over subgoals or plans produced by the reasoning model
  - a graph over the modules themselves, routing between perception,
    reasoning, and policy
- What does the literature report about GNN or relational components in
  embodied agents, reinforcement learning, VLAs, and Minecraft
  specifically?
- How is each graph built (from which signals), is it static or dynamic,
  and what does building it cost per step?
- Which GNN library integrates best with the rest of the stack (e.g.
  PyTorch Geometric), and how does it batch dynamic graphs?

### Fair Comparison

- What separates a graph component from attention over the same tokens?
  A transformer is message passing over a complete graph, so the comparison
  must test the graph *structure*, not attention under another name.
- How are GNN and non-GNN variants matched so that a difference can be
  attributed to the graph component? Consider parameter count, training
  compute, data, and identical frozen components. What are the ablations?
  For example, swapping the GNN for a size-matched MLP or transformer over
  the same inputs, or removing or randomizing edges.
- What counts as "significant": the effect size and statistical test, given
  how many seeds the budget allows? Coordinate with
  [../benchmarks/index.md](../benchmarks/index.md).

### Long Horizon

- How do candidates extend to longer-horizon tasks, for example through
  hierarchy, memory, or replanning by the reasoning model? Several graph
  placements above are themselves answers to this question.

## Dependencies

- Constrained by [../agent-interface/index.md](../agent-interface/index.md),
  [../training/index.md](../training/index.md), and
  [../compute-infrastructure/index.md](../compute-infrastructure/index.md).
- Graph-based topics are expected to grow enough to need their own
  subfolder (e.g. `graph/`) once researched.

## Topics

- [pretrained-components.md](./pretrained-components.md) — Decided. Frozen V-JEPA 2 (fast) and frozen Qwen3.5-4B at low frequency
  (slow), with a 9B variant and Qwen3.6 optional; VL-JEPA access
  requested. A cheap feasibility gate comes first, with DINOv3 (DINOv2
  until access is granted) and then VPT as fallbacks.
- [baselines.md](./baselines.md) — Decided. A ROCKET-2-style
  frozen-encoder behavioural-cloning baseline must reach the published
  reference range first. GNN variants change only the routing, against
  a parameter-matched non-graph router. Experiment-specific baselines are
  postponed.
- [graph-evidence.md](./graph-evidence.md) — Evidence, not a decision.
  Graph placements ranked by evidence, fair-comparison controls, and PyG
  notes. Input to the user's GNN proposals.
