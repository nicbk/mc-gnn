"""An offline probe: does a learned graph planner beat its rivals at route planning?

The question (features/vpt-graph-finetune/route-probe.md): when the agent must
plan a route around obstacles it only *perceives* (noisy block types and
heights), on multi-level terrain (bridges over water, cliffs that can be
dropped but not climbed), does a graph network that is trained end to end beat

- a transformer over the same cells with no edges,
- a convolutional value-iteration network on a top-down grid (VIN), and
- learned per-move costs followed by an exact shortest-path search,

especially on maps larger than those it was trained on?

No simulator and no VPT: the worlds are small synthetic stand-ins for Minecraft
terrain, generated here, so the probe runs on a laptop CPU at no cost.

Modules, one concern each:

- ``worlds``: the terrain generator and its true move graph (the rules).
- ``observe``: what the agent perceives: noisy node features, candidate moves.
- ``arms``: the five planners, all mapping a perceived graph to a predicted
  cost-to-target for every node.
- ``rollout``: greedy descent on a planner's prediction in the true world;
  success, SPL and next-step accuracy.
- ``train``: fitting an arm; ``run``: the command line that runs the probe.
"""
