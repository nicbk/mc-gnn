"""Teaching VPT to go to a waypoint, from its own play (features/vpt-graph-finetune/).

The follower half of the route-planning design ([analysis.md], "Adjusted
design"): a planner names the next waypoint, VPT walks there. The labels come
from VPT's own play, relabelled after the fact (GCSL, Ghosh et al. 2019): at
every tick, the goal is where VPT actually was some ticks later.

- ``rollouts``: record VPT playing with no goal (frames, actions, positions).
"""
