"""Grounded task targets: what System 2 points at, tracked between its calls.

- ``geometry``: token grid, pixels and camera angles;
- ``tracker``: the DINOv3 patch-feature tracker and the per-episode target state;
- ``hindsight``: training targets from a clip's own future (ROCKET-style).
"""
