"""Config of the feature-extraction stage."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureConfig:
    """Which frozen encoder, how often to sample decision steps, and how to split the work."""

    encoder: str = "vjepa2_vitl"  # key of mcgnn.features.encoders.ENCODERS
    ticks_per_step: int = 4  # 20 Hz frames per 5 Hz decision step
    n_shards: int = 8  # clips are split over this many GPU containers, run in parallel
