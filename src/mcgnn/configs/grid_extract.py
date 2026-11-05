"""Config of the grid-extraction stage (``mcgnn.stages.grid_extract``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GridFeatureConfig:
    """Which frozen encoder, the decision-step rate, and how to split the work.

    Attributes:
        encoder: key of ``mcgnn.features.encoders.ENCODERS``; DINOv3 only (it needs a CLS).
        ticks_per_step: 20 Hz frames per 5 Hz decision step (U35: the design runs at 5 Hz).
        n_shards: GPU containers run in parallel; must divide the pack count.
    """

    encoder: str = "dinov3_vitl"
    ticks_per_step: int = 4
    n_shards: int = 8
