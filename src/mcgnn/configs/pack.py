"""Config of the pack stage: how the prepared clips' raw files are grouped."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PackConfig:
    """How many large files the raw clips are packed into (one CPU container each)."""

    # About 90 clips (~67 MB) per pack. Extract's n_shards must divide it: shard k
    # reads packs k, k + n_shards, … (mcgnn.stages.extract).
    n_packs: int = 64
