"""Config of the prepare stage: which GameWAM clips, and how they are split."""

from __future__ import annotations

from dataclasses import dataclass

# Hugging Face commit of Yunncheng/gamewam-minecraft (main on 2026-10-11, last
# modified 2026-09-11). Pinned so a dataset update cannot change a cached result.
GAMEWAM_REVISION = "80c60ccbc8761131f5b89fb0c1a4dda9614d690f"


@dataclass(frozen=True)
class PrepareConfig:
    """Which GameWAM clips to use and how to split them."""

    splits: tuple[str, ...] = ("6xx", "7xx", "8xx", "9xx", "10xx")
    n_family_extra: int = 3000  # non-target clips from the same event families
    val_fraction: float = 0.1  # by player (see mcgnn.data.gamewam.player_of)
    seed: int = 0
    revision: str = GAMEWAM_REVISION
