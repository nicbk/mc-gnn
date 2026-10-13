"""Config of the supplement stage: more GameWAM clips, added to an existing selection."""

from __future__ import annotations

from dataclasses import dataclass, field

from mcgnn.configs.prepare import PrepareConfig


@dataclass(frozen=True)
class SupplementConfig:
    """Every clip of ``families`` that ``base`` did not already select.

    The default adds the remaining kill clips (6,755 in GameWAM across 59 mobs,
    904 already selected), for more examples of approaching and tracking a
    moving target.
    """

    base: PrepareConfig = field(default_factory=PrepareConfig)
    families: tuple[str, ...] = ("kill_entity:",)
