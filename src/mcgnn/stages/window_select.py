"""Which GameWAM clips get a 30 s window, and in which order they are tried.

Pure functions, no I/O; ``mcgnn.stages.windows`` runs them on GameWAM's index.

**Strata.** Each group of ``WindowConfig.groups`` is split into a training
and a validation stratum by player, with the project's own rule
(``mcgnn.data.gamewam.is_validation`` on the source clip's player). A window
keeps its source clip's ``raw_file_name``, hence its player, hence its side:
a window of a validation player can never be a training window. The group's
count is shared between the two sides in proportion to the eligible clips
on each side, so validation gets windows too.

**Order.** Each stratum's eligible clips are shuffled by a generator of its
own, seeded from ``(seed, group name, side)``. Adding or reordering a group
therefore changes no other stratum's order.

**Filling** (``fill``). Clips are tried in that order until each stratum has
its quota. A segment that is no longer served (HTTP 404) or that does not
reproduce GameWAM's clip is skipped and the next clip is tried. At most one
window is cut per raw segment, so windows never share frames. Which stratum
claims a segment first is fixed: clips are claimed wave by wave, and within a
wave strata in config order (each group's training stratum, then its
validation one), each in rank order. The result depends only on the config,
the index and which segments are served, never on which download finished
first.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcgnn.data import gamewam
from mcgnn.data.vpt_windows.ticks import GAMEWAM_BIAS

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mcgnn.configs.windows import WindowConfig
    from mcgnn.data.vpt_windows import SourceClip

# Outcome statuses of one attempt to cut a window.
CUT = "cut"
MISSING = "missing"  # the raw segment answers HTTP 404
MISMATCH = "mismatch"  # the segment does not reproduce GameWAM's clip (cut_window's ValueError)


@dataclass(frozen=True)
class Stratum:
    """One side (training or validation) of one group, with its clips in the order tried.

    Attributes:
        group: the ``WindowGroup`` name.
        validation: the side, by player.
        quota: windows wanted on this side.
        candidates: eligible source clips, in the order they are tried.
    """

    group: str
    validation: bool
    quota: int
    candidates: tuple[SourceClip, ...]

    @property
    def side(self) -> str:
        """``"validation"`` or ``"training"``."""
        return "validation" if self.validation else "training"


@dataclass(frozen=True)
class Outcome:
    """What happened when one source clip's window was cut.

    Attributes:
        status: ``CUT``, ``MISSING`` or ``MISMATCH``.
        detail: for ``CUT``, the window's prepared row (``row``), index
            record (``record``) and download and timing numbers; otherwise
            the reason.
    """

    status: str
    detail: dict[str, Any]


@dataclass(frozen=True)
class Attempt:
    """One source clip tried for a stratum, and its outcome."""

    stratum: Stratum
    source: SourceClip
    outcome: Outcome


def min_anchor_frame(window_frames: int) -> int:
    """The earliest raw event frame whose window can hold ``window_frames`` kept frames.

    A window ends ``GAMEWAM_BIAS`` kept frames after the event, and kept
    frames are a subset of raw frames, so an event at raw frame ``t`` has at
    most ``t + 1 + BIAS`` kept frames up to the window's end. Earlier events
    always give a short window; later ones usually give a full one (idle
    frames are skipped, so not always).
    """
    return window_frames - 1 - GAMEWAM_BIAS


def is_validation(source: SourceClip, val_fraction: float) -> bool:
    """The source clip's side of the project's split (by its player)."""
    return gamewam.is_validation(source.as_clip(), val_fraction)


def strata(sources: Sequence[SourceClip], cfg: WindowConfig) -> list[Stratum]:
    """The training and validation strata of every group, in config order.

    Args:
        sources: GameWAM's clips (every split of ``cfg.base.splits``).
        cfg: the window config.

    Returns:
        Two strata per group (training, then validation). Quotas are the
        group's count shared in proportion to the eligible clips on each
        side (rounded; never more than the side has).
    """
    first_frame = min_anchor_frame(cfg.window_frames)
    eligible = [s for s in sources if s.event_anchor_time >= first_frame]
    result: list[Stratum] = []
    for group in cfg.groups:
        pool = sorted((s for s in eligible if s.event_key in group.events), key=lambda s: s.clip_id)
        sides = {
            False: [s for s in pool if not is_validation(s, cfg.base.val_fraction)],
            True: [s for s in pool if is_validation(s, cfg.base.val_fraction)],
        }
        n_validation = round(group.count * len(sides[True]) / len(pool)) if pool else 0
        quotas = {True: n_validation, False: group.count - n_validation}
        for validation in (False, True):
            ranked = list(sides[validation])
            side = "validation" if validation else "training"
            # str seeds are hashed with SHA-512 by `random`, so the order does
            # not depend on PYTHONHASHSEED.
            random.Random(f"{cfg.seed}/{group.name}/{side}").shuffle(ranked)
            result.append(
                Stratum(
                    group=group.name,
                    validation=validation,
                    quota=min(quotas[validation], len(ranked)),
                    candidates=tuple(ranked),
                )
            )
    return result


def fill(
    plan: Sequence[Stratum], run_wave: Callable[[list[SourceClip]], list[Outcome]]
) -> list[Attempt]:
    """Try clips in order until every stratum has its quota of cut windows.

    Works in waves: each wave takes, from every stratum in order, as many
    untried clips as it still needs, skipping clips whose segment is
    claimed already; ``run_wave`` cuts them (in parallel, if it likes) and
    returns their outcomes in the same order. A failed clip's place is
    taken in the next wave. Because a wave never asks for more than a
    stratum still needs, a stratum ends with exactly its first ``quota``
    successful clips in rank order, among the clips whose segment no other
    stratum's window took (fewer if it runs out).

    Args:
        plan: the strata (``strata``).
        run_wave: cuts a list of source clips; returns one ``Outcome`` each,
            in order.

    Returns:
        Every attempt, in the order made (wave by wave, strata in order).
    """
    cut_count = [0] * len(plan)
    next_rank = [0] * len(plan)
    claimed: set[str] = set()  # raw segments with a window, or one being cut
    attempts: list[Attempt] = []
    while True:
        wave: list[tuple[int, SourceClip]] = []
        for i, stratum in enumerate(plan):
            needed = stratum.quota - cut_count[i]
            while needed > 0 and next_rank[i] < len(stratum.candidates):
                source = stratum.candidates[next_rank[i]]
                next_rank[i] += 1
                if source.raw_file_name in claimed:
                    continue  # one window per segment
                claimed.add(source.raw_file_name)
                wave.append((i, source))
                needed -= 1
        if not wave:
            return attempts
        outcomes = run_wave([source for _, source in wave])
        for (i, source), outcome in zip(wave, outcomes, strict=True):
            attempts.append(Attempt(plan[i], source, outcome))
            if outcome.status == CUT:
                cut_count[i] += 1
            elif outcome.status == MISMATCH:
                # Another clip of the segment may still reproduce; a missing
                # segment stays claimed (every clip of it is missing).
                claimed.discard(source.raw_file_name)
            elif outcome.status != MISSING:
                raise ValueError(f"unknown outcome {outcome.status!r} for {source.clip_id}")
