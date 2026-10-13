"""What a training run's data covers: clips, decision steps and hours, by event family and event.

Every training record carries one (``mcgnn.stages.train``), so architectures
and prior approaches can be compared at a known amount of data, not only by
their scores (AGENTS.md, "A result is only as good as its record"; the user,
2026-10-13: keep track of the quantity of data, what it covers, and how long
each configuration takes to train on it). Training time, GPU and cost are in
the same record (``train_seconds``, the run record's GPU and cost).
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import numpy.typing as npt

SECONDS_PER_STEP = 0.2  # one decision step: 4 ticks of 20 Hz video


def data_card(
    events: Sequence[str],
    clip_steps: npt.NDArray[np.int64],
    train_clips: npt.NDArray[np.int64],
    val_clips: npt.NDArray[np.int64],
) -> dict[str, Any]:
    """Clips, steps and hours of footage, for training and validation.

    Args:
        events: per clip, its event key (e.g. ``"kill_entity:sheep"``).
        clip_steps: ``(n_clips,)`` decision steps per clip.
        train_clips: indices of the training clips.
        val_clips: indices of the validation clips.

    Returns:
        ``{"train": part, "val": part}``, each with ``total`` and the same
        counts ``by_family`` (``kill_entity``, …) and ``by_event``.
    """

    def part(indices: npt.NDArray[np.int64]) -> dict[str, Any]:
        by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_event: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for c in indices:
            event, steps = str(events[c]), int(clip_steps[c])
            for table, key in ((by_family, event.split(":")[0]), (by_event, event)):
                table[key][0] += 1
                table[key][1] += steps

        def counts(clips: int, steps: int) -> dict[str, Any]:
            hours = steps * SECONDS_PER_STEP / 3600
            return {"clips": clips, "steps": steps, "hours": round(hours, 3)}

        return {
            "total": counts(len(indices), int(sum(int(clip_steps[c]) for c in indices))),
            "by_family": {k: counts(*v) for k, v in sorted(by_family.items())},
            "by_event": {k: counts(*v) for k, v in sorted(by_event.items())},
        }

    return {"train": part(train_clips), "val": part(val_clips)}
