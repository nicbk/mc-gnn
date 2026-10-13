"""Do Qwen's commands track what the player did? Per-action agreement against the labels.

E5 (features/system2-graph/e5-design.md, "Commands", user 2026-10-13): Qwen
is not expected to reproduce the labels' exact combination of actions; what
matters is that its commands generally follow what the player did. Each
tick's commands, Qwen's and the labels' (``mcgnn.graphs.commands.clip_commands``),
are reduced to coarse channels (``mcgnn.graphs.commands.channels``: camera
left/right, camera up/down, moving forward, attack, use, jump, inventory),
and each channel is scored separately.

The score is **balanced accuracy**: for each label the player actually
showed, the share of those ticks where Qwen gave the same label, averaged
over the labels shown. A constant answer ("never attack", or always the most
common label) scores ``1 / k`` for ``k`` labels shown, so ``chance`` is that,
and "tracks" means clearly above it. Plain accuracy would reward always
answering the commonest label, which on rare actions looks excellent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from mcgnn.graphs.commands import CHANNELS, Command, channels


def channel_scores(pairs: list[tuple[list[Command], list[Command]]]) -> dict[str, dict[str, Any]]:
    """Per-channel agreement of ``(qwen, player)`` command lists, one pair per tick.

    Returns, per channel: ``n`` ticks; ``player`` and ``qwen`` label counts;
    ``recall`` per label the player showed (the share of its ticks where
    Qwen agreed); ``balanced_accuracy`` (their mean, None if no ticks);
    ``chance`` (``1 / k``); and ``accuracy`` with ``majority`` (the accuracy
    of always answering the player's commonest label), for reference.
    """
    out: dict[str, dict[str, Any]] = {}
    labelled = [(channels(q), channels(p)) for q, p in pairs]
    for name in CHANNELS:
        player = Counter(p[name] for _, p in labelled)
        qwen = Counter(q[name] for q, _ in labelled)
        hits = Counter(p[name] for q, p in labelled if q[name] == p[name])
        recall = {label: hits[label] / n for label, n in player.items()}  # unrounded
        n_ticks = len(labelled)
        out[name] = {
            "n": n_ticks,
            "player": dict(player),
            "qwen": dict(qwen),
            "recall": {label: round(r, 3) for label, r in recall.items()},
            "balanced_accuracy": (round(sum(recall.values()) / len(recall), 3) if recall else None),
            "chance": round(1 / len(recall), 3) if recall else None,
            "accuracy": round(sum(hits.values()) / n_ticks, 3) if n_ticks else None,
            "majority": round(max(player.values()) / n_ticks, 3) if n_ticks else None,
        }
    return out
