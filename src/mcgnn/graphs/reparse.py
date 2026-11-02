"""Stored annotation rows re-read from their raw answers with the current parser (free).

Every stored row keeps Qwen's raw answers (``TickRecord.to_json``, "raw"). When
the parser changes after a run (e.g. footage routing kept, 2026-10-14), the run's
graphs are brought up to date by re-reading those answers, not by paying for the
calls again (AGENTS.md, "Never pay twice for the same result"). Comparisons
between runs (the answer formats; stage 2's gate before stage 3) re-read both
sides, so neither carries an older parser's mistakes.

What Qwen saw is not changed: the memory each call was given (``memory_in``),
the frames, slots and game record are the run's own. Only the reading of the
answers is redone: the belief graph (slots not on the close-up dropped, as the
annotation does), the new memory, the footage subgraph and its commands.
"""

from __future__ import annotations

from typing import Any

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.annotate import TickRecord
from mcgnn.graphs.prompts import parse_belief, parse_command
from mcgnn.graphs.schema import keep_shown_slots
from mcgnn.graphs.slots import Slot

FRAME_WIDTH, FRAME_HEIGHT = 640, 360  # the game frame (boxes only; none are asked for)


def reparse_row(
    row: dict[str, Any],
    answer_format: str = "json",
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> dict[str, Any]:
    """``row`` with every answer re-read from its raw text in ``answer_format``.

    ``width`` × ``height``: the run's frame size, which scales any box Qwen wrote.
    """
    raw = row["raw"]
    shown = {label for label, *_ in row["slots"]}
    belief = parse_belief(raw["belief"], width, height, answer_format)
    keep_shown_slots(belief.graph, shown)
    written = parse_command(raw["written"], belief.graph, answer_format)
    compared = {
        int(kind.removeprefix("written_")): parse_command(text, belief.graph, answer_format)
        for kind, text in raw.items()
        if kind.startswith("written_")
    }
    labels = [cmd.Command.from_json(c) for c in row["commands"]["labels"]]
    record = TickRecord(
        clip_id=row["clip_id"],
        source=row["source"],
        task=row["task"],
        step=row["step"],
        frame_steps=row["frame_steps"],
        future_steps=row["future_steps"],
        memory_in=row["memory_in"],
        belief=belief,
        written=written,
        labels=labels if row["labelled"] else None,
        slots=[Slot(label, x, y, size) for label, x, y, size in row["slots"]],
        menu=row["menu"],
        compared=compared,
    )
    return record.to_json()
