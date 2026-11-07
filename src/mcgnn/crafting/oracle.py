"""The oracle: a scripted policy that knows the recipe and the layout (gate 2).

It decides as the dataset's script does: for each ingredient, material first,
pick its stack up into the first cell, place one more per remaining cell, then
put the rest back where it came from (now empty); then take the output into
an empty slot, then stop. Through the executor and the evaluation task it
must craft at least 95% of trials of every evaluated recipe before any
policy is evaluated: the harness's known-answer check and the ceiling.
"""

from __future__ import annotations

from mcgnn.crafting.layout import HELD_NODE, OUTPUT, ROLES
from mcgnn.crafting.parse import STOP
from mcgnn.crafting.recipes import cells
from mcgnn.crafting.task import PLAYER_SLOTS, Layout


def plan(layout: Layout) -> list[tuple[int, int]]:
    """The oracle's decisions ``(source, target)`` for ``layout``, ending with stop."""
    want = cells(layout.recipe)
    stacks = dict(layout.stacks)
    out: list[tuple[int, int]] = []
    material_first = sorted(set(want.values()), key=lambda item: item == "stick")
    for item in material_first:
        source = next(s for s, (t, _) in stacks.items() if t == item)
        count = stacks[source][1]
        targets = [c for c, t in sorted(want.items()) if t == item]
        out.append((source, targets[0]))
        out += [(HELD_NODE, c) for c in targets[1:]]
        if count > len(targets):
            out.append((HELD_NODE, source))  # the rest back where it came from
        else:
            del stacks[source]
    free = next(int(s) for s in PLAYER_SLOTS if int(s) not in stacks)
    out += [(int((ROLES == OUTPUT).nonzero()[0][0]), free), (STOP, STOP)]
    return out


class Oracle:
    """The policy interface (``evaluate.Policy``) over ``plan``."""

    def __init__(self, layout: Layout):
        """Plan the decisions for ``layout`` (``plan``)."""
        self.steps = plan(layout)

    def start(self, task_text: str) -> None:
        """Begin a trial: restart at the first step (``task_text`` is not used)."""
        self.i = 0

    def decide(self, frame, cursor) -> tuple[int, int]:
        """The next planned ``(source, target)``; the last step (stop) repeats.

        ``frame`` and ``cursor`` are not used.
        """
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        return step
