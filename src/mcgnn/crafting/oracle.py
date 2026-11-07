"""The oracle: a scripted policy that knows the recipe and the layout (gate 2).

It decides as the dataset's script does: for each ingredient, material first,
pick its stack up into the first cell, place one more per remaining cell, then
put the rest back where it came from (now empty); then take the output into
an empty slot, then stop. Through the executor and the evaluation task it
must craft at least 95% of trials of every evaluated recipe before any
policy is evaluated: the harness's known-answer check and the ceiling.

It can place a recipe at any valid placement (``recipes.transforms``), and it makes
the shifted start of C14's evaluation (``shifted_prefix``).
"""

from __future__ import annotations

from mcgnn.crafting.layout import HELD_NODE, OUTPUT, ROLES
from mcgnn.crafting.parse import STOP
from mcgnn.crafting.recipes import IDENTITY, Transform, cells, map_cell
from mcgnn.crafting.task import PLAYER_SLOTS, Layout

OUTPUT_SLOT = int((ROLES == OUTPUT).nonzero()[0][0])


def _placed(recipe: str, transform: Transform) -> dict[int, str]:
    """``{grid cell: item}`` of ``recipe`` at ``transform``."""
    return {map_cell(c, transform): item for c, item in cells(recipe).items()}


def _fill(want: dict[int, str], stacks: dict[int, tuple[str, int]]) -> list[tuple[int, int]]:
    """Decisions that put ``want``'s items into its cells from ``stacks``, take the output, stop.

    ``stacks``: ``{slot: (item, count)}``, changed as stacks are used up.
    """
    out: list[tuple[int, int]] = []
    for item in sorted(set(want.values()), key=lambda i: i == "stick"):  # material first
        source = next(s for s, (t, _) in stacks.items() if t == item)
        count = stacks[source][1]
        targets = [c for c, t in sorted(want.items()) if t == item]
        out.append((source, targets[0]))
        out += [(HELD_NODE, c) for c in targets[1:]]
        if count > len(targets):
            out.append((HELD_NODE, source))  # the rest back where it came from
            stacks[source] = (item, count - len(targets))
        else:
            del stacks[source]
    free = next(int(s) for s in PLAYER_SLOTS if int(s) not in stacks)
    return [*out, (OUTPUT_SLOT, free), (STOP, STOP)]


def plan(layout: Layout, transform: Transform = IDENTITY) -> list[tuple[int, int]]:
    """The oracle's decisions ``(source, target)`` for ``layout`` at ``transform``, then stop."""
    return _fill(_placed(layout.recipe, transform), dict(layout.stacks))


def shifted_prefix(layout: Layout, transform: Transform) -> list[tuple[int, int]]:
    """C14's shifted start: the decisions the executor makes before the policy takes over.

    The recipe's first material item goes to its cell under ``transform`` (a shifted or
    mirrored placement), and the rest of the stack goes back to its slot when there is a
    rest, so the policy starts with nothing held and one item showing where the pattern is.
    """
    source, first = plan(layout, transform)[0]
    prefix = [(source, first)]
    if layout.stacks[source][1] > 1:
        prefix.append((HELD_NODE, source))
    return prefix


def after_prefix(layout: Layout, transform: Transform) -> list[tuple[int, int]]:
    """The oracle's own decisions after ``shifted_prefix``: the remaining cells, take, stop."""
    want = _placed(layout.recipe, transform)
    source, first = plan(layout, transform)[0]
    del want[first]
    stacks = dict(layout.stacks)
    item, count = stacks[source]
    if count > 1:
        stacks[source] = (item, count - 1)
    else:
        del stacks[source]
    return _fill(want, stacks)


class Oracle:
    """The policy interface (``evaluate.Policy``) over ``plan``."""

    def __init__(self, layout: Layout, transform: Transform = IDENTITY, shifted: bool = False):
        """Plan ``layout`` at ``transform``; ``shifted``: after C14's prefix (``after_prefix``)."""
        self.steps = after_prefix(layout, transform) if shifted else plan(layout, transform)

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
