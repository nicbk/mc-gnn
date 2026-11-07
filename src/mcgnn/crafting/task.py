"""The crafting evaluation task: a crafting table's GUI open, the ingredients at random slots.

Built on the project's harness (``mcgnn.evaluation.tasks.TaskSpec`` and
``evaluation.worker._make_sim``), so the simulator, world seed, reward and
inventory callbacks are the ones every other evaluation uses.

A **trial** (``layout_for``), drawn from its own seed:

- each ingredient of the recipe as one stack at a random inventory or hotbar
  slot, its count what the recipe needs plus 0-2 (the dataset's stacks hold
  2-5);
- with probability ``DISTRACTOR_P``, 1-2 distractor stacks (``recipes.DISTRACTORS``),
  as some dataset episodes have;
- a crafting table set under the player, who looks down at it and right-clicks
  it (``open_table``), as in the replay check (features/relational-crafting/
  data-findings.md); the cursor then starts at the screen centre, as in the data.

Success is the game's ``craft_item`` event for the recipe's item.

**One simulator for many trials** (``Session``): launching Minecraft takes about
a minute, a reset a few seconds. A session keeps the simulator of its first trial
and, before each later trial, closes the GUI (the ``inventory`` key), clears the
inventory (``/clear``: ``/replaceitem`` only sets the slots it names), gives the
inventory callback the new layout and the reward callback the new recipe, and
resets. The reward callback counts the recipe's item from the reset on
(``RewardsCallback.after_reset``: a delta of the game's ``craft_item`` statistic),
so a reused simulator scores a trial as a fresh one would. Every arm is evaluated the same
way. Each trial's world position is the fast reset's random teleport, drawn from
the trial's seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mcgnn.crafting.layout import HOTBAR, INVENTORY, ROLES, mc_slot
from mcgnn.crafting.recipes import DISTRACTORS, all_recipes, ingredients
from mcgnn.evaluation.tasks import BASE_SEED, InventoryItem, TaskSpec

DISTRACTOR_P = 0.3
OPEN_COMMANDS = ("/setblock ~ ~-1 ~ minecraft:crafting_table", "/tp @p ~ ~ ~ 0 90")
MAX_OPEN_TICKS = 40  # ticks to wait for the GUI to open, per try
OPEN_TRIES, SETTLE_TICKS = 4, 20
PLAYER_SLOTS = np.flatnonzero(np.isin(ROLES, (INVENTORY, HOTBAR)))  # layout ids 10-45


@dataclass(frozen=True)
class Layout:
    """A trial's starting inventory: ``{layout slot id: (item, count)}``."""

    recipe: str
    seed: int
    stacks: dict[int, tuple[str, int]]


def layout_for(recipe: str, seed: int) -> Layout:
    """The trial's inventory, from its own generator (module docstring)."""
    # The recipe is part of the stream: with the seed alone, trial k of every recipe put its
    # stacks in the same slots (seen 2026-11-06).
    rng = np.random.default_rng([seed, 7, all_recipes().index(recipe)])
    items = [(item, n + int(rng.integers(0, 3))) for item, n in ingredients(recipe).items()]
    if rng.random() < DISTRACTOR_P:
        names = rng.choice(DISTRACTORS, size=int(rng.integers(1, 3)), replace=False)
        items += [(str(x), int(rng.integers(1, 6))) for x in names]
    slots = rng.choice(PLAYER_SLOTS, size=len(items), replace=False)
    return Layout(recipe, seed, {int(s): it for s, it in zip(slots, items, strict=True)})


def spec_for(layout: Layout) -> TaskSpec:
    """The ``TaskSpec`` of a trial.

    reward on crafting the recipe's item, ``layout``'s stacks as the initial inventory.
    """
    item = layout.recipe
    return TaskSpec(
        event_key=f"craft_item:{item}",
        reward_event="craft_item",
        reward_object=item,
        max_steps=10_000,  # the trial's budget is in decisions (``evaluate``), not ticks
        world_seed=BASE_SEED,
        init_inventory=tuple(
            InventoryItem(slot=mc_slot(s), type=t, quantity=q)
            for s, (t, q) in layout.stacks.items()
        ),
        commands=OPEN_COMMANDS,
    )


def open_table(sim: Any) -> tuple[dict, dict]:
    """After ``reset``: right-click the table under the player and wait for its GUI.

    Returns the first observation and info with the GUI open. After a fast
    reset's teleport the player can still be falling when the commands place
    the table, so the table ends up out of reach (seen 2026-11-06): each failed
    try waits ``SETTLE_TICKS``, places the table and looks down again
    (``OPEN_COMMANDS``), and right-clicks again, up to ``OPEN_TRIES`` times;
    then it raises.
    """
    for attempt in range(OPEN_TRIES):
        if attempt:
            for _ in range(SETTLE_TICKS):
                sim.step(sim.noop_action())
            for command in OPEN_COMMANDS:
                sim.env.execute_cmd(command)
        for _ in range(3):
            obs, _, _, _, info = sim.step(sim.noop_action())
        use = sim.noop_action()
        use["use"] = 1
        obs, _, _, _, info = sim.step(use)
        for _ in range(MAX_OPEN_TICKS):
            obs, _, _, _, info = sim.step(sim.noop_action())
            if info.get("isGuiOpen", False):
                for _ in range(5):  # let the GUI finish drawing its slots
                    obs, _, _, _, info = sim.step(sim.noop_action())
                return obs, info
    raise RuntimeError(f"the crafting table's GUI did not open in {OPEN_TRIES} tries")


class Session:
    """One simulator reused across trials and recipes (module docstring)."""

    def __init__(self) -> None:
        """No simulator yet; ``start`` launches it."""
        self.sim: Any = None
        self.recipe: str | None = None

    def start(self, layout: Layout) -> tuple[Any, dict, dict]:
        """The simulator reset for ``layout`` with the table's GUI open: ``(sim, obs, info)``."""
        import random

        from minestudio.simulator.callbacks import InitInventoryCallback, RewardsCallback

        if self.sim is None:
            self.close()
            self.sim, obs, info = start(layout)
            self.recipe = layout.recipe
            return self.sim, obs, info
        sim = self.sim
        close = sim.noop_action()
        close["inventory"] = 1
        sim.step(close)
        for _ in range(3):
            sim.step(sim.noop_action())
        sim.env.execute_cmd("/clear @p")
        (inventory,) = [c for c in sim.callbacks if isinstance(c, InitInventoryCallback)]
        (rewards,) = [c for c in sim.callbacks if isinstance(c, RewardsCallback)]
        rewards.reward_cfg = [{"event": "craft_item", "max_reward_times": 1, "reward": 1.0,
                               "objects": [layout.recipe],
                               "identity": f"craft_item:{layout.recipe}"}]  # fmt: skip
        self.recipe = layout.recipe
        inventory.init_inventory = [
            {"slot": i.slot, "type": i.type, "quantity": i.quantity}
            for i in spec_for(layout).init_inventory
        ]
        random.seed(layout.seed)
        np.random.seed(layout.seed)  # noqa: NPY002 -- the fast reset draws from the global
        sim.reset()
        obs, info = open_table(sim)
        return sim, obs, info

    def close(self) -> None:
        """Close the simulator, if any."""
        if self.sim is not None:
            self.sim.close()
        self.sim, self.recipe = None, None


def start(layout: Layout) -> tuple[Any, dict, dict]:
    """A simulator for the trial, reset, with the table's GUI open: ``(sim, obs, info)``."""
    import random

    from mcgnn.evaluation.worker import _make_sim

    random.seed(layout.seed)
    np.random.seed(layout.seed)  # noqa: NPY002 -- MineStudio's callbacks draw from the global
    sim = _make_sim(spec_for(layout))
    sim.np_random = np.random.default_rng(layout.seed)
    sim.reset()
    obs, info = open_table(sim)
    return sim, obs, info
