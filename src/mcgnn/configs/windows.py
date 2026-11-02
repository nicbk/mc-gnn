"""Config of the window stage: which GameWAM clips get a 30 s window from their raw segment.

The user decided (2026-10-13, option 3 of features/system2-graph/e5-design.md,
"Window length") to keep GameWAM's 4.8 s clips and add a few hundred 30 s
windows for multi-step tasks, where memory and subgoals matter. The groups,
counts and seed below are the agent's choice, **awaiting the user's review**
(features/system2-graph/e5-spec.md, "Agent choices awaiting review").
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mcgnn.configs.prepare import PrepareConfig


@dataclass(frozen=True)
class WindowGroup:
    """One family of multi-step tasks and how many windows it gets.

    Attributes:
        name: a short label, used in summaries and to seed the group's draw.
        events: GameWAM event keys (``episodes.jsonl`` ``event_key``) whose
            clips may be a window's source.
        count: windows wanted, training and validation together.
    """

    name: str
    events: tuple[str, ...]
    count: int


# The default mix, 300 windows. Every event below has 290-326 GameWAM clips
# (GameWAM caps an event at about 326), so a group draws its events about
# equally. In GameWAM, "craft_item" counts furnace output too, which is how
# smelting appears in the index.
DEFAULT_GROUPS: tuple[WindowGroup, ...] = (
    # The two evaluation tasks (research/benchmarks/task-suite.md). Finding,
    # approaching and chasing a sheep, and gathering wood then crafting, both
    # start well before GameWAM's 4.8 s clip.
    WindowGroup("kill a sheep", ("kill_entity:sheep",), 40),
    WindowGroup("craft a crafting table", ("craft_item:crafting_table",), 40),
    # Crafting chains: each needs a crafting table and items made first
    # (planks, sticks, cobblestone, ingots, diamonds).
    WindowGroup(
        "tool chain",
        (
            "craft_item:wooden_pickaxe",
            "craft_item:stone_pickaxe",
            "craft_item:iron_pickaxe",
            "craft_item:diamond_pickaxe",
            "craft_item:furnace",
        ),
        100,
    ),
    # Smelting: place or open a furnace, add fuel and input, wait, take the output.
    WindowGroup(
        "smelting",
        (
            "craft_item:iron_ingot",
            "craft_item:gold_ingot",
            "craft_item:charcoal",
            "craft_item:glass",
            "craft_item:stone",
            "craft_item:cooked_beef",
            "craft_item:cooked_porkchop",
            "craft_item:cooked_mutton",
            "craft_item:cooked_chicken",
        ),
        60,
    ),
    # Long mining: obsidian takes about 9.4 s with a diamond pickaxe; ores
    # are found by digging down or along a cave, with the right tool held.
    WindowGroup(
        "long mining",
        (
            "mine_block:obsidian",
            "mine_block:diamond_ore",
            "mine_block:iron_ore",
            "mine_block:gold_ore",
        ),
        60,
    ),
)


@dataclass(frozen=True)
class WindowConfig:
    """Which clips get a window, and how long it is.

    The split is ``base``'s, by player (``base.val_fraction``), so a window
    is on the side of the player it was cut from. ``base.splits`` and
    ``base.revision`` name the GameWAM index read.

    Attributes:
        base: the prepare config whose split and index are used.
        groups: the task families and their window counts.
        window_frames: window length in GameWAM's frame space (600 = 30 s).
        seed: seeds each group's draw (one generator per group and side).
    """

    base: PrepareConfig = field(default_factory=PrepareConfig)
    groups: tuple[WindowGroup, ...] = DEFAULT_GROUPS
    window_frames: int = 600
    seed: int = 0
