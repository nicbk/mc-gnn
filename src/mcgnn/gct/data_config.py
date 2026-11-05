"""Which windows the graph-contrastive experiment trains on (U28, U37, A14).

60 s windows (1,200 kept frames at 20 Hz; 300 decision steps at 5 Hz), each
ending at a game event, cut from OpenAI's raw VPT recordings by the existing
window stage (``mcgnn.stages.windows``) with only its config changed. The
user asked for "high quality and diversity data, as long as we have or can
generate the goal" (U37): each family below spans several event types, and a
window's goal is its own event (``mcgnn.gct.data.goal_text``).

Groups and counts are the agent's choice (about 500 windows per family, the
three families of the evaluation, U46): the evaluation tasks (kill sheep,
mine iron ore, craft a crafting table) each sit in a group, with neighbours
for diversity. Every event listed has 217-326 GameWAM clips (checked
2026-11-05); a window needs its event at least 60 s into its segment, and at
most one window is cut per segment, so a group may fall short of its count.
"""

from __future__ import annotations

from mcgnn.configs.grid_extract import GridFeatureConfig
from mcgnn.configs.pack import PackConfig
from mcgnn.configs.windows import WindowConfig, WindowGroup

GROUPS: tuple[WindowGroup, ...] = (
    # Killing: the evaluation's sheep, other passive mobs, and hostile mobs.
    WindowGroup("kill sheep", ("kill_entity:sheep",), 150),
    WindowGroup("kill animals", ("kill_entity:cow", "kill_entity:pig", "kill_entity:chicken"), 150),
    WindowGroup(
        "kill hostiles",
        ("kill_entity:zombie", "kill_entity:skeleton", "kill_entity:spider", "kill_entity:creeper"),
        200,
    ),
    # Mining: the evaluation's iron ore with the other stone-tool blocks, logs, and soft blocks.
    WindowGroup(
        "mine stone and ores",
        ("mine_block:iron_ore", "mine_block:stone", "mine_block:coal_ore", "mine_block:gold_ore"),
        200,
    ),
    WindowGroup(
        "mine logs", ("mine_block:oak_log", "mine_block:birch_log", "mine_block:spruce_log"), 150
    ),
    WindowGroup(
        "mine soft blocks",
        ("mine_block:dirt", "mine_block:sand", "mine_block:gravel", "mine_block:grass_block"),
        150,
    ),
    # Crafting: the evaluation's crafting table, its ingredients, and early tools.
    WindowGroup("craft crafting table", ("craft_item:crafting_table",), 150),
    WindowGroup(
        "craft wood basics",
        (
            "craft_item:oak_planks",
            "craft_item:birch_planks",
            "craft_item:spruce_planks",
            "craft_item:stick",
        ),
        150,
    ),
    WindowGroup(
        "craft early tools",
        (
            "craft_item:wooden_pickaxe",
            "craft_item:stone_pickaxe",
            "craft_item:wooden_axe",
            "craft_item:furnace",
            "craft_item:torch",
            "craft_item:chest",
        ),
        200,
    ),
)

WINDOWS = WindowConfig(groups=GROUPS, window_frames=1200)
PACK = PackConfig()  # 64 packs of about 23 windows (about 280 MB each)
FEATURES = GridFeatureConfig(n_shards=8)
