"""Benchmark task specifications, transcribed from JARVIS-VLA's released configs.

research/benchmarks/task-suite.md adopts JARVIS-VLA's programmatic MCU
evaluation unchanged. Each spec below is the merge of a task config with its
category's ``base.yaml``, in the order Hydra applies them (base first, task
second). Tasks whose configs were not released are written in exactly the
same pattern as a released task of the same category, and say so.

What JARVIS-VLA's ``evaluate.py`` does with these fields:

- A **fresh simulator per trial**, created with the world seed. Its first
  ``reset()`` is a hard reset at the seed's spawn point; ``FastResetCallback``
  only teleports on later resets, so every trial starts at the same place.
- ``InitInventoryCallback`` fills the inventory ("zero" distraction items),
  ``CommandsCallback`` runs the commands, ``SummonMobsCallback`` spawns mobs.
- ``need_gui`` without a crafting table or furnace: one no-op step, then one
  ``inventory`` key press if no menu is open yet. These steps happen before
  the step budget starts.
- Success is the first step whose reward is positive, within ``max_frames``
  steps (the rollout scripts' step caps).

Their ``camera_config`` (mu-law, binsize 1, mu 20) only affects actions
given as agent indices; this project steps the simulator with env actions
decoded by ``mcgnn.actions.VPTActionCodec``, so it does not apply.
"""

from __future__ import annotations

from dataclasses import dataclass

CONFIG_ROOT = "https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config"
BASE_SEED = 19961103  # every category's base.yaml


@dataclass(frozen=True)
class InventoryItem:
    """One ``init_inventory`` entry; ``quantity`` may be a condition such as ``">3"``."""

    slot: int
    type: str
    quantity: int | str


@dataclass(frozen=True)
class Mob:
    """One ``mobs`` entry: spawned at a random offset (blocks) from the player."""

    name: str
    number: int
    range_x: tuple[float, float]
    range_z: tuple[float, float]


@dataclass(frozen=True)
class TaskSpec:
    """Everything needed to set up and score one benchmark task."""

    event_key: str  # GameWAM event key; also the policy's task token
    reward_event: str  # MineStudio RewardsCallback event
    reward_object: str
    max_steps: int  # 20 Hz ticks: the rollout script's max_frames
    world_seed: int
    init_inventory: tuple[InventoryItem, ...]
    mobs: tuple[Mob, ...] = ()
    commands: tuple[str, ...] = ()
    open_inventory: bool = False  # need_gui with no crafting table or furnace
    preferred_spawn_biome: str | None = None
    biomes: tuple[str, ...] = ("plains",)  # candidate_preferred_spawn_biome
    random_tp_range: int = 1000
    start_time: int = 0
    source: str = ""  # the released config this spec follows


TASKS: dict[str, TaskSpec] = {
    # Released: config/craft/craft_crafting_table.yaml over config/craft/base.yaml,
    # step cap 400 from scripts/evaluate/rollout-gui.sh.
    "craft_item:crafting_table": TaskSpec(
        event_key="craft_item:crafting_table",
        reward_event="craft_item",
        reward_object="crafting_table",
        max_steps=400,
        world_seed=BASE_SEED,
        init_inventory=(InventoryItem(slot=14, type="oak_planks", quantity=">3"),),
        open_inventory=True,
        source=f"{CONFIG_ROOT}/craft/craft_crafting_table.yaml",
    ),
    # Not released. Written in the pattern of config/kill/kill_zombie.yaml over
    # config/kill/base.yaml (step cap 300, scripts/evaluate/rollout-kill.sh),
    # minus what is specific to zombies: the "/time set night" command (zombies
    # burn in daylight) and the zombie config's own world seed, so the base seed
    # applies. The kill base sets preferred_spawn_biome "plains".
    "kill_entity:sheep": TaskSpec(
        event_key="kill_entity:sheep",
        reward_event="kill_entity",
        reward_object="sheep",
        max_steps=300,
        world_seed=BASE_SEED,
        init_inventory=(InventoryItem(slot=0, type="diamond_sword", quantity=1),),
        mobs=(Mob(name="sheep", number=1, range_x=(-2, 2), range_z=(3, 10)),),
        preferred_spawn_biome="plains",
        source=f"{CONFIG_ROOT}/kill/kill_zombie.yaml (pattern)",
    ),
    # Released: config/kill/kill_zombie.yaml over config/kill/base.yaml (read from the
    # repository at commit 0aafd2ed0ba9270f40d710440ca70cdc3fa48a11, 2025-08-27), step cap
    # 300 from scripts/evaluate/rollout-kill.sh. Its "teleport" field is unused: the
    # TeleportCallback line of jarvisvla/evaluate/evaluate.py is commented out. E5's held-out
    # mob (user, 2026-10-14): System 1 never trains or validates on zombie clips.
    "kill_entity:zombie": TaskSpec(
        event_key="kill_entity:zombie",
        reward_event="kill_entity",
        reward_object="zombie",
        max_steps=300,
        world_seed=3001859308298079279,
        init_inventory=(InventoryItem(slot=0, type="diamond_sword", quantity=1),),
        mobs=(Mob(name="zombie", number=1, range_x=(-2, 2), range_z=(3, 10)),),
        commands=("/time set night",),
        preferred_spawn_biome="plains",
        source=f"{CONFIG_ROOT}/kill/kill_zombie.yaml",
    ),
}
