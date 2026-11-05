"""The evaluation stage, run for a memory policy: ``python -m mcgnn.gct.evaluate_main <args.json>``.

Runs ``mcgnn.stages.evaluate`` unchanged (same harness as every other policy,
AGENTS.md "Build on what already exists"), with two additions made here, at
import, so the spawned simulator workers (which import this module as their
``__mp_main__``) see them too, and so ``stages.evaluate`` and
``evaluation.tasks`` keep their code, and every earlier evaluation its key:

1. ``MemoryAgent`` (``gct.live``) serves the actions in place of ``Agent``.
2. The mining task ``mine_block:iron_ore`` (U46: the evaluation is crafting
   table, kill sheep and mining). JARVIS-VLA's suite has "mine iron ore" with
   a 500-step cap (research/benchmarks/task-suite.md); its config could not be
   read from this session (GitHub blocked), so the setup follows MineStudio's
   own ``benchmark/task_configs/simple/mine_iron_ore.yaml`` (read 2026-11-05
   from the installed package): a stone pickaxe in the main hand and a 2×2×2
   block of iron ore filled at ``~2 ~ ~2`` to ``~3 ~1 ~3`` from the player.
"""

from __future__ import annotations

from mcgnn.evaluation import tasks
from mcgnn.gct.live import MemoryAgent
from mcgnn.stages import evaluate

MINE_IRON_ORE = tasks.TaskSpec(
    event_key="mine_block:iron_ore",
    reward_event="mine_block",
    reward_object="iron_ore",
    max_steps=500,
    world_seed=tasks.BASE_SEED,
    init_inventory=(tasks.InventoryItem(slot=0, type="stone_pickaxe", quantity=1),),
    commands=("/execute as @p at @s run fill ~2 ~ ~2 ~3 ~1 ~3 minecraft:iron_ore",),
    source="minestudio benchmark/task_configs/simple/mine_iron_ore.yaml (setup); "
    "JARVIS-VLA mine category (500-step cap)",
)
tasks.TASKS.setdefault(MINE_IRON_ORE.event_key, MINE_IRON_ORE)
evaluate.Agent = MemoryAgent  # the stage looks the name up when it builds its agent

TASKS_EVALUATED = ("craft_item:crafting_table", "kill_entity:sheep", "mine_block:iron_ore")

if __name__ == "__main__":
    evaluate.main()
