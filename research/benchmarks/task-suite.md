# Task Suite and Metric

Researched: 2026-10-09. Decided: 2026-10-11.

Which tasks the agents are evaluated on, and how success is scored. The
proposal (due 2026-10-20) must name a public benchmark, its task, and its
metric (see
[course-requirements.md](../../high-level-research/course-requirements.md)).

**Guiding constraint (user, 2026-10-09).** The environment and measurement
must be *established and understood from prior work*. The only new thing
under test is GNN versus non-GNN routing. A simple non-GNN baseline must be
able to reach reasonable performance on well-defined tasks. Otherwise one
failure in an untested evaluation setup could sink the whole project.

## Decision

- **Adopt JARVIS-VLA's programmatic MCU evaluation, unchanged.** These are
  nine tasks with published per-task success rates for five agents,
  covering four categories:

  | Category | Tasks | Step cap |
  |---|---|---|
  | Mine blocks | iron ore, obsidian | 500 |
  | Kill entities | sheep, spider | 300 |
  | Craft items | crafting table, diamond sword, ladder | 400 |
  | Smelt items | cooked beef, iron ingot | 400 |

- **Task setup follows JARVIS-VLA's released configs.** Each task starts
  with what it needs:
  - Crafting starts with the materials in the inventory.
  - Smelting starts with a furnace, coal and ore.
  - Killing starts with a sword and the mob spawned nearby.
  - Mining starts with the right tool.

  Success is the environment's programmatic reward event (`craft_item`,
  `mine_block`, `kill_entity`), counted once. The step caps are the ones
  in their rollout scripts. Configs for the tasks they did not release
  (e.g. sheep, ladder) are written in exactly the same pattern as the
  released ones.
- **Metric: success rate per task over at least 30 trials**, as in the
  paper. Report a 95% Wilson interval, plus category averages.
- **Published reference range (JARVIS-VLA Table 1).** This is what
  "reasonable performance" means for a simple non-GNN baseline:

  | Agent | Iron ore | Obsidian | Sheep | Spider | Crafting table | Diamond sword | Ladder | Cooked beef | Iron ingot |
  |---|---|---|---|---|---|---|---|---|---|
  | VPT-BC | 0.15 | 0.38 | 0.55 | 0.35 | 0.30 | 0.50 | 0.45 | 0.10 | 0.00 |
  | STEVE-1 | 0.20 | 0.35 | 0.30 | 0.75 | 0.45 | 0.20 | 0.70 | 0.25 | 0.40 |
  | GROOT | 0.56 | 0.40 | 0.50 | 0.50 | 0.45 | 0.35 | 0.25 | 0.35 | 0.25 |
  | Qwen2-VL, task fine-tuned | 0.77 | 0.60 | 0.93 | 0.80 | 0.83 | 0.53 | 0.40 | 0.03 | 0.10 |
  | JARVIS-VLA | 0.80 | 0.95 | 0.97 | 0.93 | 0.87 | 0.83 | 0.63 | 0.77 | 0.70 |

- **Step caps (2026-10-13, after the user found sheep episodes too short to
  finish a chase).** A run may use a longer tick budget
  (`EvalConfig.max_steps_override`). It still reports success within the
  published cap, counted from the same trials, and that number stays the
  headline, comparable with Table 1. A trial up to the published cap does
  not depend on the budget, since nothing in the agent reads it. Success
  within the longer budget is a secondary number, labelled with its
  budget.
- **Only the published success rate is reported.** No new metrics are
  introduced. Offline action-prediction scores are training diagnostics,
  not results.
- **The task set is fixed now, before any results.** One exception is
  allowed: a task may be dropped before any model is trained, if the
  training data turns out to contain too few examples of it (see
  [../datasets/training-data.md](../datasets/training-data.md)). The
  reason is recorded.

## Coverage Notes (2026-10-11)

Measured data counts (see
[../datasets/training-data.md](../datasets/training-data.md)) raised two
questions before training:
- **Diamond sword is kept (decided 2026-10-11, user delegated the
  call).** It has only 87 human examples in the whole VPT corpus.
  Dropping it would change the established nine-task protocol, against
  the guiding constraint above. Instead, its data count is reported next
  to its result, and family-level crafting data gives it transfer from
  other recipes.
- **Obsidian** mining takes longer than the 96-frame gate clips. It stays
  in the suite, and training uses longer windows after the gate.

**Positive control:** success detection was confirmed to fire (3 of 3
scripted trials, 2026-10-11; see
[../simulation/simulator-stack.md](../simulation/simulator-stack.md)).
Game statistics accumulate when a simulator is reused, so success is
judged by the change within an episode.

## Considered Options

- **A from-scratch tech-tree ladder** (log → stone pickaxe). Dropped: it
  would be a new, untested protocol, and its long tasks would likely score
  zero for every model.
- **STEVE-1's early-game tasks.** Established, but success was judged by
  people watching videos, and the tasks are simpler than this project
  needs.
- **MCU with its GPT-4o judge.** Costly, noisy, and dependent on a model
  that may change.
- **Craftium.** Kept only as the simulator fallback; it has no published
  agent results to compare against.

## Reasoning

- This option meets the guiding constraint directly:
  - the tasks, initial conditions, step caps and success checks are all
    published and released;
  - five agents have per-task numbers on them;
  - the closest analogue to this project's baseline (a modern pretrained
    backbone trained on task data) reaches 0.4–0.9 on most tasks.
- Short episodes (300–500 steps) make each full evaluation pass cheap,
  which matters under the $50 cap (see
  [../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)).
- The categories differ in kind: navigation and combat versus inventory
  manipulation in menus. That gives the GNN-versus-non-GNN comparison
  several places to show a difference.

## Sources

- [JARVIS-VLA paper](https://arxiv.org/html/2503.16365) — Table 1
  per-task results, at least 30 trials per task, MCU step limits.
- JARVIS-VLA released configs:
  [craft base](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/craft/base.yaml),
  [crafting table](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/craft/craft_crafting_table.yaml),
  [kill zombie](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/kill/kill_zombie.yaml),
  [mine stone](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/mine/mine_stone.yaml),
  [iron ingot](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/smelt/iron_ingot.yaml),
  [rollout scripts](https://github.com/CraftJarvis/JarvisVLA/tree/main/scripts/evaluate) —
  initial inventories, reward events, and step caps (mine 500, GUI 400,
  kill 300).
- [MCU paper](https://arxiv.org/abs/2310.08367) — the task family and
  source of the step limits.
- [STEVE-1](https://arxiv.org/html/2306.00937) — the human-judged
  early-game protocol (considered, not adopted).
