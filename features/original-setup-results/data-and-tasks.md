# Dataset, Training-Data Composition and Evaluation Tasks (E5 and the Proposal Experiments)

Parent: [index.md](./index.md). **Kind:** data record for the report; no prose.
**Compiled:** 2026-11-12.

- **Sources, read for this record:**
  - the training records of E5's B (`1f9e2401…`) and of proposal experiment 2 (`b14bd792…`),
    fetched from the Modal Volume (`summary.data`, the run's own data card);
  - the window stage's record (`ec34a92d…`);
  - the evaluation records' configs (run inventory);
  - `src/mcgnn/data/gamewam.py`, `src/mcgnn/configs/prepare.py`, `configs/supplement.py`,
    `configs/windows.py`, `src/mcgnn/stages/train.py`, `src/mcgnn/evaluation/tasks.py`,
    `src/mcgnn/stages/evaluate.py`;
  - decision records: [research/datasets/training-data.md](../../research/datasets/training-data.md)
    and [research/benchmarks/task-suite.md](../../research/benchmarks/task-suite.md).
- **Same data and protocol in every arm:** every E5 arm and every proposal experiment has the
  same data card. The four evaluation configs are identical too, apart from E5 A and B also
  playing the crafting table.

## 1. Dataset

| Item | Value |
|---|---|
| Origin | **OpenAI VPT contractor data** (Baker et al., 2022): human Minecraft gameplay, 640×360, 20 Hz, with the player's keyboard and mouse action recorded on every frame |
| Release used | **GameWAM `vpt_event`** (Hugging Face `Yunncheng/gamewam-minecraft`, revision `80c60ccbc8761131f5b89fb0c1a4dda9614d690f`): clips of the VPT data cut around game events, indexed by event |
| Clip | 96 frames (4.8 s) ending at the event (the event at frame 87); no-op frames already removed by GameWAM |
| Event label | the game event that ends the clip, e.g. `kill_entity:sheep`, `craft_item:crafting_table`, `mine_block:iron_ore` (three families) |
| VPT splits read | 6.x, 7.x, 8.x, 9.x, 10.x |
| Game version | Minecraft 1.16.5 (the VPT data and the simulator) |
| Longer windows | 300 windows of 30 s (600 frames), cut by this project from the raw VPT segments, each ending where its GameWAM source clip ends, and written in GameWAM's format |

## 2. How the training set was assembled

| Part | Selection rule | Clips |
|---|---|---|
| Target events | **every** GameWAM clip of the 9 events of JARVIS-VLA's benchmark (iron ore, obsidian, sheep, spider, crafting table, diamond sword, ladder, cooked beef, iron ingot) | 2,683 |
| Family extras | a random sample (seed 0) of other clips from the same three families | 3,000 |
| Kill supplement | every other `kill_entity` clip not already selected (57 kill events in all) | 5,851 |
| 30 s windows | 300 windows in 5 groups (table below) | 300 |
| **All** | | **11,834** |

- **Split:**
  - by **player**: a hash of the player alias from the VPT file name, 10% of players to
    validation;
  - no player is on both sides;
  - a window keeps its source clip's player;
  - a first split by file leaked neighbouring minutes of the same session (68% of validation
    clips), so it was replaced by the split by player.
- **Held out:** **all 325 `kill_entity:zombie` clips** are excluded from training and from
  validation (`exclude_events`; user, 2026-10-14). The zombie is the held-out evaluation mob.
- **The three sides:** 10,119 training + 1,390 validation + 325 held out = 11,834.

## 3. Composition of what was trained on (data card of every E5 and proposal run)

| | Clips | Decision steps (5 Hz) | Hours of footage |
|---|---|---|---|
| **Training** | **10,119** | 275,574 | **15.31** |
| Validation (held-out players) | 1,390 | 38,252 | 2.13 |
| Held out (zombie) | 325 | — | — |

**By event family (training):**

| Family | Events | Clips | Share of clips | Hours |
|---|---|---|---|---|
| `kill_entity` | 57 | 5,687 | 56.2% | 7.83 |
| `craft_item` (GameWAM counts smelting output here too) | 221 | 2,491 | 24.6% | 4.53 |
| `mine_block` | 264 | 1,941 | 19.2% | 2.96 |
| **Total** | **542** | 10,119 | | 15.31 |

- **Many rare events:** 490 of the 542 events have fewer than 20 training clips.

**The evaluated tasks and their nearest relatives (training clips; validation in brackets):**

| Event | Training clips | Steps | Note |
|---|---|---|---|
| `kill_entity:sheep` | 323 (42) | 12,160 | includes 35 of the 30 s windows |
| `craft_item:crafting_table` | 323 (42) | 12,160 | includes 35 windows |
| `kill_entity:zombie` | **0 (0)** | — | held out |
| `kill_entity:drowned` | 209 (20) | 5,014 | a zombie variant, in training |
| `kill_entity:zombie_villager` | 99 (4) | 2,376 | a zombie variant, in training |
| `kill_entity:husk` | 29 (2) | — | a zombie variant, in training |
| `kill_entity:zombified_piglin` | 210 (115) | 5,038 | a different mob with "zombie" in its name |

**The other target events** (training clips):

| Event | Clips |
|---|---|
| obsidian | 321 |
| ladder | 306 |
| spider | 305 |
| iron ingot | 296 |
| iron ore | 294 |
| cooked beef | 285 |
| diamond sword | 79 (87 exist in the whole VPT corpus) |

## 4. The 30 s windows (window stage `ec34a92d…`)

| Group | Events drawn from | Training | Validation |
|---|---|---|---|
| kill a sheep | `kill_entity:sheep` | 35 | 5 |
| craft a crafting table | `craft_item:crafting_table` | 35 | 5 |
| tool chain | wooden / stone / iron / diamond pickaxe, furnace | 85 | 15 |
| smelting | iron and gold ingot, cooked meats, charcoal, glass, stone | 53 | 7 |
| long mining | iron, gold and diamond ore, obsidian | 53 | 7 |
| **Total** | 20 events, 46 players | **261** | **39** |

- **Size:** 179,620 frames, 44,905 decision steps (about 2.5 h).
- **Cut statistics:** median length 600 frames; 5 windows shorter (segment ended); 0 missing
  segments, 0 mismatches against GameWAM's clip.
- **Who chose what:** the groups, counts and seed are the agent's choice, awaiting review. The
  decision to add a few hundred 30 s windows is the user's (2026-10-13).
- **Overlap:** a window's last 4.8 s is its source GameWAM clip. No code removes the source
  clip when its window is present, and for sheep and crafting table every source clip is in the
  selection, since all target clips are. So those 4.8 s appear twice.

## 5. How the data is used in training (`stages/train.py`)

- **Sampling:**
  - each epoch visits every training clip once in a random order, taking **one random 16-step
    (3.2 s) crop** per clip;
  - a 30 s window therefore contributes one crop per epoch, like a 4.8 s clip;
  - **the data card's hours overstate the windows' weight:** they are 261 of 10,119 samples per
    epoch (2.6%).
- **Validation:** fixed windows of the 1,390 validation clips.
- **The task label is not given to the policy in E5 or the proposal:**
  - E5 has one constant token;
  - the proposal reads the CLS token;
  - the task reaches the policy only through Qwen's graph.
- **Inputs per decision step** (every 4 frames, 5 Hz):
  - the frame's frozen DINOv3 ViT-L/16 features (576 patches at 512×288; the proposal adds the
    CLS);
  - Qwen's graph held for that step.
- **Targets:** the player's recorded actions for the step's 4 ticks, as VPT classes (8,641
  button and 121 camera).
- **Qwen's training graphs:** one per second for every clip and window, validation included
  (66,653 ticks, annotated once on 2026-10-14). The commands are written from the next second's
  footage and the game's record of the keys and mouse.

## 6. Evaluation tasks (`evaluation/tasks.py`; JARVIS-VLA's MCU tasks)

| | Kill sheep | Kill zombie (held out) | Craft crafting table |
|---|---|---|---|
| Played by | every arm | every arm | E5 A and B only |
| Source config | not released by JARVIS-VLA; written in the pattern of their `kill_zombie.yaml` over `kill/base.yaml`, without the night command and the zombie's own world seed | JARVIS-VLA `kill/kill_zombie.yaml` over `kill/base.yaml` (repository commit `0aafd2ed…`) | JARVIS-VLA `craft/craft_crafting_table.yaml` over `craft/base.yaml` |
| Start | a diamond sword in the first hotbar slot; plains biome | the same; `/time set night` (zombies burn in daylight) | oak planks (more than 3) in the inventory; the inventory opened before the budget starts |
| Mob | 1 sheep spawned at a random offset of x ∈ [−2, 2], z ∈ [3, 10] blocks from the player | 1 zombie, the same offsets | — |
| Success | the first `kill_entity` reward for a sheep | the first `kill_entity` reward for a zombie | the first `craft_item` reward for a crafting table |
| Published step cap | 300 ticks (15 s) | 300 ticks | 400 ticks (20 s) |

## 7. Evaluation protocol (identical config in every E5 and proposal evaluation)

| Setting | Value |
|---|---|
| Trials | 30 per task |
| Worlds | **a different Minecraft world per trial**, the seed hashed from (evaluation seed 0, task, trial index); the same 30 worlds for every arm (`vary_worlds`; JARVIS-VLA's own evaluator uses one fixed world per task) |
| Episode budget | **600 ticks (30 s)**; success within the published 300-tick cap reported from the same trials |
| Sampling | buttons and camera sampled at temperature 1.0, per trial seed |
| Qwen | live, every 5 decision steps (1 s); command history 0 ticks; simulators wait while Qwen answers |
| Simulator | MineStudio 1.1.6, 8 simulators at once |
| Metric | success rate with a 95% Wilson interval; paired exact McNemar tests between arms on the same worlds |

## 8. Published references for the same tasks (JARVIS-VLA Table 1)

**The protocol differs:** one fixed world per task and the 300-tick cap.

| Agent | Kill sheep | Craft crafting table |
|---|---|---|
| VPT-BC | 0.55 | 0.30 |
| STEVE-1 | 0.30 | 0.45 |
| GROOT | 0.50 | 0.45 |
| JARVIS-VLA | 0.97 | 0.87 |

- **No published number for kill zombie** in that table; it isn't one of its nine tasks.

## 9. Caveats for the write-up

- **Training and evaluation start differently:**
  - the contractors had to find mobs, gather materials and open menus themselves;
  - evaluation spawns the mob at a small offset (section 6) with a sword in hand, and opens the inventory
    with the planks for crafting.
- **"Held out" is a held-out event, not a held-out kind of mob:** three zombie variants
  (drowned, zombie villager, husk; 337 training clips) remain in training.
- **The 30 s windows overlap their source clips** (section 4).
- **Different worlds per trial and a 600-tick budget:** both differ from JARVIS-VLA's protocol,
  so only the 300-tick numbers are comparable with Table 1, and then only loosely (fixed world
  against varied).
- **About 50× less data than STEVE-1:** 15.3 h of training footage, against STEVE-1's
  54M frames (54M ÷ 20 Hz, about 750 h). The 200× figure in research/datasets/training-data.md
  compares the gate's 3.6 h of target clips.
