# Training-data GIFs (crafting, v6 table)

Parent: [../index.md](../index.md). **Kind:** figures for the final report, with how they were
made. Produced 2026-12-11 from the stored v6 decision table and the dataset's own files; no
paid compute.

| File | Episode | Recipe | Decisions | Length |
|---|---|---|---|---|
| `training-iron-pickaxe-ep418.gif` | 418 | iron pickaxe | 8 | 20.9 s, 1.7 MB |
| `training-diamond-axe-ep259.gif` | 259 | diamond axe | 7 | 19.4 s, 2.5 MB |
| `training-golden-leggings-ep360.gif` | 360 | golden leggings | 10 | 25.1 s, 2.5 MB |
| `training-wooden-shovel-ep7044.gif` | 7044 | wooden shovel | 5 | 15.4 s, 2.1 MB |

Each GIF is 1112×676 px and loops. Every GIF has a still PNG of its second decision
(`*-decision2.png`), for print.

**Also here:** `training-time-cost.png` shows training time and estimated cost per arm (93 v6
runs). Bars give the mean minutes per run, with lines from the fastest to the slowest run, and
the estimated dollars per run. It is written by `scripts/crafting_training_cost.py`, which also
prints the table. The estimate is wall seconds × the per-second rates in `mcgnn.costs` (GPU,
4 CPU cores, 24 GiB). Summed, it gives $5.23, against $5.34 billed.

**Which episodes.** All four are training episodes: none is a validation episode, and their
recipes are never held out in any fold.
- **418** is the episode replayed open-loop in MineStudio in the simulator check
  ([../../data-findings.md](../../data-findings.md)).
- **7044** starts with an apple in the inventory, coded OTHER.

## What the panels show

- **Header:**
  - the episode and its recipe;
  - the episode's own task text (training uses it or the template "Craft a …", each with
    probability ½).
- **Left, the footage:** the episode's MP4 (640×360, 20 fps), cropped to the crafting-table GUI
  (x 228–412, y 92–268) and upscaled ×3 by nearest neighbour.
  - **Playback:** every 2nd tick at 100 ms per frame, which is real time.
  - **Decision frames** (`parse.Decision.tick`, the first tick of the cursor's move toward the
    decision's first click): playback pauses for 1.6 s, the frame gets a yellow border, and
    "DECISION FRAME" is shown.
  - **Arrow:** the current move edge, from its source slot to its target slot. A held-stack
    source starts at the cursor.
- **Right, the policy's input for the current decision:** its 47 nodes laid out as the GUI
  (grid, output, held stack, inventory, hotbar).
  - **Tile image:** the slot's clean 16×16 crop (`frames.clean_crops`, the call the table was
    built with), upscaled ×3.
  - **Border colour and label:** the item code training gives that node.
  - **Rings:** the labelled move, with the source in green and the target in red. Stop has no
    rings.

## How they were made

```
uv run --extra train --with pillow python scripts/crafting_training_gifs.py
```

Pillow is added for this run only; it is not a project dependency.

**Inputs:**
- `outputs/crafting/table/{decisions.npz, codes.npy, items.json, tasks.json}`: the v6 table,
  fetched from the Modal Volume on 2026-12-10;
- each episode's parquet and MP4 from Hugging Face `Yunncheng/gamewam-minecraft`
  (`mc_scripted_gui`, Apache-2.0), cached in `outputs/crafting/gamewam`.

**What is checked, and what each panel is built from:**
- **Decisions:** re-parsed from each episode's actions with `parse.decisions`. The script stops
  if any decision's source, target or decision tick differs from the stored table. All four
  episodes matched.
- **Codes:** the table's codes, built exactly as `train.batch` builds them:
  - the output slot's code passes through `Items.output_rule`;
  - the 9 grid cells take the replay's codes (`train._replayed_grid`);
  - the placement augmentation is not applied: the GIFs show the canonical placement.
- **Crops:** recomputed from the video for display only. They are shown as cut, **with** the
  stack-count digits. The DINO input masks the digit corner (`features.mask_count`).

## What the footage shows (facts visible in these GIFs; all are in the training data too)

- **The held node.** Its crop is the pick-up slot's crop at the pick-up decision
  (`features.build`). If that slot was never clean in the decision's window, the crop keeps the
  mouse pointer; episode 418's held iron shows this. Its code is still iron.
- **Grid crops can show the carried stack or the pointer.** The grid's codes come from the
  replay, so the labels are right even when the crop is not (`train._replayed_grid`).
- **Distractors do not always read as OTHER:**
  - **episode 259:** string or feather stacks are coded iron, a wooden pickaxe is coded stick,
    and a sand-coloured item is coded planks. A brown item is coded OTHER.
  - **episode 7044:** logs are coded planks. (Logs read as planks is known, which is why
    evaluation leaves them out of its distractors, `recipes.DISTRACTORS`.) A diamond stack in the
    hotbar, not an ingredient of the wooden shovel, is coded diamond.

  The 97.1% code accuracy was measured on the labelled classes only, not on distractor items.
- **The tooltip.** The left panel shows the game's tooltip (e.g. "Oak Planks", episode 7044);
  the right panel's crops avoid it (`frames.has_tooltip`).

## Check behind episode 7044: how many training episodes start with a real non-ingredient item (2026-12-11)

**Method:**
1. Take every kept episode whose first decision has a player slot (inventory or hotbar) coded
   OTHER. That is **294 of 3,066**, the figure in [../index.md](../index.md).
2. Recompute those slots' clean crops from the dataset videos.
3. Look at every crop with at least 15 foreground pixels that are not tooltip-coloured (190
   crops, in two montages), and label each as an item or not. The montages are in the agent's
   scratchpad, not the repo; the method is reproducible from the table and the videos.

**Result:**

| Kind | Episodes | Share of 3,066 |
|---|---|---|
| A real non-ingredient item coded OTHER | **118** | 3.8% |
| Ambiguous (a grey stone-like texture; could be a misread cobblestone) | 2 (17464, 23358) | — |
| Only blank slots, or tooltip/pointer fragments, coded OTHER | **174** | — |

Of the 118, 107 are training episodes and 11 validation. The items seen include:
- torches, bowls, coal, flint, apples, books;
- oak, spruce and dark-oak logs;
- wooden, stone and iron pickaxes, shovels and axes;
- raw meat.

## Rollout GIFs (crafting, v6 evaluation)

Produced 2026-12-11 by `scripts/crafting_rollout_gifs.py` from the captioned MP4s that the v6
evaluation stored (`mcgnn.crafting.run_eval`, `evaluate._Writer`). Nothing was re-simulated, and
no paid compute was used: the videos were read from the Modal Volume.

| File | Arm | Condition | Run | Recipe, trial | Outcome | Size |
|---|---|---|---|---|---|---|
| `rollout-arm1-diamond-pickaxe-held.gif` | 1 plain GPS (no position) | held-out, empty grid | `gps_plain_f0_s0` | diamond pickaxe, k = 0 | STUCK after 7 decisions | 13.9 s, 1.7 MB |
| `rollout-arm2-golden-helmet-held-shift.gif` | 2 GPS + slot IDs | held-out, shifted start | `gps_slot_ids_f1_s0` | golden helmet, k = 0 | STUCK after 9 decisions | 20.3 s, 2.2 MB |
| `rollout-arm3-golden-helmet-held-shift.gif` | 3 GPS + GINE | held-out, shifted start | `gps_gine_f1_s0` | golden helmet, k = 0 | CRAFTED in 6 decisions | 16.0 s, 2.3 MB |
| `rollout-arm3-diamond-pickaxe-held.gif` | 3 GPS + GINE | held-out, empty grid | `gps_gine_f0_s0` | diamond pickaxe, k = 0 | CRAFTED in 8 decisions | 17.1 s, 2.2 MB |

Each GIF is 896×752 px and loops. Each has a still of its last frame, which shows the outcome
(`*-end.png`).

**Two matched pairs.** Trial k of a recipe uses the same layout seed in every run (500000 + k on
the empty grid; 501000 + k from the shifted start). So:
- the **arm 2 and arm 3 golden-helmet GIFs are the same trial**: fold 1, seed 0, k = 0, with the
  same layout, placement (moved down one row) and pre-placed ingot;
- the **arm 1 and arm 3 diamond-pickaxe GIFs are the same trial**: fold 0, seed 0, k = 0.

The script checks that both pairs match.

**How typical each trial is.** Counts are pooled over each arm's runs. The fold-averaged rates
are in `report.json`.

| GIF | The arm on this recipe and condition | The arm on the whole condition | Why this trial |
|---|---|---|---|
| Arm 1, diamond pickaxe | 0/15 | 0/95 held (0/222 overall) | It ends STUCK, arm 1's most common ending here (61 of 95). |
| Arm 2, golden helmet | 8/20 | 101/200 held_shift | STUCK is arm 2's most common failure here (61 of 99). It took 9 decisions; arm 2's failures take a median of 7. |
| Arm 3, golden helmet | 13/20 | 142/200 held_shift | The same trial as arm 2's. |
| Arm 3, diamond pickaxe | 72/75 | 371/475 held | It took 8 decisions, the most common count among arm 3's diamond-pickaxe successes (58 of 72). |

**Why the golden helmet.** Videos exist only for trial k = 0 from the shifted start. Of those, 17
trials have arm 2 failing and arm 3 succeeding at the same fold and seed. The golden helmet's gap
between the two arms (+0.25) is the closest to their gap over all held-out shifted trials (+0.22
in `report.json`).

One golden-helmet trial was rejected: fold 1, seed 4. In it, arm 2 fails in a rare way. Its first
move takes the 9 gold nuggets that the lone pre-placed ingot makes, which uses up the ingot. Only 4
of arm 2's 99 shifted failures start that way, and no arm 3 failure does.

**What the GIFs show:**
- **Arm 1:** places the three diamonds on the top row correctly. It then puts the sticks at r1c0
  and r1c1, instead of the centre column (r1c1 and r2c1), and gets stuck.
- **Arm 2:** places the helmet's other ingots at r1c2, r2c0 and r2c2 but never at r1c1. With the
  pre-placed ingot at r1c0, that is the golden-boots pattern, and it takes the boots out
  (decision 5). It then puts ingots back along the middle row, and ends STUCK repeating a
  placement into r2c0 that changes nothing.
- **Arm 3, golden helmet:** fills r1c1, r1c2, r2c0 and r2c2 and takes the helmet.
  - Its decision 5 clicks the output while still holding a spare ingot, which drops the ingot in
    the inventory.
  - Decision 6 takes the helmet.
- **Arm 3, diamond pickaxe:** three diamonds on the top row, sticks at r1c1 and r2c1, then the
  pickaxe out. Again, one take (decision 7) only puts down a leftover stick.

**Things visible in the footage that are not the policy:**
- **The set-up moves** (captioned "set-up"): in the shifted start, the executor places the first
  ingot and returns the rest of the stack before the policy's first decision.
- **The nugget output:** for a golden or iron recipe, the output then shows 9 nuggets, which is the
  game's recipe for one ingot.
- **The chat log** at the lower left: the harness's set-up commands, which fade after a few
  seconds.
- **The advancement toast** ("Diamonds!") in the source videos: it falls outside the crop.

**How they were made:**

```
uv run --extra train --with pillow python scripts/crafting_rollout_gifs.py
```

- **Source:** the MP4s (640×360, 20 fps) are downloaded once to `outputs/crafting/rollout_videos`.
  `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` must be set while a video is missing.
- **Frames:** every 2nd frame is kept, at 100 ms each (real time). Each is cropped to x 0–448,
  y 0–348, which keeps the caption, the GUI and the outcome banner.
- **Scaling and header:** frames are upscaled ×2 by nearest neighbour, under a header naming the
  arm and the condition.
- **Ending:** the last frame is held for 2.5 s.
- **Colour:** one palette per frame, without dithering.
- **Checks:** the script reads each trial's outcome from the stored `trials.jsonl` and stops if it
  differs from the one stated in `TRIALS`.
