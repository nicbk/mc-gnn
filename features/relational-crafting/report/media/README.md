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
