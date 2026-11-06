# Relational Crafting Policy (Design, 2026-11-06)

**Kind:** experiment design. **Status:** direction chosen by the user;
nothing built, nothing run. **Deadline:** the milestone report is due
2026-11-10 (user, 2026-11-06: "the midpoint report is due in less than five
days"); the user needs "an experimental plan and some results for this up and
running so that we can know if this direction finally has promise, otherwise
we are pouring money into endless things that don't work". Work fast, check
before paying, quote every paid step.

Context: the graph-contrastive experiment (stage A: no difference between
arms; stage A' stopped) is in
[../graph-contrastive-training/results-stage-a.md](../graph-contrastive-training/results-stage-a.md);
the object-graph controller idea ([../object-graph-controller/](../object-graph-controller/index.md))
was set aside because a star graph adds nothing a transformer over the same
tokens lacks. The user then dropped mining and mob chasing: "forget the
mining and mob chasing experiments".

## The user's decisions (2026-11-06)

| # | Decision (user) |
|---|---|
| C1 | **Crafting is where graph structure can legitimately help**: "both the layout of items in the inventory and in the crafting grid and then also the movement of items there inherently form graphs of arbitrary structure. Given limited training data, could learning graph structure of some sort assist in learning how to craft?" Goal: "competently [craft] different recipes (assuming items available in inventory)". |
| C2 | **A visuomotor policy, behaviour learned**: "Given pixel inputs and action outputs, then craft. We are permitted to use e.g. DINO frozen vision backbone and other intermediary architectures, but this means that the behavior must be learned." (Agent's reading, to confirm: cropping the screen into slots by the menu's fixed layout is an allowed intermediary; which slot to click is learned.) |
| C3 | **The structure is relational and permutation-equivariant**, not just per-slot features: "There's real permutation equivariant structure in modeling that e.g. any item of one type goes into a particular crafting grid slot and so forth for other slots that need to be filled, and then certain items follow certain structures in the crafting grid as well." |
| C4 | **The test is compositional generalisation of a task-text-conditioned crafting policy**: "if ... the policy has seen diamonds for one recipe and pickaxes for another recipe but not how to craft diamond pickaxes, then a significant result would be if the policy can generalize to knowing how to carry out the crafting actions for e.g. 'diamond pickaxe'". |
| C5 | **Action: choose a slot and a click type** (the agent's proposal; user, 2026-11-06: "we can try it for now"). The policy picks one of 47 slots (9 grid cells, the output, 36 inventory) and left/right/done; a fixed executor moves the cursor in a straight line to the slot centre and clicks, as the script does. The user flagged that recipe-book episodes remain in the data and might help or hurt (see the agent's proposal below). Not built. |
| C6 | **Graph** (user, 2026-11-06): "the crafting grid is a 2D grid that always has a value: empty node has a value and then each item type has a separate node feature value. We could also model the main inventory and the hotbar as being disconnected 2D grid as well. Then across any slot we can have a separate link type for 'equality edge'." The user asked why the goal should link to every slot (agent's answer: it doesn't need dedicated edges, see below). Not built. |

## The agent's proposals (not decided)

- **Relational model** (from C3): nodes are crafting-grid cells, inventory
  slots, the output slot, the held item; edges join slots holding the same item
  (equality), carry relative grid positions, and link items to the goal by how
  well they match the goal's material word, so item identity enters only
  through relations. A recipe shape (e.g. pickaxe: one material across the top
  row, sticks down the middle) is then item-independent, and the material is a
  separate binding: equivariant to relabelling item types. Implemented as a GNN
  with these edges (or a graph transformer with them as attention biases).
- **Baseline**: the same DINO slot features as flat tokens [role, position,
  item embedding, count] into a transformer, no relational edges; plus a pixel
  policy as a reference. The comparison is relational vs flat on identical
  inputs.
- **Split**: train on most of a material × tool grid (e.g. wood/stone/iron
  pickaxes, diamond swords/axes/shovels), test on held-out combinations
  (diamond pickaxe, and several others so one recipe is not the whole result).
  Metric: recipes crafted in the simulator with the ingredients in the
  inventory. Caution: the goal-text embedding may let the flat baseline partly
  generalise ("diamond pickaxe" near "iron pickaxe" and "diamond sword"); the
  relational model must beat that, not a weak baseline.
- **Expectation** (agent): slot-based models far above pixels; relational vs
  flat close on seen recipes; the relational model's chance is held-out
  combinations.

## Facts to check first (free, a few hours)

1. GameWAM `mc_scripted_gui` (58,100 scripted crafting episodes over 3,864
   recipes, 8.8 GB, Apache-2.0; [../vpt-graph-finetune/data-sources.md](../vpt-graph-finetune/data-sources.md)):
   does it have frames, actions (cursor moves, clicks) and task text, and does
   it cover a material × tool grid well enough for held-out splits?
2. Can MineStudio evaluate crafting arbitrary recipes with the ingredients
   placed in the inventory (as the crafting-table task does,
   `evaluation/tasks.py`)? Is the crafting table needed (3×3 grid) and how is it
   provided?
3. How well do frozen DINOv3 features of a slot crop identify the item (a few
   hundred crops)?

## Findings of the free checks (agent, 2026-11-06)

Checked on the dataset's own files (`meta/episodes.jsonl`, all 3,900
material × tool/armour parquets, 3 videos) and by replaying its actions in
MineStudio 1.1.6 locally (Java 8 + Xvfb, no Modal).

- **Contents.** 58,100 episodes over **581 recipes, exactly 100 each**
  (3,864 is the count of task-text paraphrases, about 10 per recipe). Each
  episode starts with a crafting table's 3×3 GUI already open. 640×360 at
  20 fps; per tick a 22-d action and the state `(pitch, yaw, cursor_x,
  cursor_y, hotbar, is_gui_open)`. Episodes are 77–315 ticks (5th–95th
  percentile).
- **Material × tool coverage.** Tools: wooden/stone/iron/golden/diamond
  × pickaxe/axe/shovel/hoe/sword, all present **except wooden_pickaxe and
  diamond_pickaxe** (absent from the whole dataset). Armour:
  leather/iron/golden/diamond × 4 pieces, all present. That's 39 recipes
  and 3,900 episodes.
- **Two kinds of episode.** 21% (per recipe 12–32%) click the recipe-book
  button at (246, 139), after which the book fills the grid. The other 79%,
  **3,066 episodes, about 78 per recipe**, craft by hand. In those:
  - only the mouse is used: cursor moves, left and right clicks, no
    keyboard, no shift-click;
  - the pattern is: left-click a stack, right-click one item into each grid
    cell, left-click to put the rest back, take the output, and place it in
    the inventory;
  - 7–15 clicks per episode;
  - **every click (30,033 of 30,033) lands exactly on a slot centre**, with
    residual 0 px. Grid cells are at x ∈ {270, 288, 306}, y ∈ {122, 140, 158};
    the output at (364, 140); inventory rows at y = 189, 207, 225 and the
    hotbar at 247, with x = 248 + 18·col. The slot pitch is 18 px.
  - The cursor moves in a straight line at constant speed, rests for 2
    ticks, then holds the button for 4 ticks.
- **Randomisation.** The items' starting inventory slots vary: about 30
  distinct first pick-up slots in about 78 episodes per recipe. The order
  the grid is filled in is the script's own and almost fixed: one order in
  73 of 84 iron-pickaxe episodes. Swords sit in the left column.
- **The simulator matches.** Replaying episode 418's recorded actions
  (iron pickaxe) open-loop in MineStudio, with the ingredients placed at the
  same slots and a crafting table opened by command, **crafts the pickaxe**
  (reward at step 127 of 152). In GUI mode the cursor moves `camera / 0.144`
  px per tick, as in the data; the GUI and slot positions are identical.
  Probe script: the agent's scratchpad (`probe/replay.py`), not in the repo.

## The agent's proposals after C5-C6 (not decided)

- **Drop the recipe-book episodes (21%)**: a slot-choice action cannot express
  a click on the book or its panel, and an open book shifts the GUI so the
  fixed slot crops are wrong. The kept episodes were checked: all 30,033 clicks
  land on slot centres, none on the book.
- **Per-slot DINO crops at decision steps only**, re-embedding only crops that
  changed (hash cache); DINO size chosen by the slot-identification check.
- **Inventory and hotbar adjacency edges**: the agent suggests leaving them
  out, since starting slots are random and carry no crafting meaning;
  adjacency then only lets the model memorise positions and breaks
  equivariance to permuting the inventory. Grid edges carry their direction
  (one relation type per offset).
- **Goal**: broadcast to every node (a goal virtual node or FiLM), identically
  in the flat baseline; no per-slot goal edges.
- **Extra nodes**: the output slot and the item held on the cursor.

## Not decided

The exact split, the recipe families, the slot cropping, the action
representation (cursor target slot + click type, or raw cursor deltas as the
simulator takes them), model sizes, data size per recipe, evaluation trials,
and compute and cost.

## State when this was written (2026-11-06 ~06:20 UTC)

Nothing running on Modal. Spend this session: about $1.90 (earlier work) +
about $16-17 (graph-contrastive stage A) + about $12 (stage A', stopped)
≈ **$30-31**; the user raised the earlier $30 cap for stage A' to about $40.
