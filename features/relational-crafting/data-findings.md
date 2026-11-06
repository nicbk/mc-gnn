# mc_scripted_gui and the simulator: what the free checks found

Parent: [index.md](./index.md).

## Findings (agent, 2026-11-06)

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

