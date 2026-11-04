# Data Sources for Longer, More Diverse Windows (Researched 2026-11-04)

Where small but diverse fine-tuning data for chasing, mining and crafting can
come from, now that the 4.8 s GameWAM clips are judged too short (they end at
the event and show only its last seconds; user, 2026-11-04). The agent's
research of primary sources, 2026-11-04 (read-only: HEAD requests, index
files, sampled jsonl tails, ffprobe). Parent: [index.md](./index.md).

## The raw VPT contractor data is still served, mostly

- All five index files answer (`openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_{6xx_Jun_29,7xx_Apr_6,8xx_Jun_29,9xx_Jun_29,10xx_Jun_29}.json`).
- Files that answered HEAD with 200, of a random sample: 6.x 15/52, 7.x 36/42,
  8.x 27/32, 9.x 12/12, 10.x 12/12.
- Segments: 6.x 71,868; 7.x 17,886; 8.x 5,096; 9.x 8,698; 10.x 5,661; each at
  most 5 min (6,001 frames), 640×360 H.264 at 20 fps. 7.x is early-game free
  play, 8.x house building (10-min timer), 9.x house from scratch, 10.x obtain
  a diamond pickaxe (20-min timer).
- **Each tick's jsonl** (4–11 MB per segment): mouse, keys, `isGuiOpen`,
  `isGuiInventory`, hotbar, yaw, pitch, x/y/z, inventory, and cumulative
  `stats`: `mine_block:*`, `craft_item:*`, `kill_entity:*`, `pickup:*`,
  `use_item:*`, `custom:damage_dealt`, `custom:mob_kills`, among others.
  An event is the tick its counter rises (old worlds carry counts over).
- **Not recorded:** entity positions or ids, or which mobs are on screen.
- The project already cuts windows from these files by byte range
  (`stages/windows.py`, `data/vpt_windows.cut_window`).

## Other sources

| Source | Contents | Size | Labels | Available | Licence |
|---|---|---|---|---|---|
| MineStudio v110 (HF `CraftJarvis/minestudio-data-{6..10}xx-v110`) | the VPT data as LMDB | 248 / 641 / 181 / 316 / 168 GB | events (episode, frame); SAM-2 masks of the interacted object (ROCKET-1's relabelling); GUI and cursor | yes, per shard (the event LMDB is one 11–42 GB file) | not tagged (v106: MIT) |
| GameWAM `vpt_contractor` | 4,900 whole 5-min segments, 16.9M frames | 228 GB | none, but `raw_file_name` joins to the VPT jsonl | yes | Apache-2.0 |
| GameWAM `mc_scripted_gui` | 58,100 crafting episodes over 3,864 recipes, **scripted, not human** | 8.8 GB | task | yes | Apache-2.0 |
| CraftJarvis/minecraft-contractor-crafting | contractor videos and jsonl | about 47.5 GB | unknown | gated (manual approval) | unknown |
| MineRL v0, Optimus-2 MGOA, MineDojo YouTube | old action format; agent-made; no actions | — | — | — | — |

## For chasing a specific mob

- No source labels the other mobs on screen; "mobs it does not attack" needs
  this project's own annotation (Qwen's graphs list what is in view).
- The cheapest route found: scan the jsonl files (a few MB each) for
  `kill_entity:<mob>` rises, use earlier `damage_dealt` rises, attack presses,
  yaw and position to find pursuits longer than about 10 s, then fetch only the
  matching video by byte range. Kills are common in 7.x (12–35 per sampled
  segment).

## Not verified

- Hours per VPT version; the true share of missing 6.x files (sample of 52).
- Whether segments chain into continuous episodes; whether stats reset at a
  segment start.
- The licences of the VPT data, MineStudio v110 and contractor-crafting; what
  contractor-crafting contains.
- SAM-2's relabelling window and the meaning of `obj_id`.
