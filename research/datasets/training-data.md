# Training Data

Researched: 2026-10-09; revised 2026-10-11 with measured event counts.
Decided: 2026-10-11.

Which public gameplay data, with aligned keyboard/mouse actions, the
policies are trained on. The proposal must name a public dataset with a
citation (see
[course-requirements.md](../../high-level-research/course-requirements.md)).
The data must cover the nine benchmark tasks in
[../benchmarks/task-suite.md](../benchmarks/task-suite.md) and match the
simulator's game version (Minecraft 1.16.5).

## Decision

- **Source: the OpenAI VPT contractor data.** It is human gameplay at
  640×360 and 20 Hz, with the player's actual keyboard/mouse action
  recorded for every frame. It lacks *task* labels, which come from game
  events (next point).
- **Task labels from events, trained by event family.** Each frame
  records inventory and statistics, so events such as
  `craft_item:crafting_table` can be located. The window leading up to an
  event becomes a training example conditioned on that event's name, the
  hindsight recipe STEVE-1 used.
  - Training uses whole families (`craft_item:*`, `mine_block:*`,
    `kill_entity:*`), not only the nine target events. Menu and crafting
    skills transfer across recipes, and the families give tens of
    thousands of windows where the targets alone give a few thousand.
- **Feasibility gate: GameWAM's `vpt_event` clips.**
  - Filter the dataset's episode index by event, then download only the
    matching per-episode files: about 3.5 GB for the 2,683 target-event
    clips, plus a similar amount of family clips.
  - The clips are 96 frames (4.8 s) ending near the event, with no-op
    actions already skipped (verified from the dataset's metadata).
- **Scale-up beyond the gate: windows cut from the raw OpenAI segments.**
  - Every GameWAM clip records its source segment and event frame, which
    allows longer windows (e.g. 30 s) to be cut from the original files.
  - OpenAI's storage serves byte ranges, so only the needed parts are
    read.
  - MineStudio's LMDB releases are not used. Most target events are in
    the 7.x split, which is 641 GB there.
- **Split by source segment**, never by clip or frame, so no gameplay
  leaks from training into validation. Evaluation seeds are separate from
  anything used in training.
- **Data counts are reported next to every result**, so a weak task can
  be read against how little data it had.
- **Cite** VPT (Baker et al. 2022) as the data origin, and GameWAM (2026)
  for the event-indexed release.

## Measured Event Counts

Counted from GameWAM's metadata on 2026-10-11. "Candidates" are all
occurrences in the full VPT corpus; GameWAM caps clips at about 325 per
event.

| Benchmark event | Candidates in all VPT data | GameWAM clips | Clips by split (6/7/8/9/10.x) |
|---|---|---|---|
| mine iron_ore | 5,327 | 324 | 54/197/5/0/68 |
| mine obsidian | **451** | 326 | 192/133/0/0/1 |
| kill sheep | 3,636 | 325 | 46/263/8/4/4 |
| kill spider | 792 | 325 | 45/245/21/1/13 |
| craft crafting_table | 4,324 | 325 | 25/124/86/2/88 |
| craft diamond_sword | **87** | 87 | 14/61/0/0/12 |
| craft ladder | 582 | 323 | 17/65/140/89/12 |
| craft cooked_beef | 1,154 | 323 | 40/216/25/7/35 |
| craft iron_ingot | 5,244 | 325 | 33/165/2/0/125 |

**Consequences:**
- **The 10.x split alone is unusable for some tasks:** it has 1 obsidian
  clip and 4 sheep clips. The original plan to use 10.x is withdrawn.
- **Diamond sword has only 87 examples in the entire corpus**, below the
  100 or more per task JARVIS-VLA used (see the benchmark draft's
  coverage note).
- **The 96-frame windows cannot hold a whole obsidian mine.** It takes
  about 9.4 s even with a diamond pickaxe (Minecraft Wiki; the edition
  was ambiguous). This is why longer windows are cut from raw segments
  after the gate.
- **Training and evaluation start in different states.** In evaluation,
  crafting and smelting start with the menu open and ingredients
  supplied. Contractors had to gather materials and open menus
  themselves. The gate checks how much this matters.
- **This is about 200× less data than STEVE-1 used:** 2,683 clips × 96
  frames is about 3.6 h, against STEVE-1's 54M frames. Family-level
  training and the VPT-2x reference in the gate
  ([../training/behavioural-cloning-recipe.md](../training/behavioural-cloning-recipe.md))
  measure whether that is enough.

## Considered Options

- **MineStudio LMDB releases.** These are the same data with documented
  tooling. But they cannot be partly downloaded in practice (10.x alone is
  168 GB, and the 7.x split that holds most target events is 641 GB).
- **Raw VPT files in full.** About 40% of 6.x files were missing in a
  sample, and the full set is several terabytes. Windowed reads keep only
  what is needed.
- **MineRL v0.4, BASALT, JARVIS-VLA/OpenHA instruction data, MineDojo
  corpora.** Rejected for the reasons recorded earlier: dead hosting or an
  incompatible version, no success signal, single frames rather than
  trajectories, and no actions, respectively.

## Reasoning

- Every policy with published results on these tasks learned from this
  data, or from data relabelled from it. It is the most proven source.
- The measured counts turn a vague data-volume risk into numbers.
  - The response is cheap: family-level training and selective
    downloads.
  - The rest is made visible rather than hidden: per-task counts are
    reported, and the gate compares against VPT-2x.

## Sources

- [Video-Pre-Training repository](https://github.com/openai/Video-Pre-Training),
  [VPT paper](https://arxiv.org/abs/2206.11795),
  [VPT 7.x index](https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_7xx_Apr_6.json) —
  contractor data, per-frame actions and statistics, segment files.
- [GameWAM dataset](https://huggingface.co/datasets/Yunncheng/gamewam-minecraft),
  [GameWAM `vpt_event` metadata](https://huggingface.co/datasets/Yunncheng/gamewam-minecraft/tree/main/vpt_event),
  [GameWAM paper](https://arxiv.org/abs/2608.26200) — 96-frame windows,
  no-ops skipped, per-episode files, event counts.
- [STEVE-1](https://ar5iv.labs.arxiv.org/html/2306.00937) — hindsight
  event relabelling; 54M training frames.
- [JARVIS-VLA](https://arxiv.org/html/2503.16365),
  [JARVIS-VLA configs](https://github.com/CraftJarvis/JarvisVLA) — more
  than 100 trajectories per task; evaluation start states.
- [minestudio-data-10xx-v110](https://huggingface.co/datasets/CraftJarvis/minestudio-data-10xx-v110) —
  LMDB shard sizes.
- [Minecraft Wiki — Obsidian](https://minecraft.wiki/w/Obsidian) — mining
  time.
