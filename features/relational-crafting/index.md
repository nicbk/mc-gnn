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

## Not decided

The exact split, the recipe families, the slot cropping, the action
representation (cursor target slot + click type, or raw cursor deltas as the
simulator takes them), model sizes, data size per recipe, evaluation trials,
and compute and cost.

## State when this was written (2026-11-06 ~06:20 UTC)

Nothing running on Modal. Spend this session: about $1.90 (earlier work) +
about $16-17 (graph-contrastive stage A) + about $12 (stage A', stopped)
≈ **$30-31**; the user raised the earlier $30 cap for stage A' to about $40.
