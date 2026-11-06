# Relational Crafting Policy (Design, 2026-11-06)

**Kind:** experiment. **Status:** plan decided by the user (2026-11-06);
being built by the agent, autonomously, within a **$10 cap** (user's answer,
2026-11-06). **Deadline:** the milestone report is due 2026-11-10 (user:
"we need to get an experimental plan and some results for this up and
running so that we can know if this direction finally has promise").

Context: the graph-contrastive experiment (stage A: no difference between
arms; stage A' stopped) is in
[../graph-contrastive-training/results-stage-a.md](../graph-contrastive-training/results-stage-a.md);
the object-graph controller ([../object-graph-controller/](../object-graph-controller/index.md))
was set aside. What the dataset and the simulator turned out to contain:
[data-findings.md](./data-findings.md).

## Decisions

| # | Decision | Who, when | Built |
|---|---|---|---|
| C1 | **Crafting is where graph structure can help**: "both the layout of items in the inventory and in the crafting grid and then also the movement of items there inherently form graphs of arbitrary structure." Goal: "competently [craft] different recipes (assuming items available in inventory)". | user, 2026-11-06 | — |
| C2 | **A visuomotor policy, behaviour learned**: "Given pixel inputs and action outputs, then craft. We are permitted to use e.g. DINO frozen vision backbone and other intermediary architectures, but this means that the behavior must be learned." | user | — |
| C3 | **Relational, permutation-equivariant structure**: "any item of one type goes into a particular crafting grid slot ... certain items follow certain structures in the crafting grid". | user | — |
| C4 | **Compositional generalisation of a text-conditioned policy** is the result: having seen diamonds in other recipes and pickaxes in other materials, craft "diamond pickaxe". | user | — |
| C5 | **The action is a predicted move edge** (source slot → target slot, or stop), carried out by a fixed executor that clicks slot centres as the dataset's script does. Proposed by the agent; user: "we can try it for now" (for slot choice), then the move-edge framing ("would this mean that the model is essentially doing link prediction?"). Click precision is then exact by construction (every one of the data's 30,033 clicks is at a slot centre). | user, 2026-11-06 | no |
| C6 | **The graph**: "the crafting grid is a 2D grid that always has a value: empty node has a value and then each item type has a separate node feature value", inventory and hotbar nodes **without adjacency edges** ("we can leave out edges for inventory and hotbar"), and **equality edges** ("across any slot we can have a separate link type"). | user, 2026-11-06 | no |
| C7 | **The goal reaches every node one way** (goal → node, nothing back), so no hub route bypasses the graph: agent's answer to the user's question; the user moved on to the plan without objecting. *Recorded as the agent's interpretation.* | agent, 2026-11-06 | no |
| C8 | **Arms** (user, 2026-11-06, two messages): **1** plain GraphGPS over the slot nodes and edge tokens, no conv, no positional encodings ("the no-position baseline"); **2** arm 1 "but we concatenate a separate slot identifier to each input feature so that every slot is differentiated"; **3** GraphGPS over the same graph with GINEConv; **4** TransformerConv, "where instead of edge nodes the edges are indeed just biasing attention given the edge type"; **5** the graph as a JSON document "(similar to what we had for the previous fourth experiment)", read by a sequence transformer that outputs "the next edge (ordered pair of nodes)". 3 seeds each (agent's plan, not objected to). | user | no |
| C9 | **Held-out recipes**: diamond_pickaxe and wooden_pickaxe (absent from the dataset) plus golden_shovel, iron_helmet, stone_hoe — "as long as this does not take much instances out of the training data, and there is a significant amount of training examples involving similar structure and items". Checked: it removes about 230 of 3,066 episodes (7.5%); each held-out recipe's material keeps ≥ 4 training recipes and its shape ≥ 3 materials. | user, 2026-11-06 | no |
| C10 | **Training data**: the 39 material × tool/armour recipes only, hand-crafted episodes; "if we see lackluster performance then we can try adding in the other 542". | user, 2026-11-06 | no |
| C11 | **Budget**: $10 without asking again; every paid launch still has a hard stop and a recorded cost. | user, 2026-11-06 | — |

## The plan (agent's, from the discussion; the parts not listed in the decisions await review)

**Data.** Hand-crafted episodes only: recipe-book episodes (21%) are
dropped, since the action cannot express a book click and an open book shifts
the GUI. A deterministic parser turns each episode's clicks into move edges:

| Decision | Executor clicks | Effect |
|---|---|---|
| slot → empty grid cell | left-click slot, right-click cell | picks the stack up, places one |
| held → empty grid cell | right-click cell | places one more of the held stack |
| held → inventory slot | left-click slot | puts the rest of the stack down |
| output → inventory slot | left-click output, left-click slot | takes the crafted item |
| stop | — | ends the trial |

"Held" is a node for the stack on the cursor: the script picks a stack up once
and places several items from it, so a decision state can have a stack on the
cursor; the executor reproduces the script's clicks, so training and
evaluation states match. Decision frames are the frames just before the
cursor starts moving to the next click.

**Nodes** (C6): 9 grid cells, the output, 27 inventory and 9 hotbar slots,
and the held stack. A node's input is the frozen DINO embedding of its slot's
crop (an 18 px crop, upscaled), plus a role embedding (grid, output,
inventory, hotbar, held) — the role is shared within a role, not a position.
Arm 2 adds a learned identifier per slot.

**Edges** (C6): one directed edge per pair of 8-neighbouring grid cells, typed
by its offset (8 types); grid → output edges (one type; agent's choice);
equality edges, both ways, between slots whose crops show the same item
(type 10; threshold from the DINO check).

**Goal** (C7): the task text embedded by the project's text encoder
(`mcgnn.text_embedding`), projected and added to every token's input in
every arm (one way). Training uses the dataset's paraphrases plus
"Craft a {item}."; evaluation uses the template.

**Output** (C5, all arms the same head): a score per source node, then per
target node given the source, from the two nodes' final states and the goal
(about 46 × 46 pairs), plus a stop score. Arm 5 scores the tokens that name
nodes in its document.

**Sizes** (agent's choice): width 128, 4 rounds, 4 heads; the arms' MLP
widths matched to one parameter count, as in the earlier experiments
(`mcgnn.fabrics.matched_width`).

**Training**: behaviour cloning, cross-entropy on the source, target and stop;
10% of each training recipe's episodes held out for validation; 3 seeds per
arm; local CPU (free).

**Evaluation**: a crafting-GUI task in the project's harness
(`mcgnn.evaluation`): crafting table opened by command (as in the replay),
the recipe's ingredients at random inventory slots, random counts at least
what the recipe needs, the same trial seeds for every arm, at most 20
decisions, success = the game's `craft_item` reward. 30 trials per held-out
recipe, 5 per seen recipe; videos of a few trials per recipe. On Modal CPU
(about $0.001 per trial, $3–5 in all) or locally.

## Gates, fixed before running (a failure stops the next stage)

1. **Parser**: 100% of kept episodes become move edges, with no click left
   unexplained.
2. **Oracle**: a scripted policy that knows the recipe, through the
   executor and the evaluation task, crafts ≥ 95% on every evaluated recipe.
   This is the harness's known-answer check and the ceiling.
3. **DINO**: nearest-neighbour item identification of slot crops ≥ 98%;
   the equality edges ≥ 99% precision and recall.
4. **Training**: each arm overfits a batch; validation move accuracy on seen
   recipes ≥ 90% before any simulator evaluation (arm 1, the no-position
   floor, is exempt: it is expected to fail).

## What the result means (fixed before running)

- **Promising**: the graph arms (3, 4) craft ≥ 80% of seen recipes and
  clearly more held-out recipes than arms 2 and 5 (matched trials, McNemar,
  pooled over seeds; Wilson intervals per arm).
- **No graph advantage**: arms 2 or 5 generalise as well, a real negative
  result.
- **Too hard**: every arm fails the held-out recipes; then C10's fallback
  (add the other 542 recipes) is the next step.

## State

2026-11-06 ~09:30 UTC: plan decided; nothing built; nothing running on
Modal. Spend this session ≈ $30–31 before this experiment.
