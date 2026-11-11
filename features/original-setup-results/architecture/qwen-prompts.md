# Qwen's Prompts and Workflow (E5 and the Proposal Experiments)

Parent: [index.md](./index.md). The prompts below were **rendered verbatim from the code**
(`src/mcgnn/graphs/prompts.py`, `belief_text` and `command_text`) on 2026-11-11, for a sheep
tick.

- **What varies between ticks:** the task, the memory, the belief graph, the record and the
  images.
- **Provenance:** `prompts.py` last changed on 2026-10-14 (`6c27dc6`, choose call only).
  - That is before E5's evaluations (2026-10-15 to 20) and the proposal's runs.
  - The belief and footage texts were checked to be byte-identical to those of the stage 3
    annotation (e5-spec.md).
  - So these are the texts the runs used.

- **Code:**
  - `graphs/annotate.py`: training annotation;
  - `graphs/live.py` and `evaluation/live_graphs.py`: evaluation;
  - `graphs/vllm_engine.py`: rendering and decoding;
  - `graphs/prompts.py` and `graphs/schema.py`: parsing.
- **Design and decisions:** [../../system2-graph/e5-spec.md](../../system2-graph/e5-spec.md).

## How every call is sent

| Item | Value |
|---|---|
| Model | Qwen3.5-9B, revision `c2022362…`, vLLM 0.30.0 |
| Message | one user turn: the images first (one image slot each), then the text below; rendered by Qwen's own chat template |
| Thinking | off (the template's empty `<think>` block) |
| Prefill | the answer starts with `{"nodes": [` (belief call) or `{` (command calls) |
| Decoding (`instruct`) | temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5; one fixed seed per request |
| Answer limit | 1,200 tokens (belief), 1,000 (command) |
| Images | the recorded / simulator frames (640×360), unmarked; the close-up is an enlarged crop of the hotbar's or open menu's slots with a letter in each slot's corner |

## The workflow

### One tick (every 5 decision steps, i.e. 1 s of game time)

1. **Belief call**, the same in training and at evaluation.
   - **Images (4):**
     - 3 frames evenly spaced over the steps since the last tick, oldest first, never a later
       one (at an episode's start the same frame repeats);
     - then the lettered close-up of the last frame (the hotbar A–I, or the open menu, whose
       bottom row is the hotbar).
   - **Text:** the task sentence ("Kill a sheep.", "Make a crafting table.", "Mine iron
     ore.") and the memory Qwen wrote at the previous tick.
   - **Parsed into** a belief graph and a new memory (up to 300 words).
   - **After parsing:** slot letters that were not on the close-up are removed from their nodes.
2. **Command call**, in one of two modes:
   - **training, `footage`:**
     - 6 frames: now, and every step of the next second;
     - no close-up;
     - the game's record of the keys and mouse over that second, derived from the action labels;
   - **evaluation, `choose`:** the belief call's same 4 images; the reach guidance; no record.
   - **In both modes:** the belief graph just written, as compact JSON (boxes left out).
   - **Parsed into** a command subgraph linked into the beliefs.
3. **Into System 1:**
   - the tick becomes one row (beliefs + commands + lettered slots);
   - the arm's view is applied;
   - it is assembled with the patch and action nodes;
   - it is held for the tick's 5 decision steps.
   - If the belief answer was invalid, the previous valid graph is held, and so is the previous
     memory.

### Training (annotation of recorded clips, run once: 2026-10-14, 66,653 ticks)

- **Order:** the clips run in lockstep. Tick k of every clip forms one batch per call kind, so
  each clip's memory chain stays in order.
- **Batching:** tick k's footage calls share a vLLM batch with tick k+1's belief calls. This
  affects scheduling only; the requests are the same.
- **No `choose` call is run on recorded footage.**
  - Replayed there, it would measure agreement with that player, not the quality of Qwen's
    commands (user, 2026-10-13).
  - So the training graphs' commands are always the footage call's: **hindsight**.
- **The game's record**, derived from the labels over the second (`commands.clip_commands`):
  - a camera or cursor axis moved ≥ 15° gives a direction;
  - the manner is "slow" under 30° and "fast" at ≥ 60°;
  - walk, sneak or attack held on ≥ 50% of ticks counts;
  - other keys count if pressed on any tick.

### Evaluation (live, in the simulator)

- **Where it runs:** Qwen runs in its own H100 container.
  - The coordinator sends each tick's frames as PNG and its memory, and gets the two answers
    back.
  - Every simulator at a tick is answered in one batch.
- **Time stops while Qwen answers:** the simulators wait for their next action.
- **Memory** is chained over the episode, starting from the first-memory sentence below.
- **Command history:** set to **0 ticks** in E5's and the proposal's evaluations
  (`history_ticks: 0`), so the history paragraph is absent from the prompt.
  - The code can show the last 3 ticks' choices (the format is at the end).
  - Training's footage call is never shown a history.
- **Experiment 1** runs with no Qwen.
- **Experiment 7:** Qwen still answers the choose call, but its `beliefs` view drops the
  commands.

### What the parser does to an answer (applies in training and evaluation alike)

- **Invalid answers:** an answer that is not one JSON object is invalid. The tick then has no
  graph, and the memory is kept.
- **Belief nodes:**
  - they must have belief types (or Qwen's own short type);
  - at most 40 nodes and 4 words per text.
- **Edge direction:**
  - a default-type edge that fits only reversed is reversed (`schema.EDGE_ENDS`), and one that
    fits neither way is kept;
  - an edge into `vision`, or out of `action`, is reversed.
- **Command nodes:**
  - they must use the exact vocabulary;
  - an argument must be one its head takes;
  - one manner per head;
  - loose arguments are dropped;
  - a link written from a command to a belief is reversed;
  - a bare "walk" becomes "walk forward" (user, 2026-10-14).

## Belief call (training and evaluation; first tick of an episode)

At later ticks, the memory line holds Qwen's own previous memory. The first-memory sentence is
`prompts.first_memory`.

```text
These are consecutive first-person screenshots from Minecraft (Java Edition), oldest first, spread over the last second (at the start, the same screenshot may repeat). The crosshair is at the centre of each. After the screenshots comes a close-up of the last one with every slot lettered in its top-left corner: of the hotbar (slots A to I), or, when a menu is open, of the menu (its bottom row is the hotbar, A to I). A number at a slot's bottom right is how many items it holds.

Your task: Kill a sheep.
Your memory from your previous look: "Task: Kill a sheep. I have just started, so there are no earlier screenshots yet: the images all show this first moment, and I know nothing of what happened before."
Your graph guides a controller that sees the same screen and acts on your commands, so keep to what matters for acting now.

Write what you believe now, as a graph of short nodes (a word or a phrase of at most 4 words each) joined by typed edges, so that the graph shows how the task breaks down and what matters for it right now. Name only what you can see in these images or know from your memory; if unsure, leave it out. The item you hold is the one in the highlighted slot of the hotbar; when it matters for the task, include it as an object with that slot's letter. Never guess what will happen next. Every edge, including any of your own type, points the way information flows toward what to do: from the more general to the more specific (task to subgoal to object to command), and from a node that describes or affects another into that node. A subgoal may have subgoals of its own; when one is achieved, mark it "done" (a property) or leave it out, and add the next.

Node types:
- "task": a piece of the overall goal (e.g. "obtain", "wool")
- "subgoal": what you are doing now (e.g. "kill", "find", "craft")
- "object": a thing in the world or in a menu that matters for the task (e.g. "sheep", "oak planks"). If it is on a lettered slot of the close-up, give "slot": its letters (e.g. "C"). Only an item in the hotbar or an open menu is on a slot, never a thing in the world. A slot is never a node of its own: it is the "slot" of the object on it.
- "property": a quality of an object or a subgoal (e.g. "close", "hurt", "done")
- "location": where an object is (e.g. "left", "behind", "out of view")
- "event": something that just happened (e.g. "left the view", "was hit")

Edge types ("from" → "to"):
- "has_part": task or subgoal → task or subgoal: a task piece or subgoal has this smaller piece or subgoal
- "then": task or subgoal → task or subgoal: this task piece or subgoal comes before that one
- "needs": task or subgoal → object: a task piece or subgoal needs this object
- "targets": task or subgoal → object: a subgoal acts on this object
- "property_of": property → object or subgoal or task: a property describes this object or subgoal (e.g. a subgoal is done)
- "location_of": location → object: a location says where this object is
- "event_of": event → object: an event happened to this object
- "shows": "vision" → any of your nodes: the screen shows this, so the controller should find or check it
- "informs": any of your nodes → "action": this should directly shape what the controller does

Use these types whenever one fits, so your graphs stay consistent. If none fits, write your own type: a word or two.

Two more nodes are always there for you to link: "vision", the controller's view of the screen, and "action", what the controller does. Draw an edge from "vision" to each of your nodes the controller should find or check on the screen, and an edge from a node to "action" when it should directly shape what the controller does. The commands you give later are always linked to "action". Do not list these two among your nodes: write "vision" and "action" directly as the ends of those edges.

Then rewrite your memory (at most 300 words) for your next look. Keep in it what you will need later and cannot see then: progress on the task (e.g. how many collected), your plan, where important things went when they left the view, and which directions you have already looked in. The memory is about the game only: never copy these instructions into it.

Reply with one JSON object and nothing else, for example:
{"nodes": [{"id": "n1", "type": "task", "text": "mine"}, {"id": "n2", "type": "subgoal", "text": "reach"}, {"id": "n3", "type": "object", "text": "iron ore"}, {"id": "n4", "type": "location", "text": "ahead"}], "edges": [{"from": "n1", "to": "n2", "type": "has_part"}, {"from": "n2", "to": "n3", "type": "targets"}, {"from": "n4", "to": "n3", "type": "location_of"}, {"from": "vision", "to": "n3", "type": "shows"}, {"from": "n4", "to": "action", "type": "informs"}], "memory": "Task: mine iron ore. Iron ore ahead in the cave wall. Already looked left and right."}
```

## Command call, `footage` mode (training graphs only)

The example belief graph and record are illustrative. The record line lists what the labels say
the player did; it reads "nothing" when the player did nothing.

```text
These are first-person screenshots from Minecraft (Java Edition), oldest first, spread over about a second. The first is now; the others show what you did over the next second. The game's record of the keys and mouse you used over this second: turn camera left fast; walk forward.

Your task: Kill a sheep.
Your graph guides a controller that sees the same screen and acts on your commands, so keep to what matters for acting now.

What you believe now, as a graph (node ids, types and texts; edges):
{"nodes": [{"id": "n1", "type": "task", "text": "kill"}, {"id": "n2", "type": "subgoal", "text": "find sheep"}, {"id": "n3", "type": "object", "text": "sheep"}, {"id": "n4", "type": "location", "text": "left"}], "edges": [{"from": "n1", "to": "n2", "type": "has_part"}, {"from": "n2", "to": "n3", "type": "targets"}, {"from": "n4", "to": "n3", "type": "location_of"}, {"from": "vision", "to": "n3", "type": "shows"}]}

Write the commands that describe what you did over this second, from the screenshots and the game's record. Keep every action in the record, with all of its directions (a turn "right down" is one "turn camera" with both "right" and "down"). Commands (texts must be exactly these):
- "turn camera": direction "left", "right", "up", "down"; manner "slow", "fast"
- "move cursor" (in a menu): direction "left", "right", "up", "down"; manner "slow", "fast"
- "walk": direction "forward", "back", "left", "right"
  A turn may take two directions, one of "left"/"right" and one of "up"/"down" (e.g. "turn camera" with "right" and "down").
- no arguments, in the world: "jump", "sneak", "sprint", "attack" (hit or mine: the left mouse button), "use" (use or place the held item: the right mouse button), "drop", "open inventory", "select hotbar A", "select hotbar B", "select hotbar C", "select hotbar D", "select hotbar E", "select hotbar F", "select hotbar G", "select hotbar H", "select hotbar I"
  "select hotbar A" to "select hotbar I" hold the item in that lettered slot of the hotbar.
- no arguments, in a menu: "click" (left click a slot), "right click" (right click a slot), "close inventory"
Use as many commands as needed (e.g. turning and walking together), or none.

Each command is a "command" node with its "direction" and "manner" nodes, joined by "direction_of" and "manner_of" edges (from the argument to the command). List every direction and manner node in "nodes" before an edge uses it, and use only the directions and manners listed above (a manner is "slow" or "fast"; leave it out otherwise). Only the commands listed with directions or manners take them. Link your beliefs into each command node with edges from a belief node to the command:
- "calls_for": task or subgoal → command: a subgoal or task piece calls for this command
- "guides": object → command: this object is what the command acts on
If neither fits, write your own edge type: a word or two.

Reply with one JSON object and nothing else, for example:
{"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}, {"id": "c2", "type": "direction", "text": "right"}], "edges": [{"from": "c2", "to": "c1", "type": "direction_of"}, {"from": "n2", "to": "c1", "type": "guides"}]}
```

## Command call, `choose` mode (evaluation only, as run: no history)

The reach sentences ("Before you attack or use something…") were added after the evaluation
smoke runs (user, 2026-10-14); the wording is the agent's, awaiting review. They are in this
call only, so the training calls stayed unchanged.

```text
These are first-person screenshots from Minecraft (Java Edition), oldest first, spread over about a second. The last screenshot is now; a lettered close-up of its hotbar, or of the open menu, follows.

Your task: Kill a sheep.
Your graph guides a controller that sees the same screen and acts on your commands, so keep to what matters for acting now.

What you believe now, as a graph (node ids, types and texts; edges):
{"nodes": [{"id": "n1", "type": "task", "text": "kill"}, {"id": "n2", "type": "subgoal", "text": "find sheep"}, {"id": "n3", "type": "object", "text": "sheep"}, {"id": "n4", "type": "location", "text": "left"}], "edges": [{"from": "n1", "to": "n2", "type": "has_part"}, {"from": "n2", "to": "n3", "type": "targets"}, {"from": "n4", "to": "n3", "type": "location_of"}, {"from": "vision", "to": "n3", "type": "shows"}]}

Choose what to do over the next second: give every action you will take, as the game would record it (turning, walking, jumping, sprinting, attacking, clicking and so on). Before you attack or use something in the world, get even closer to it than seems close enough: being only just within reach is often not enough, so move closer first. If you attacked or used something over the last seconds and it did not work, you were too far away: move closer before trying again. Mining a block is different: it takes several seconds of attacking, so keep attacking a block that is cracking. Commands (texts must be exactly these):
- "turn camera": direction "left", "right", "up", "down"; manner "slow", "fast"
- "move cursor" (in a menu): direction "left", "right", "up", "down"; manner "slow", "fast"
- "walk": direction "forward", "back", "left", "right"
  A turn may take two directions, one of "left"/"right" and one of "up"/"down" (e.g. "turn camera" with "right" and "down").
- no arguments, in the world: "jump", "sneak", "sprint", "attack" (hit or mine: the left mouse button), "use" (use or place the held item: the right mouse button), "drop", "open inventory", "select hotbar A", "select hotbar B", "select hotbar C", "select hotbar D", "select hotbar E", "select hotbar F", "select hotbar G", "select hotbar H", "select hotbar I"
  "select hotbar A" to "select hotbar I" hold the item in that lettered slot of the hotbar.
- no arguments, in a menu: "click" (left click a slot), "right click" (right click a slot), "close inventory"
Use as many commands as needed (e.g. turning and walking together), or none.

Each command is a "command" node with its "direction" and "manner" nodes, joined by "direction_of" and "manner_of" edges (from the argument to the command). List every direction and manner node in "nodes" before an edge uses it, and use only the directions and manners listed above (a manner is "slow" or "fast"; leave it out otherwise). Only the commands listed with directions or manners take them. Link your beliefs into each command node with edges from a belief node to the command:
- "calls_for": task or subgoal → command: a subgoal or task piece calls for this command
- "guides": object → command: this object is what the command acts on
If neither fits, write your own edge type: a word or two.

Reply with one JSON object and nothing else, for example:
{"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}, {"id": "c2", "type": "direction", "text": "right"}], "edges": [{"from": "c2", "to": "c1", "type": "direction_of"}, {"from": "n2", "to": "c1", "type": "guides"}]}
```

### The history paragraph (code exists; not used in E5's or the proposal's runs)

When `history_ticks > 0`, this paragraph goes just before "Choose what to do…":

```text
What you chose over the last 3 seconds, oldest first: 3 s ago: nothing. 2 s ago: turn camera left fast; walk forward. 1 s ago: turn camera left fast. Use these only to carry a longer action through to its end when it still fits what you see now (such as turning until something comes into view, or mining a block until it breaks). Otherwise, change course as needed.
```

## Prompt differences between training and evaluation

| | `footage` (training) | `choose` (evaluation) |
|---|---|---|
| Frames | now + the next second (6), no close-up | the last second (3) + close-up |
| What the frames are said to show | "the others show what you did over the next second" | "The last screenshot is now" |
| Game record of keys and mouse | given | not available |
| Ask | describe what you did, keeping every action in the record | choose what to do over the next second |
| Reach guidance | no | yes |
| History | never | possible; 0 in these runs |

Everything else is identical, by design, so the commands and their links are written the same
way:

- the belief call;
- the vocabulary text;
- the argument and link instructions;
- the reply format;
- decoding.
