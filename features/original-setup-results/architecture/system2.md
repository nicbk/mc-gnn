# System 2: Qwen's Graph, and How It Becomes System 1's Input

Parent: [index.md](./index.md). Code: `src/mcgnn/graphs/` (`schema.py`, `prompts.py`,
`commands.py`, `annotate.py`, `live.py`, `slots.py`, `assemble.py`, `views.py`,
`tensors.py`) and `src/mcgnn/text_embedding.py`.

## The model and its decoding

| Item | Value | Source |
|---|---|---|
| Model | Qwen3.5-9B, revision `c2022362…`, frozen | e5.md |
| Engine | vLLM 0.30.0, on its own H100 | e5.md |
| Decoding (`instruct`) | thinking off; temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5; one fixed seed per request | `graphs/vllm_engine.py` |
| Answer format | JSON, prefilled with `{"nodes": [` (belief call) and `{` (command call) | `graphs/prompts.py` |
| Period | one tick every 5 decision steps (1 s); the graph is held over the 5 steps | `modal_e5.py` (`period=5`), `graphs/tensors.step_ticks` |

## One tick: two calls

1. **Belief call** (causal), the same in training and at evaluation.
   - **Inputs:**
     - 3 frames from the last second, evenly sampled, never a later one (`WATCH_FRAMES`);
     - a lettered close-up of the hotbar, or of the open menu's slots;
     - the task sentence;
     - Qwen's own memory from the previous tick, at most 300 words. At the first tick, the
       memory is the task plus "I have just started" (`prompts.first_memory`).
   - **Output:** a belief graph and a new memory.
2. **Command call**: one template in two modes.

   | Mode | Used in | Frames | Extra input | Asked for |
   |---|---|---|---|---|
   | `footage` | training graphs | 6 frames: now and the next second (`FOOTAGE_FRAMES`) | the game's record of the keys and mouse over that second (from the labels) | what the player did |
   | `choose` | evaluation | the belief call's frames | the belief graph; a command history (set to **0 ticks** in E5's and the proposal's evaluations); reach guidance (`CHOOSE_REACH`, choose call only) | what to do over the next second |

   - **Output:** command subgraphs, each linked into the beliefs.
   - **The hindsight leak:** training commands describe the future, while evaluation
     commands are Qwen's guesses. See ../index.md, "Caveats".

- **Invalid answers:**
  - A tick whose belief answer is invalid has no graph. The previous valid graph is held
    instead, in training and at evaluation alike.
  - A clip with no valid answer yet has no graph.
- **At evaluation, time stops while Qwen answers:**
  - the simulators wait for their next action (agent's proposal, awaiting the user;
    e5-spec.md);
  - every simulator at a tick is answered in one batch.

## The graph's schema (`graphs/schema.py`, `graphs/commands.py`)

- **Nodes:**
  - each node is a short text, at most 4 words, with at most 40 nodes per graph;
  - object nodes may carry a box, or a slot letter.
- **Edges:**
  - typed and directed "along the flow toward the action" (user, 2026-10-13);
  - cycles are allowed, self-loops are not.
- **The schema is soft:**
  - Qwen may write its own node or edge type, in at most 3 words;
  - every word is embedded as text, so a custom type carries its meaning.
  - Commands are the exception, with a fixed vocabulary.

| Node type | Holds |
|---|---|
| `task` | a piece of the goal ("obtain", "wool") |
| `subgoal` | a step of the task |
| `object` | a thing in the world or a menu |
| `property` | a quality, or a subgoal's status |
| `location` | where something is |
| `event` | something that just happened |
| `command` | a control head (fixed vocabulary) |
| `direction`, `manner` | arguments of a head (fixed vocabulary) |

- **Belief edge types:** `has_part`, `then`, `needs`, `targets`, `property_of`, `location_of`,
  `event_of`, `shows` (the screen shows this), `informs` (this should shape the action).
- **Command edge types:** `direction_of`, `manner_of` (an argument to its head); `calls_for`
  (a goal to a command), `guides` (an object to a command).
- **Command vocabulary:**
  - **heads:**
    - `turn camera`, `move cursor`, `walk`, `jump`, `sneak`, `sprint`, `attack`, `use`;
    - `drop`, `click`, `right click`, `open inventory`, `close inventory`;
    - `select hotbar A` … `I`;
  - **directions:** `left right up down forward back`;
  - **manners:** `slow fast`.
- **The controller's two nodes:**
  - `vision` (the screen) and `action`. Qwen may link to them; System 1 supplies them.
  - An edge into `vision`, or out of `action`, is reversed.
- **Slots (Set-of-Mark):**
  - the hotbar is always lettered A–I, and an open menu's other slots J onwards;
  - the letters are shown on an enlarged close-up, never on the game frame.

## From Qwen's answer to System 1's graph (`graphs/assemble.py`)

System 1 adds the step's **576 DINOv3 patch nodes** and **one action node** to Qwen's nodes
(beliefs, then commands).

| Edge | From → to | Decided by |
|---|---|---|
| `reads` | every patch → action | always (the skip connection) |
| `shows` (or Qwen's word) | every patch → each node Qwen linked from `vision` | Qwen |
| `slot` | the patches under a lettered slot → its object | Qwen names the slot |
| Qwen's own edges | node → node, with Qwen's word | Qwen |
| `controls` | every command head → action | always |
| `informs` (or Qwen's word) | a node Qwen linked to `action` → action | Qwen |
| `readout` | any node with no path to the action → action | fallback |

- **A slot's patches:**
  - the 640×360 frame is resized to 512×288, so each patch covers 20×20 frame pixels;
  - a slot's patches are those that cover at least 20% of its area;
  - an 18-pixel slot falls on 1 to 4 patches.
- **Patch offset:** each patch's offset from the frame centre, `[dy, dx]` in [-1, 1]
  (`targets/geometry.offset_features`, shape `(576, 2)`).

## Graph views: which part of the graph an arm reads (`graphs/views.py`)

Each view is applied before assembly, in the shared `tensors.build`, so training and live
evaluation read the same view.

| View | Arms | What remains |
|---|---|---|
| `full` | A, B, 2, 5, 6 | the graph as Qwen wrote it |
| `phrases` | test 1, 3a | one node per command head, its text the head plus its arguments ("turn camera left fast"), no argument nodes, **no beliefs**; a screen edge and an action edge per phrase |
| `commands` | test 2, 2a, 5a | the command subgraph only: heads, argument nodes and argument edges, **no beliefs**; a screen edge to each head (Qwen's word if it drew one, else "shows") |
| `full_phrases` | 3 | beliefs kept; each head merged with its arguments as in `phrases`; edges that touched an argument move to its head |
| `full_json` / `commands_json` | 4 / 4a | the `full` / `commands` graph written as one JSON document of `[source, edge, target]` triples (system1/exp4-json.md) |
| `beliefs` | 7 | the belief graph without any command; Qwen still answers the command call at evaluation, and the view drops it |
| `none` | 1 | no Qwen node; evaluated without Qwen |

- **No task signal in the command-only views:** the beliefs carry the task node, so the
  `phrases` and `commands` views also drop the task node.
  - E5's policies have no task token and the proposal's have only the CLS, so in those arms the
    task reaches System 1 only through the commands Qwen chose.
- **Agent's choices in `views.py`, awaiting review:**
  - only heads get the screen edge;
  - the order of arguments in a phrase;
  - a head keeps its slot letter.

## Text features (`text_embedding.py`)

- **Encoder:** **Qwen3-Embedding-0.6B**, revision `97b0c614…`, frozen, dimension 1024.
- **Recipe:**
  - left padding, the last token's hidden state, L2 normalisation, no instruction prefix;
  - one recipe for node texts, node type words and edge words, so the same string always gets
    the same vector.
- **Experiment 4 (JSON):**
  - each token of the document is embedded as its final-layer hidden state, L2-normalised;
  - the embedder is a causal decoder, so a token's state depends only on the tokens before it
    and itself;
  - the appended `<|endoftext|>` token, last, has seen the whole document; its vector equals
    the recipe's vector of the document.

## Training data from this pipeline

- **Size:** stage 3 annotated **66,653 ticks** (2026-10-14, about $27.8), giving a belief graph
  plus footage commands per tick, for every clip, validation included.
- **Gate:** stage 3 ran only after stage 2's quality gate passed (the levels are the agent's;
  e5-spec.md).
- **Training rows:** zombie clips are excluded from training (`E5_HELD_OUT`).
