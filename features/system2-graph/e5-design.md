# E5 Design: Qwen-Written Task Graphs for System 1

**The decided design is in [e5-spec.md](./e5-spec.md).** This file is the
discussion behind it: options, reasoning and history.

Design record, started 2026-10-13. Stages 0 and 1 are built; stage 1 has run
once (status.md). The user's decisions are marked as such; everything else
is a proposal awaiting review.

**Correction (2026-10-13, after stage 1):** this record had turned the
user's "command nodes are made from the future" into commands computed from
the action labels, with Qwen only linking them. The user's design is that
**Qwen writes the training commands by watching the next second of
footage**. The record below is corrected where it said otherwise, and an
audit of the rest against the user's decisions is in "Audit" at the end.

## The idea (user, 2026-10-13)

- **System 2's interface is a graph, not a tracker.** Qwen writes, every
  System 2 tick, a graph of what matters for the task, with nodes at several
  levels of granularity. For example, a "kill an entity" node, a "sheep"
  node pointing to it, and motion nodes.
- **No task token in System 1.** The task reaches System 1 only through
  Qwen's task nodes.
- **Qwen keeps longer-horizon state in its own memory buffer** (e.g. "wool
  collected: 1 of 3"). System 1 sees only the current, short-term part.
- **The graph experiment:** over the same nodes,
  - (A) a fully connected transformer;
  - (B) a graph transformer along Qwen's edges;
  - (C) a GCN along the same edges, in case its inductive bias suits the
    limited data.
- **The question:** can this stay as good as E4-min on sheep while being
  general?

## Decisions (user, 2026-10-13)

1. **Training graphs are written by Qwen, not built by code.** Code-built
   graphs would have too little variety to match what Qwen writes at
   evaluation.
2. **The budget may rise,** but generation is staged, with manual
   verification and sanity tests before anything is generated at scale.
3. **Two kinds of node, by where their information may come from:**
   - **Belief nodes** hold what can be inferred causally: the task's
     levels, objects and where they are, what just happened. Qwen writes
     them from the frames up to the current step and its own earlier notes,
     and nothing later.
   - **Command nodes** hold every reflexive action, above all where the
     camera moves. In training they are made from the future: what the
     player actually did over the next second. A command that does not match
     what follows makes the training data garbage.
     - **How (user, corrected 2026-10-13):** Qwen writes them from the
       next second's footage, not code from the labels. See "Commands".
4. **Long-horizon memory stays in Qwen's buffer** and is not a node System 1
   sees. The training clips are 4.8 s windows ending at their event, about 5
   System 2 calls each, so such a node would never appear in training.

## Further decisions (user, 2026-10-13, answering the assumptions check)

- **Arms:**
  - (A) a fully connected transformer over every node of the graph;
  - (B) a graph transformer over Qwen's graph as written;
  - (C) a GCN over the same graph.
  - The rest of the policy (temporal stack, heads) is fixed across arms.
- **Timing:** DINOv3 patch nodes update every System 1 step, while the
  System 2 graph is held between Qwen's calls (1 s).
- **Memory buffer:** up to 512 tokens, rewritten by Qwen each call.
- **Fine-grained nodes:** nodes are words or very short phrases, not
  sentences, connected so that the structure carries how information flows
  between levels of the task (task → subgoal → object → command). The aim is
  composable, transferable knowledge in System 1. Each node is still
  embedded by the frozen text embedder.
- **Modifiers:** e.g. a "fast" or "slow" node pointing to a camera command.
  Note: in T1 (2026-10-12) "turn ... a lot" was not learned (7.8 against 6.7
  deg/step), with the weaker conditioning of the time (no skip path).
- **Intricate graph:** commands are linked into the belief graph, not only to
  the action node.
- **No hand-coded heuristics.** The goal is to find the advantage of graphs
  and graph-based models over baselines, not to raise task performance with
  manual rules. E4.1's search sweep and box-size rule do not belong in E5.
- **Crafting is in scope from the start.** It is a different and important
  kind of task.

## Decisions after the assumptions check (user, 2026-10-13)

1. **Two calls per System 2 tick:**
   - (a) beliefs, from the frames and memory (causal);
   - (b) commands and their links, from the belief graph and frames. At
     evaluation Qwen chooses the commands from the frames up to now; in
     training it writes them from the next second's footage (user,
     corrected 2026-10-13; this line first said "text only … given the
     hindsight commands and only links them").
2. **No hand-coded heuristics:**
   - no tracker, no search sweep, no box-size rule, no geometry facts fed to
     Qwen;
   - object nodes link to the patches under Qwen's box, refreshed each call;
   - **Qwen is prompted to keep where it has looked, and where things went,
     in its own memory.**
3. **E4.1 is not run** (its improvements are heuristics). E5's non-GNN
   baseline is arm A.
4. **Menus: slots are numbered on the image Qwen sees** (Set-of-Mark),
   allowed for initial performance.
5. **Stage 0 is approved** (free).

## Proposed schema (for review)

Every node is a type plus a short text, embedded by the frozen
Qwen3-Embedding-0.6B already used for instructions.

| Type | Written by | Example | Extra |
|---|---|---|---|
| `task` | Qwen, from the given task and its memory | "Obtain wool." | — |
| `subgoal` | Qwen | "Kill a sheep." | — |
| `object` | Qwen | "sheep" | Optional box (on the last frame), refreshed each call; it gets edges to the patches it covers. No tracker (user: "no tracker", decisions after the assumptions check) |
| `state` | Qwen | "The sheep went out of view on the left." | — |
| `command` | Qwen. Training: from the next second's footage. Evaluation: chosen from the frames up to now (see "Commands") | "turn camera" ← "left" | Fixed vocabulary; only some heads take arguments |

**Edges among belief nodes are Qwen's,** from a fixed set of edge types.
*(Superseded: this first proposal had `part_of`, `target_of` and
`describes`. The built set, oriented along the flow by the user's decision,
is in `mcgnn/graphs/schema.py` and "Decisions on the audit" below.)*

*(Superseded: "command nodes connect by fixed edges (command → action
node)". The user's "intricate graph" decision links commands into the belief
graph, and Qwen writes those links in both training and evaluation.)*

**The command vocabulary covers everything the action labels record**, so
the labels can measure whether Qwen's commands track the player (they are
never training inputs):
- camera: the 5 current bins;
- movement: forward, back, strafe, jump, sneak, sprint;
- attack and use;
- inventory open/close and hotbar selection;
- in menus, cursor direction and click.

**Object grounding moves from hindsight to belief.** E1–E4 seeded the
object's mask from the hit position, which is the future. Under decision 3,
where an object is now is a belief: it comes from Qwen's causal box,
refreshed each call, exactly as at evaluation. *(This said "then from the
gated tracker"; the user excluded the tracker.)*

## How each concern is resolved

| Concern | Resolution | How it is checked |
|---|---|---|
| Commands must match what the player did | Qwen writes them from the next second's footage (user, corrected 2026-10-13) | Per-action tracking against the labels (`mcgnn.graphs.tracking`): balanced accuracy per channel, above chance; and the review sheets show the footage beside the commands |
| Belief nodes must not use the future | The annotator receives only frames ≤ t and its own earlier notes from the same clip, in order; calls within a clip run sequentially | A test asserts the inputs. No judge is needed: causality is a property of the inputs |
| Training graphs must match evaluation graphs | **One System 2 service** (same model revision, engine, prompt, image preprocessing, frame sampling, period, decoding) is used by both the annotation and the evaluation. The decoding is being chosen (greedy looped in stage 1; instruct and thinking under test) | Stage 2: the same annotator on recorded clips and on simulator frames (our existing rollout videos), with node-type counts, text-embedding distributions and object correctness compared |
| Nothing generated at scale without review | Stages 1–3 below, each gated in code on a record of the previous stage | Contact sheets reviewed by the user and the agent against a checklist written first |
| Cost | Measured before quoting (see "Speed") | Throughput probe |

## Commands: who writes them, where (user, 2026-10-13; corrected the same day)

- **The design (user):** System 2 writes the command nodes into the graph,
  and System 1 produces actions from the graph, commands included. Commands
  therefore cross from System 2 to System 1, in training and at evaluation.
  - **Training:** belief nodes are Qwen's causal answer. **Command nodes are
    written by Qwen from the next second of footage** (what the player did
    over it), with their links into the beliefs. System 1 learns by
    behavioural cloning to act on commands in the context of beliefs and
    frames.
  - **Evaluation:** Qwen writes both. Nobody has the future, so its commands
    are its own choice from the frames up to now.
  - **Why Qwen in both:** the commands System 1 trains on and the ones it
    gets at evaluation then come from the same writer, in the same style.
    Commands computed from the labels (as first built) differed from what
    Qwen writes, so System 1 would have met a different kind of command at
    evaluation. *(First recorded wrongly as "command nodes are the player's
    actual next second (hindsight)" from the labels; corrected by the user.)*
- **Qwen is frozen (user, 2026-10-13).** It is taken to be a capable general
  reasoner that, given its memory and the last period's frames, writes
  reasonable belief and command nodes zero-shot. Training is for System 1
  only: it learns to turn whatever graph Qwen writes into useful actions.
- **The measure (user, 2026-10-13):** Qwen is not expected to reproduce the
  labels' exact combination of actions from video; what matters is that its
  commands generally track what the player did. Built as per-action channels
  (camera left/right, camera up/down, moving forward, attack, use, jump,
  inventory), each scored by balanced accuracy against the labels, with
  chance at 1/k. Both the footage commands (training) and the causal choice
  (evaluation) are scored. *(The first stage-1 run used exact equality of
  the phrase sets, which the user rejected.)*
- **As built (agent proposals, for review):**
  - Three calls per tick: belief (causal frames), commands from footage
    (frames now, +0.4 s, +1 s), and the causal choice (the belief call's
    frames; measuring only). One command template; the two modes differ
    only in what the frames are said to show and the sentence that asks.
  - A fixed vocabulary, with only some heads taking arguments: "turn camera"
    and "move cursor" take a direction and a manner, "walk" a direction, the
    rest none. A head given an argument it does not take keeps the head and
    drops the argument.

## Speed: research so far (2026-10-13)

- **Current path:** Hugging Face `generate`, torch reference path for the
  Gated DeltaNet layers. `fla` fails to import on Python 3.10 (`collections.
  Mapping`); the failing module has not been traced.
  - Measured (G1, 2026-10-12): about 1.5 s per 3-frame call on an L4 at
    batch 3.
  - A graph answer is perhaps 3× longer. At about 57,000 calls
    (11,500 clips × 5) that is roughly 50 L4-hours, about $50. **The user
    rejected this (2026-10-13):** the annotation must cost a small fraction.
- **vLLM:**
  - **Supports Qwen3.5 from 0.17.0.** The release notes cite "full support
    for the Qwen3.5 model family (#34110)", with Gated DeltaNet and MTP
    speculative decoding.
  - **The vLLM recipe** for Qwen3.5-9B names a single 24 GB GPU (L4 listed).
    It has no throughput figures.
  - **vLLM 0.17.0 moves to PyTorch 2.10.0.** Our simulator image is pinned to
    torch 2.8 by MineStudio. So System 2 would run as its own Modal function
    with its own image, called by both the annotation stage and the
    evaluation coordinator. That separation is also what makes "one System 2
    service" possible.
  - Image input for Qwen3.5 in vLLM is not documented in the recipe. Qwen's
    model card serves images through an OpenAI-compatible endpoint (its
    example uses SGLang).
- **Proposed probe** (L4; before any quote for stage 3):
  1. load Qwen3.5-9B at the pinned revision in vLLM ≥ 0.17;
  2. run about 200 three-frame calls of the current watch prompt;
  3. measure calls per second, and compare the answers with the Hugging
     Face path on the same frames.
  - Engine agreement matters: E4's evaluations used the Hugging Face path.

## Staged generation

| Stage | What | Gate (fixed before it runs) |
|---|---|---|
| 0 (free) | Schema, prompt, the causal input builder with its test, the command labeller, and a review sheet (frames beside the drawn graph) | Tests pass |
| 1 | About 20 clips (about 100 calls), mixed events including sheep, plus 3 simulator videos | Every graph reviewed by the user and the agent: valid format, object correct for the last frame, state claims true, nothing that needs the future, notes not looping, real variety. Iterate the prompt |
| 2 | 300–500 clips across event types | Summary statistics against thresholds; 30 random graphs reviewed by hand; recorded clips against simulator frames |
| 3 | Full annotation; cached per clip, resumable, watched while it runs | Starts only if stage 2's record passes |

## Experiments (each one change)

| Stage | Change | Check |
|---|---|---|
| S0 | *(Superseded: the user decided E4.1 is not run; E5's non-GNN baseline is arm A)* | — |
| S1 | Task token → Qwen's task, subgoal and object nodes | Sheep must hold |
| S2 | Full graph; arms A, B, C | Sheep, plus a mob held out of training |
| S3 | Qwen memory on a custom multi-step task | Only with the user's approval (outside the published suite) |

For the graph arms to differ, edges must carry information that node types
do not: e.g. a sheep and a pig both present, with only the sheep linked to
the subgoal. Stage 1's review should check that Qwen's graphs contain such
cases.

## Sources

- [vLLM recipe, Qwen3.5-9B](https://recipes.vllm.ai/Qwen/Qwen3.5-9B)
- [vLLM 0.17.0 release notes](https://newreleases.io/project/pypi/vllm/release/0.17.0)
- [Qwen3.5-9B model card](https://huggingface.co/QWEN/Qwen3.5-9B)
- RT-H (arXiv 2403.01823) and STEVE-1 (arXiv 2306.00937): hindsight
  language motions and goals (see e4-design.md).

## Stage 1: built, awaiting go-ahead (2026-10-13)

- **Code:**
  - `mcgnn/stages/graph_sample.py`: 20 training clips across sheep, other
    kills, iron ore, obsidian, other mining, crafting table, other crafting
    and smelting. Frames are decoded with the extract stage's own decoder;
    the stage stops if any step's labels differ from the stored ones.
  - `mcgnn/stages/graph_annotate.py`: every tick through both calls, then a
    bulk throughput check (192 requests per batch).
  - `mcgnn/graphs/vllm_engine.py` (vLLM 0.30.0, its own image);
  - `mcgnn/modal_e5.py`: `e5_sample` (CPU), `e5_annotate` (H100),
    `e5_stage1` (coordinator).
- **Checked free:**
  - the end-to-end test on a synthetic extraction with real encoded video
    (`tests/test_graph_stages.py`). It caught a missing codec
    initialisation;
  - the prompts rendered with Qwen3.5-9B's own chat template: 3 image slots,
    thinking off; belief prompt about 770 text tokens plus the images;
    choose prompt about 485.
- **Cost driver found:** a word-level graph plus memory is likely several
  hundred output tokens per belief call, so generation dominates. The
  throughput check runs on the H100, the likely GPU of a full run.
- **Launch:** `uv run modal run --detach src/mcgnn/modal_e5.py::e5_stage1`.
- **Estimate:**
  - sample about $0.02;
  - annotation about 6–9 min on an H100 (about $0.0012/s with its CPU and
    memory), about $0.45–0.65;
  - total about $0.5–0.7. Hard stops: 20 min CPU, 25 min GPU (worst case
    about $2).
- **Expected outputs:**
  - **SAMPLE:** 20 clips, about 480 frames, some menu frames, `full_ticks`
    about 50–57k;
  - **LOADED** within about 5 min;
  - **BATCH lines:** belief output means of 300–900 tokens, few truncated;
  - **ANNOTATE:** `belief_valid` ≥ 0.9.
- **Stop:** no LOADED line by 12 min, any OOM or traceback, or the first
  belief batch mostly truncated or invalid.

## Decisions on the audit (user, 2026-10-13)

1. **Belief schema: kept,** provided it stays flexible for other tasks and
   for tasks of growing complexity, e.g. a hierarchy of subgoals where each
   subgoal has its own subgraph, and when Qwen judges one achieved it
   introduces the next. Built: subgoals may have subgoals (`has_part`), an
   order (`then`), and a status as a property ("done", "next"); the prompt
   says to mark a finished subgoal done or leave it out and add the next.
2. **Edges reversed** to run along the flow task → subgoal → object →
   command (→ action). Built: `has_part` (task → subgoal), `targets`
   (subgoal → object), `calls_for` (subgoal → command), `guides` (object →
   command); describing nodes keep pointing into what they describe
   (property, location, event → object; direction, manner → command), since
   reversing those would cut them off from the action. **The graph need not
   be a DAG:** cycles are allowed where Qwen judges feedback useful; only
   self-loops are dropped.
3. **First tick:** memory starts as the task and the fact that the agent
   has just started, with no earlier screenshots yet
   (`prompts.first_memory`). Not found in the records before; recorded now.
   - *Note for review:* a training clip's first tick is the start of a 4.8 s
     window, not of the player's episode, so its frames can show activity
     already under way; the simulator rollouts start at a real episode
     start.
4. **Simulator rollouts in stage 1:** two sheep rollouts of the latest E4
   evaluation and one crafting-table rollout, annotated like the recorded
   clips; the summary compares the two sources (`by_source`).
5. **E5 acceptance criteria:** proposed in `acceptance.md` (E5).
6. **Memory size:** the 512-token limit was arbitrary and may rise if that
   helps. Stage 1's memories are at most 113 words (median 46) against the
   300-word limit, so it does not bind on 4.8 s clips; revisit for longer
   tasks.

## System 1's graph: the nodes code adds (proposal, 2026-10-13)

The user asked whether the graph always includes the DINOv3 patch
embeddings and the action output node(s), and whether it is well defined
that information reaches the action head. Neither is built for E5 yet
(E1's `mcgnn/fusion.py` has patch and action nodes, but not Qwen's graph).
Proposal:

- **Qwen writes only the task-level graph** (beliefs and commands). The
  patch nodes (576 per step) and the action node are added by code every
  step, so they are always present and never depend on Qwen's answer:
  Qwen could not write 576 patch nodes, and asking it to name the action
  node would only add a way to fail.
- **Edges code adds, every step:**
  - patch → action, from every patch (the sensory path always exists, as
    in E1);
  - patch → object, from the patches under the object's box (the user's
    decision: "object nodes link to the patches under Qwen's box");
  - command → action, from every command head;
  - **no stranded information:** any Qwen node with no directed path to
    the action node gets a `readout` edge to it, a separate edge type so
    the model can tell Qwen's structure from the fallback.
- **One action node** feeding both heads (camera and buttons), as in E1;
  one per head is the alternative.
- **Freedom against consistency (open):**
  - (a) as built: fixed node and edge types, free node text (at most 4
    words): consistent for System 1, but a new kind of relation needs a
    schema change;
  - (b) add one free relation, `relates`, whose short text label is
    embedded by the same frozen text embedder as an edge feature: new
    relations without a schema change, while the typed core keeps the flow
    rule;
  - (c) free types for nodes and edges: the most expressive, and the
    hardest for System 1 to learn from limited data.
  - Proposed: (b), with stage 1 measuring how often Qwen uses it.

## Window length (decided: option 3, user, 2026-10-13)

The user asked whether there is a principled reason for 4.8 s windows, and
whether longer recordings could be used.

- **Why 4.8 s:** it is GameWAM's clip format (96 frames at 20 Hz ending at
  the event), chosen for the feasibility gate because those clips could be
  downloaded by event (`research/datasets/training-data.md`). Not a design
  principle. The same record already plans longer windows (e.g. 30 s) cut
  from the raw VPT segments after the gate.
- **The raw segments are still served** (checked 2026-10-13): the 7.x index
  (17,886 files) downloads; of 20 random segments, 17 answered byte-range
  reads for both video and actions and 3 were missing (404). A segment is
  about 115 MB (about 5 min).
- **What longer windows give E5:** memory and subgoal hierarchies over many
  ticks instead of 5; fewer cold first ticks (1 in 25 at 30 s instead of 1 in
  5); room for tasks that take longer than 4.8 s (an obsidian mine takes
  about 9.4 s).
- **What they cost:** extraction and annotation grow with the frames. At the
  gate's measured rates (extraction about $3.6 for all clips; full annotation
  projected at $7–14), 30 s windows for every clip would be roughly 6× both,
  about $65–110, beyond the remaining budget.
- **Options:**
  1. keep 4.8 s clips (no new cost);
  2. 12 s windows for every clip (2.5×: about $25–45);
  3. keep the 4.8 s clips and add a few hundred 30 s windows for multi-step
     tasks (crafting chains, obsidian) where memory and subgoals matter
     (a few dollars).

**Window cutting (built 2026-10-14; one interpretation awaits the user).**
GameWAM's clips are not contiguous raw frames: its converter
(github.com/yunncheng/GameWAM, `--skip_null_actions --win_len 96 --bias 8`)
drops idle frames (no key, button or mouse movement for 3 frames) before
cutting, so a clip's 96 frames span more raw frames. A window that must end
in GameWAM's clip therefore lives in the same frame space.
**Proposal (agent's reading of "30 s", awaiting the user):** a window is the
600 kept frames ending where the GameWAM clip ends (607–802 raw frames in
the checks, idle frames skipped), its start trimmed so its decision steps
fall on the clip's, and shorter when the segment starts sooner (one check
gave 144 frames). The cutter (`mcgnn.data.vpt_windows`) writes GameWAM's own
parquet and MP4 format, so pack, extract and labels take windows unchanged.

## Full annotation: cost estimate (2026-10-13)

From stage 1's greedy run (H100, batches of 192; status.md):

- **Measured:** belief calls 0.099 s each (3 images, 685 output tokens
  on average, inflated by the loops); text calls 0.021 s (94 output tokens).
  Decoding runs at about 7,000 output tokens/s; text prompts prefill at
  roughly 75,000 tokens/s (inferred from the link call); an image is about
  233 prompt tokens.
- **Per tick now:** a belief call (about 0.09 s once loops stop, about 500
  output tokens) and a 6-frame footage call (about 2,200 prompt tokens, about
  250 output: about 0.08 s), so about 0.17 s on an H100 ($4.39/h with its CPU
  and memory).
- **Ticks:** 50,815 for the 4.8 s training clips, plus about 9,000 for 300
  windows of 30 s: about 60,000.
- **Estimate:** about 2.8 H100-hours, **about $12–15** with the instruct
  decoding (range $10–18 until stage 1 measures it). Thinking mode would be
  about 3× ($35–50) and is affordable only if stage 1 shows it is clearly
  better.
- **The GPU:** the H100 is the cheapest per tick. Generation speed follows
  memory bandwidth: an L4 is 3.5× cheaper per hour but about 11× slower;
  an A100-80GB is about level per dollar.
- **Ways to cut it, cheapest first:**
  1. larger batches in the full run (vLLM's cache holds about 170 sequences
     of 6,144 tokens; the bulk check used 192): no quality cost;
  2. 3 footage frames instead of 6, if stage 1's comparison shows no loss:
     about −15%;
  3. shorter answers (fewer nodes, a shorter memory): output tokens are most
     of the time;
  4. annotate fewer clips: less training data, so a last resort.

## Audit against the user's decisions (2026-10-13)

The user asked for all E5 code to be checked against the actual design.
Done by a separate read-only review and checked against the code before
acting.

**Fixed (no new decision needed):**

- **Commands from footage** (above), and the per-action measure.
- **An invalid belief answer wiped Qwen's memory** to "nothing yet" (20% of
  ticks in the greedy run). It now keeps the previous memory.
- **Memory limit:** the user's limit is 512 tokens; the code had 350 words
  "about 512 tokens", never measured. Measured on stage 1's memories with
  Qwen's tokenizer: 1.26 tokens per word (median), 1.68 at most, so 350 words
  could reach 586 tokens. Now 300 words (at most about 504).
- **Prompt timing:** the belief prompt said "about half a second apart";
  the frames are 0.4 s apart and repeat at a clip's start. It now says
  "spread over the last second (at the start, the same screenshot may
  repeat)".
- **Slot numbers** are now asked for on the LAST image, as boxes are.
- **Record contradictions** above: the tracker, the fixed command edges, the
  E4.1 baseline row, and "greedy decoding" in the one-service row, each
  marked as superseded or corrected.

**Open: the user's decision is needed (nothing changed):**

1. **The belief schema as built was never put to the user.** The table
   above proposed `task`, `subgoal`, `object`, `state` with sentence
   examples. The code (`mcgnn/graphs/schema.py`, stage 0) has:
   - node types: `task`, `subgoal`, `object`, `property`, `location`,
     `event`;
   - belief edges: `part_of`, `needs`, `target_of`, `property_of`,
     `location_of`, `event_of`;
   - command edges: `direction_of`, `manner_of`, `serves`, `acts_on`;
   - at most 4 words per node and 40 nodes per graph.
2. **Edge direction.** *(Decided: see "Decisions on the audit". This item
   wrongly listed argument → command as pointing against the flow; it
   points into the command, along it.)*
3. **The first tick of every clip starts cold:** no memory, and one frame
   shown three times. That is about 1 in 5 training graphs; at evaluation
   memory runs over the whole episode. Options: warm up from frames before
   the clip window, drop tick 0 from training, or keep it.
4. **The planned train-against-evaluation check was dropped.** Stage 1 was
   planned with 3 simulator videos beside the recorded clips; it was built
   with recorded clips only. That comparison is the planned check that
   training graphs match evaluation graphs.
5. **No E5 acceptance criteria yet.** The user's question ("stay as good as
   E4-min on sheep while being general") is not written as outcomes in
   `acceptance.md`, and stage 2's thresholds are not fixed.
6. **Minor, not a design question:** the E4 training cache key depends on
   `graphs/commands.py` through `instructions.button_masks`, so E5 edits
   re-key E4 training (E4 runs are dropped, so nothing is lost now). Moving
   `key_masks` to a neutral module would stop that coupling.

**Checked and aligned:** beliefs causal (frames at or before the tick,
asserted); memory chained per clip and rewritten each call, not a node
System 1 sees; Qwen prompted to keep where it looked and where things went;
no geometry facts, tracker, search sweep or box-size rule in the E5 path;
object boxes from Qwen on the last frame, refreshed each call; Set-of-Mark
numbering only when a menu is open; modifiers as nodes pointing to commands;
commands linked into the belief graph; crafting and smelting in the sample;
training-split clips only. System 1 for E5 (arms A, B, C; no task token;
patch nodes per step, graph held 1 s) is not built yet.

## Boxes and held commands (user questions, 2026-10-13; decided the same day)

**Boxes.** The stage 1 rerun's sheets show Qwen's object boxes often off
the object (never measured). The approved System 1 assembly links an object
node to the patches under its box, so a wrong box is a wrong edge. The user
asks whether to drop the boxes (and any tracker) and let System 1 find
moving objects from the DINOv3 patches and Qwen's camera commands.

- **What E4 says:** every E4 policy had one tracked object as input (R and
  T, `graph_full`); E4-min's best arm (Qwen motion instructions, 16/30)
  added instructions to it. So E4 does not show how instructions and
  patches do without the tracked object.
- **A cheap check exists:** E4's T3 checkpoint was trained with its target
  dropped 15% of the time (`TrainConfig.target_drop`), so it can be run
  online with Qwen's instructions and no target: 30 sheep trials, about
  $0.9, and a small evaluation option (not built). Against T3 + Qwen with
  the target (16/30), it measures what the boxes were worth.
- **If the boxes go:** object nodes keep their text but get no patch
  edges. Either they reach the action only through commands and the
  readout, or each is linked to every patch so attention can learn to
  ground it (arms A and B can; a GCN's mean over all patches cannot
  select). Qwen would no longer be asked for boxes (fewer output tokens).

**Held commands.** The user expects that at evaluation Qwen, deciding each
second afresh, may alternate (left, right, left) where a long hold is
needed (turning around, mining), while training commands follow the
footage. The user proposes keeping the last 3 movement commands in the
memory and asking Qwen to continue a longer action smoothly.

- **Measured on the stage 1 rerun** (camera left/right, consecutive ticks
  of the same clip, recorded clips):

  | Commands | both turning, same way | both turning, flipped | start or stop | neither |
  |---|---|---|---|---|
  | player (labels) | 9 | 11 | 34 | 26 |
  | footage (training) | 17 | 16 | 28 | 19 |
  | causal choice | 4 | 0 | 23 | 53 |

  The causal choice never flipped; it mostly did not turn at all. The
  players flipped on half their turning pairs: 4.8 s event clips end in
  aiming, with short corrections; long holds are rare in them (the 30 s
  windows will have more).
- **Agent's proposal:** code keeps the last 3 ticks' commands (all heads,
  since holding attack to mine is the same problem) and states them in the
  choose prompt, with "continue an action that is under way unless what
  you see now calls for a change"; Qwen's memory stays for the world. Code
  keeps them exactly, where Qwen rewriting them in its memory could drop
  or garble them. The annotation's choose call chains them per clip, so
  the flip and hold rates above are measured before any rollout.

**Decided (user, 2026-10-13):** no check on E4's checkpoint; System 1 is
built without the tracker and without Qwen's boxes, revisited only if
performance degrades. The command history is built as proposed above (the
user's idea, the agent's code-kept form). Next: the user's vision and
action routing (e5-spec.md, "System 1").
