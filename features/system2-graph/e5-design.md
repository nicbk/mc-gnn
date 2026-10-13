# E5 Design: Qwen-Written Task Graphs for System 1

Design record, started 2026-10-13. Nothing here has been built or run. The
user's decisions are marked as such; everything else is a proposal awaiting
review.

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
   - (b) commands and their links, text only, from the belief graph. At
     evaluation Qwen chooses the commands; in training it is given the
     hindsight commands and only links them.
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
| `object` | Qwen | "sheep" | Optional box; the gated tracker follows it between ticks, and it gets edges to the patches it covers |
| `state` | Qwen | "The sheep went out of view on the left." | — |
| `command` | Training: the next second's actions (hindsight). Evaluation: System 2 (see "Commands") | "Turn the camera left." | Fixed vocabulary |

**Edges among belief nodes are Qwen's,** from a fixed set of edge types:
- `part_of`: subgoal → task;
- `target_of`: object → subgoal;
- `describes`: state → object.

**Command nodes connect by fixed edges** (command → action node). Training
commands come from hindsight, after Qwen wrote its graph, so Qwen cannot draw
edges to them there; evaluation uses the same fixed edges.

**The command vocabulary covers everything the action labels record.** For
every action the vocabulary includes, the training phrase comes exactly from
the next second's labels:
- camera: the 5 current bins;
- movement: forward, back, strafe, jump, sneak, sprint;
- attack and use;
- inventory open/close and hotbar selection;
- in menus, cursor direction and click.

**Object grounding moves from hindsight to belief.** E1–E4 seeded the
object's mask from the hit position, which is the future. Under decision 3,
where an object is now is a belief: in training it comes from Qwen's causal
box, then from the gated tracker, exactly as at evaluation. This removes a
train/test difference that the earlier experiments had.

## How each concern is resolved

| Concern | Resolution | How it is checked |
|---|---|---|
| Commands must match what the player did | Made from the next second's action labels (decision 3) | Unit tests on known action arrays, as `clip_instructions` |
| Belief nodes must not use the future | The annotator receives only frames ≤ t and its own earlier notes from the same clip, in order; calls within a clip run sequentially | A test asserts the inputs. No judge is needed: causality is a property of the inputs |
| Training graphs must match evaluation graphs | **One System 2 service** (same model revision, engine, prompt, image preprocessing, frame sampling, period, greedy decoding) is used by both the annotation and the evaluation | Stage 2: the same annotator on recorded clips and on simulator frames (our existing rollout videos), with node-type counts, text-embedding distributions and object correctness compared |
| Nothing generated at scale without review | Stages 1–3 below, each gated in code on a record of the previous stage | Contact sheets reviewed by the user and the agent against a checklist written first |
| Cost | Measured before quoting (see "Speed") | Throughput probe |

## Commands: who writes them, where (user, 2026-10-13)

- **The design (user, corrected 2026-10-13):** System 2 writes the command
  nodes into the graph, and System 1 produces actions from the graph,
  commands included. Commands therefore cross from System 2 to System 1, in
  training and at evaluation.
  - **Training:** belief nodes are Qwen's causal answer; command nodes are
    the player's actual next second (hindsight). System 1 learns by
    behavioural cloning to act on commands in the context of beliefs and
    frames.
  - **Evaluation:** Qwen (System 2) writes both. Nobody has the future, so
    its commands are its own causal choice.
- **Qwen is frozen (user, 2026-10-13).** It is taken to be a capable general
  reasoner that, given its memory and the last period's frames, writes
  reasonable belief and command nodes zero-shot. Training is for System 1
  only: it learns to turn whatever graph Qwen writes into useful actions.
- **Consequences, as built:**
  - **Qwen writes the whole graph, commands included, in the annotation
    too.** For training, its commands are replaced by the hindsight ones.
    The replaced commands are kept: how often Qwen's causal command matches
    what the player did next is then known for free, before any training.
    It indicates how good test-time commands will be. It describes System
    2's commands, not a policy.
  - **Commands use a fixed vocabulary that Qwen chooses from,** so a test
    command is always a phrase System 1 has seen in training. Free-text
    commands would be new to System 1.
  - **System 1 will trust commands strongly.** In training they always match
    what is done next. Command dropout (0.3, as T3) also teaches it to act
    from beliefs and frames when no command is given.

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
| S0 | E4.1 (built; see e4-design.md) | Sheep baseline |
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
