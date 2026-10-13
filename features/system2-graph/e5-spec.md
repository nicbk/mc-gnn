# E5 Specification: the Decided Design

The canonical statement of what E5 is, as decided. Every row says who
decided it, and where it is implemented, or that it is not built yet or
awaits a decision. The reasoning, options and history behind each are in
[e5-design.md](./e5-design.md); what ran and what it cost is in
[status.md](./status.md); pass/fail criteria are in
[acceptance.md](./acceptance.md) (E5).

**Keeping it true:** a decision is recorded here when it is made, in the
same change as the code that implements it (AGENTS.md, "Record a decision
where the next agent will look"). A choice the code makes that no one
decided is listed under "Agent choices awaiting review", never presented as
a decision.

Status words: **built** (with the file), **not built**, **proposed**
(awaiting the user), **open** (needs a decision).

## Goal

| Decision | Source | Status |
|---|---|---|
| System 2's interface to System 1 is a graph Qwen writes every tick, not a tracker | user, 2026-10-13 | built (annotation side) |
| No task token in System 1: the task reaches it only through Qwen's nodes | user, 2026-10-13 | not built (System 1) |
| Question: stay as good as E4-min on sheep while being general; does graph structure beat full attention over the same nodes? | user, 2026-10-13 | criteria proposed (`acceptance.md`, E5) |
| Arms: (A) fully connected transformer over all nodes, (B) graph transformer along Qwen's edges, (C) GCN along the same edges; the rest of the policy fixed across arms | user, 2026-10-13 | not built |
| E4.1 is not run; E5's non-GNN baseline is arm A | user, 2026-10-13 | — |
| No hand-coded heuristics in E5: no tracker, search sweep, box-size rule, or geometry facts fed to Qwen | user, 2026-10-13 | built (none in the E5 path) |
| Crafting is in scope from the start | user, 2026-10-13 | built (sample groups, task sentences) |

## System 2 (Qwen)

| Decision | Source | Status |
|---|---|---|
| Qwen3.5-9B at a pinned revision, frozen (only System 1 trains) | user, 2026-10-13 | built (`system2.PINNED_REVISIONS`, `modal_e5.SYSTEM2_MODEL`) |
| Runs in its own vLLM image (vLLM 0.30.0, torch newer than MineStudio's), one H100 per annotation job | user approved, 2026-10-13 | built (`modal_e5.py`, `graphs/vllm_engine.py`) |
| One System 2 service for annotation and evaluation: same model, prompts, frame sampling, period, decoding | user, 2026-10-13 | built for annotation; evaluation not built |
| Called every 5 decision steps (1 s); the graph is held between calls | user, 2026-10-13 | built (`period=5`) |
| Three calls per tick: belief (causal), commands from the next second's footage (training), commands chosen from the frames up to now (evaluation; in the annotation only to measure) | user, 2026-10-13 (corrected) | built (`graphs/annotate.py`) |
| Belief and choose calls see only frames at or before the tick: 3 frames over the last second | user, 2026-10-13 | built, asserted (`watch_frame_steps`) |
| The footage call sees now, about +0.4 s and +1 s | user, 2026-10-13 (frames: agent proposal, approved) | built (`future_frame_steps`) |
| Memory: Qwen's own buffer, rewritten each call, chained per clip; not a node System 1 sees; long-horizon state lives there | user, 2026-10-13 | built (`annotate.py`, `prompts.py`) |
| Memory size: was "up to 512 tokens"; the user called that arbitrary and allowed more if it helps. Now 300 words (≤ 512 tokens as measured); stage 1's memories reach 113 words | user, 2026-10-13 | built (`prompts.MEMORY_MAX_WORDS`) |
| Qwen is prompted to keep progress, its plan, where things went and where it has looked | user, 2026-10-13 | built (belief prompt) |
| First tick: memory is the task plus "I have just started, so there are no earlier screenshots yet" | user, 2026-10-13 | built (`prompts.first_memory`) |
| A missing or invalid memory keeps the previous one (never wiped) | agent fix after the audit, user informed | built |
| Menus: slots numbered on the images (Set-of-Mark), only when a menu is open | user, 2026-10-13 | built (`graphs/slots.py`) |
| Decoding: greedy looped; try the model card's instruct settings and thinking mode, each against greedy | user, 2026-10-13 | built (`vllm_engine.DECODINGS`); choice open until stage 1 runs |

## The graph Qwen writes

| Decision | Source | Status |
|---|---|---|
| Two kinds of node: belief nodes (causal: task levels, objects, where they are, what just happened) and command nodes (reflexive actions, above all camera moves) | user, 2026-10-13 | built |
| Fine-grained nodes: a word or very short phrase each (at most 4 words), connected so structure carries how information flows between levels | user, 2026-10-13 | built (`schema.MAX_TEXT_WORDS`) |
| **Open vocabulary:** node text is free (any mob, item, block, place); each node's text is embedded by the frozen text embedder (Qwen3-Embedding-0.6B, as for E4's instructions), on the fly. Only node and edge types are fixed | user, 2026-10-13 | parsing built; embedding not built (System 1 data) |
| Node types: task, subgoal, object, property, location, event, concept (anything else) | user, 2026-10-13 (schema kept; `concept` added with `relates`) | built (`schema.BELIEF_TYPES`) |
| Flexible for harder tasks: subgoals may have subgoals (`has_part`) and an order (`then`), and a status as a property ("done", "next"); Qwen marks a finished subgoal done or drops it and adds the next | user, 2026-10-13 | built (schema, belief prompt) |
| Edges run along the flow task → subgoal → object → command (→ action): `has_part`, `targets`, `needs`, `calls_for`, `guides`; describing nodes point into what they describe (`property_of`, `location_of`, `event_of`, `direction_of`, `manner_of`) | user, 2026-10-13 | built (`schema.py`) |
| `relates`: any other relation, with a short free-text label (embedded like node text) | user, 2026-10-13 | built (`schema.LABELLED_EDGES`) |
| Not necessarily a DAG: cycles allowed where Qwen judges feedback useful; self-loops dropped | user, 2026-10-13 | built, tested |
| Modifiers are nodes pointing to commands ("fast" → "turn camera") | user, 2026-10-13 | built |
| Commands are linked into the belief graph (intricate graph), not only to the action node | user, 2026-10-13 | built (`LINK_EDGES`) |
| Object nodes carry Qwen's box on the last frame, refreshed each call; System 1 links them to the patches under the box | user, 2026-10-13 | box built; patch links not built |

## Commands

| Decision | Source | Status |
|---|---|---|
| Training commands are written by Qwen from the next second's footage, not computed from labels; evaluation commands are Qwen's causal choice; same writer in both | user, 2026-10-13 (corrected) | built |
| A fixed command vocabulary, so evaluation commands are phrases System 1 has seen | agent proposal, accepted with the redesign | built (`commands.HEADS`) |
| Only some heads take arguments (camera and cursor: direction and manner; walk: direction) | agent proposal, accepted with the redesign | built (`commands.HEAD_ARGUMENTS`) |
| Measure: Qwen's commands should generally track what the player did, not reproduce the labels' exact combinations; per-action channels scored by balanced accuracy against chance; labels are for measuring only | user, 2026-10-13 | built (`graphs/tracking.py`) |

## Data and staged generation

| Decision | Source | Status |
|---|---|---|
| Training graphs are written by Qwen, not built by code | user, 2026-10-13 | built |
| The budget may rise, but generation is staged, with manual checks before anything at scale | user, 2026-10-13 | built (stages 1–3 below) |
| Stage 1: about 20 recorded clips plus 3 simulator rollouts; every graph reviewed by the user and the agent | user, 2026-10-13 | built (`stages/graph_sample.py`); not yet reviewed |
| Training graphs must match evaluation graphs: the rollouts are annotated like the clips and compared | user, 2026-10-13 | built (`graph_annotate.by_source`) |
| Clip length: GameWAM's 4.8 s event clips (the gate's data). Longer windows from the raw VPT segments were already planned (`research/datasets/training-data.md`) | user question, 2026-10-13 | **open** (see e5-design.md, "Window length") |

## System 1 (not built)

| Decision | Source | Status |
|---|---|---|
| DINOv3 patch nodes update every System 1 step; the System 2 graph is held between Qwen's calls | user, 2026-10-13 | not built |
| The graph always includes the vision patch nodes and action output node(s), and information must reach the action head | user, 2026-10-13 | proposed: code adds them every step, with guaranteed paths (e5-design.md, "System 1's graph") |

## Agent choices awaiting review

Choices the code makes that the user has not decided. Each shapes the data.

- Stage 1's sample: 20 clips by event group (`graph_sample.STAGE1_GROUPS`).
- Task sentences ("Kill a sheep.", "Make …" for crafting and smelting).
- The labels' command thresholds (camera turn ≥ 15°, slow < 30°, fast ≥ 60°;
  keys held ≥ half the second; attack ≥ 25%), used only for measuring.
- Prompt wording, including examples Qwen copies the format from.
- Per-call token limits (belief 1200, commands 400, thinking +3000).
- The rollouts' menu state from the slot detector (≥ 30 slots).
