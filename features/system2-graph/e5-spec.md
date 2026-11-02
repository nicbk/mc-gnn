# E5 Specification: the Decided Design

The canonical statement of what E5 is, as decided. Every row says who
decided it, and where it is implemented, or that it is not built yet or
awaits a decision. The reasoning, options and history behind each are in
[e5-design.md](./e5-design.md); what ran and what it cost is in
[status.md](./status.md); pass/fail criteria are in
[acceptance.md](./acceptance.md) (E5); the order of the remaining work is in
[e5-plan.md](./e5-plan.md).

**Keeping it true:** a decision is recorded here when it is made, in the
same change as the code that implements it (AGENTS.md, "Record a decision
where the next agent will look"). Who decided is stated exactly: **user**
for the user's decisions, **agent** for an agent's proposal or reading of
them (awaiting the user unless marked confirmed). Choices nobody decided
are listed at the end. Checked row by row against the code by an
independent review on 2026-10-13; its corrections are applied here.

Status words: **built** (with the file), **not built**, **open** (needs a
decision).

## Goal

| Decision | Source | Status |
|---|---|---|
| System 2's interface to System 1 is a graph Qwen writes every tick, not a tracker | user | built (annotation side) |
| No task token in System 1: the task reaches it only through Qwen's nodes | user | not built (System 1) |
| Question: stay as good as E4-min on sheep while being general; does graph structure beat full attention over the same nodes? | user | criteria proposed by the agent (`acceptance.md`, E5), awaiting the user |
| Arms: (A) fully connected transformer over all nodes, (B) graph transformer along Qwen's edges, (C) GCN along the same edges; the rest of the policy fixed across arms | user | not built |
| E4.1 is not run; E5's non-GNN baseline is arm A | user | — |
| No hand-coded heuristics in E5: no tracker, search sweep, box-size rule, or geometry facts fed to Qwen | user | built (none in the E5 path; reviewed) |
| Crafting is in scope from the start | user | built (sample groups, task sentences) |
| The annotation must cost a small fraction of the ~$50 the Hugging Face path would have cost (that path was rejected) | user | built (vLLM; projected $7–14 at greedy speeds) |

## System 2 (Qwen)

| Decision | Source | Status |
|---|---|---|
| Qwen3.5-9B at a pinned revision, frozen (only System 1 trains) | user | built (`system2.PINNED_REVISIONS`, `modal_e5.SYSTEM2_MODEL`) |
| Its own vLLM image (vLLM 0.30.0), one H100 per annotation job | agent proposal; the user approved the stage-1 runs on it | built (`modal_e5.py`, `graphs/vllm_engine.py`) |
| One System 2 service for annotation and evaluation: same model, prompts, frame sampling, period, decoding | agent proposal (e5-design.md, "How each concern is resolved") | built for annotation; evaluation not built |
| Called every 5 decision steps (1 s); the graph is held between calls | user | built (`period=5`) |
| Calls per tick: belief (causal), then commands: in training written from the next second's footage, at evaluation chosen from the frames up to now | user (two calls; commands from footage: corrected 2026-10-13) | built (`graphs/annotate.py`) |
| *(Superseded 2026-10-13 by the user: the evaluation-time choice is not run in the annotation stages; replayed on recorded footage it measures agreement with that player, not quality, and its command history would hold choices that never happened in the footage. Evaluation commands are judged in closed-loop rollouts.)* In the annotation, also the causal choice | agent | removed from `annotate.py` |
| The belief call (and, at evaluation, the choose call) sees only frames at or before the tick | user (causal beliefs) | built, asserted (`watch_frame_steps`) |
| 3 frames per call, spread over the last second | agent (carried over from E4's `WATCH_FRAMES`) | built |
| The footage call sees every stored frame of the next second: 6 (now and each 0.2 s step), so fast moves are less likely to fall between frames; near a clip's end each available frame once | agent, answering the user's concern that 3 frames miss fast moves | built (`annotate.FOOTAGE_FRAMES`) |
| A 3-frame comparison of the footage call (stage 1, 2026-10-13: no reliable difference at about 80 ticks); off since the footage call gets the game's record | agent | built (`compare_frames`), off by default |
| Memory: Qwen's own buffer, rewritten each call, chained per clip; long-horizon state lives there, not in a node System 1 sees | user | built (`annotate.py`, `prompts.py`) |
| Memory size: "up to 512 tokens", which the user later called arbitrary and allowed to grow if useful. Now 300 words (≤ 512 tokens as measured); stage 1's memories reach 113 words | user; the word count is the agent's | built (`prompts.MEMORY_MAX_WORDS`) |
| Qwen is prompted to keep where it has looked and where things went (user), plus progress and its plan (agent) | user + agent | built (belief prompt) |
| Qwen is told, in one sentence, that its graph guides a controller that sees the same screen and acts on its commands (it draws no edges to the controller's nodes) | user, 2026-10-13 | built (`prompts.CONTROLLER_NOTE`, belief and command prompts) |
| First tick: memory is the task plus "I have just started, so there are no earlier screenshots yet" — "for now, as long as it is sufficient" | user | built (`prompts.first_memory`); see "Open" |
| Hallucinated beliefs must be addressed (stage 1: a bow the player did not hold, a plank "just placed" at the first tick) | user, 2026-10-13 | built as prompt guidance (agent's wording): name only what is seen or remembered, the held item is the highlighted hotbar slot; the first memory adds "I know nothing of what happened before". Checked by the review |
| A missing or invalid memory keeps the previous one (never wiped) | agent fix, reported to the user | built, tested |
| Menu slots marked for Qwen (Set-of-Mark), allowed for initial performance | user | built (`graphs/slots.py`) |
| Slots are marked with **letters, not numbers**, so no mark can be read as a stack count (stage 1 rerun: "oak log [16]", 16 a count) and the hotbar's counts are not taken for slot marks | user, 2026-10-13 | built (`slots.slot_label`) |
| **The hotbar is lettered A to I at all times**, so Qwen can name the held item's slot and the slot the player switches to; the marks small enough not to hide the items | user, 2026-10-13 | built: without a menu, a lettered close-up of the HUD hotbar follows the frames (`slots.hud_hotbar`, `slot_closeup`); in a menu, the menu's bottom row (the hotbar) is A to I and the other slots J, K, … (agent's design) |
| The hotbar commands name the same letters: "select hotbar A" … "select hotbar I" (the record's hotbar.1 … hotbar.9) | agent, following the user's reason for lettering the hotbar | built (`commands.HOTBAR_LETTERS`), awaiting review |
| A slot Qwen names that was not on the close-up is dropped from the node (the node is kept), so no object points at patches that were not lettered | agent fix after the stage 1 rerun (65 of 82 ticks without a menu named a slot) | built (`schema.keep_shown_slots`) |
| The marks must not hide the slots' contents (numbers drawn on the 640×360 frame covered them: a major problem) | user, 2026-10-13 | built: the game frames stay unmarked, and a lettered close-up (3× larger, or more for small GUI scales; small corner labels) follows them in the belief and choose calls (`slots.closeup`; agent's design) |
| Menu slots are looked for only when a menu is open (else the hotbar's close-up) | agent | built |
| Whether Qwen can read the letters is measured, not assumed (the user asked): known-answer questions on every close-up of a sample: read all codes; name the inventory slots holding items (menus); name the highlighted hotbar slot. Qwen receives the close-ups at about their drawn size (its processor rounds sides to multiples of 32 px); letters are about 10 px tall | user's question; the probe is the agent's | built (`graphs/legibility.py`, `modal_e5.e5_legibility`); run 2026-10-13: letters legible (highlighted slot 78/78, no code misread); item-to-letter linking weaker in crowded menus (precision 0.80, recall 0.90 within the inventory rows); status.md |
| Decoding: greedy looped; try the model card's instruct settings and thinking mode, each against greedy | user | built (`vllm_engine.DECODINGS`) |
| Instruct is used: belief answers 97% valid, none looping. Thinking was stopped by the stop rule (half its answers never finished reasoning within 3,000 tokens) and would cost several times more | agent recommendation after stage 1; the user approved running instruct only | built |

## The graph Qwen writes

| Decision | Source | Status |
|---|---|---|
| Two kinds of node: belief nodes (causal: task levels, objects, where they are, what just happened) and command nodes (reflexive actions, above all camera moves) | user | built |
| Fine-grained nodes: words or very short phrases, connected so structure carries how information flows between levels | user | built; the 4-word limit is the agent's, and longer text is kept and flagged (`schema.MAX_TEXT_WORDS`) |
| Each node is embedded by the frozen text embedder | user | not built (System 1 data) |
| Open vocabulary: node text is free (any mob, item, block, place), embedded on the fly | user, 2026-10-13 | parsing built; embedding not built |
| **Soft schema:** the default node and edge types are encouraged for consistency, but where none fits Qwen may write its own short type (a word or two) for a node or an edge; System 1 embeds the type words with the text embedder, so a custom type keeps its meaning | user, 2026-10-13 | parsing built (`schema.CUSTOM_TYPE_WORDS`, `custom=True`); embedding not built |
| Default belief node types: task, subgoal, object, property, location, event (the schema as built, kept by the user if flexible enough for other and harder tasks) | user | built (`schema.BELIEF_TYPES`) |
| *(Superseded by the soft schema: the `concept` node type and `relates` edges with labels.)* | — | removed |
| Subgoal hierarchies: subgoals may have subgoals (`has_part`) and an order (`then`), and a status as a property ("done", "next"); Qwen marks a finished subgoal done or drops it and adds the next | user (the flexibility); agent (these edges and the prompt) | built |
| Edges run along the flow task → subgoal → object → command (→ action) | user ("reverse them") | built (`schema.py`) |
| Describing nodes point into what they describe (property, location, event, direction, manner) | agent's reading of "reverse them" (reversing these would cut them off from the action) | built |
| Which node types each default edge type is meant to join: an edge that fits only reversed is reversed (stage 1: 40 of 104 dropped edges were simply backwards); one that fits neither way is kept, its type word carrying the meaning (e.g. "needs" between two objects: an ingredient) | agent's table; the keep-rule follows the user's soft schema | built (`schema.EDGE_ENDS`), awaiting review |
| Not necessarily a DAG: cycles allowed where Qwen judges feedback useful; self-loops dropped | user | built, tested |
| Modifiers are nodes pointing to commands ("fast" → "turn camera") | user | built |
| Commands are linked into the belief graph (intricate graph), not only to the action node | user | built (`LINK_EDGES`) |
| *(Superseded 2026-10-13 by the user: no Qwen boxes feed System 1; Qwen routes the vision node instead, see "System 1".)* Object nodes link to the patches under Qwen's box | user | box parsed; patch links not built |

## Commands

| Decision | Source | Status |
|---|---|---|
| Training commands are written by Qwen from the next second's footage, not computed from labels; evaluation commands are Qwen's causal choice; the same writer in both | user (corrected 2026-10-13) | built |
| The footage call is also given the game's record of the keys and mouse used over that second (the labels): the facts come from the record, the wording and links from Qwen. Stage 1 showed Qwen cannot read actions from frames alone. Rollouts have no labels and get footage only | user, 2026-10-13 (after stage 1) | built (`prompts.RECORD_SENTENCE`, `annotate.py`) |
| The causal choice compared with what the player did measures imitation of that player, not the quality of evaluation commands (a good command can differ from the player's); that quality is shown online | user, 2026-10-13 | reported, not gated |
| A fixed command vocabulary, so evaluation commands are phrases System 1 has seen | agent | built (`commands.HEADS`), awaiting review |
| Only some heads take arguments (camera and cursor: direction and manner; walk: direction); at most one manner per head; a node's text must be in its type's vocabulary | agent | built (`commands.HEAD_ARGUMENTS`, `prompts.parse_command`), awaiting review |
| The vocabulary as listed for Qwen says a turn may take two directions, which heads act in a menu, and what "attack" (hit or mine) and "use" mean (stage 1: up/down dropped from two-direction turns; "right click" chosen to mine) | agent fix after stage 1 | built (`commands.MENU_HEADS`, `HEAD_MEANINGS`) |
| Evaluation commands should look like training commands: the choose call asks for every action of the next second, as the game would record it (training commands follow the record: 2 per tick; the causal choice gave 1) | user, 2026-10-13 | built (`prompts.COMMAND_MODES`) |
| Links into a command may also use a custom type; a link written from the command to the belief is reversed | agent, following the soft schema | built |
| Qwen should write edge directions consistently itself, custom edges included, not rely on the parser reversing default types: one direction rule for every edge in the prompt, and each default edge listed with its ends ("property → object or subgoal or task"), generated from `EDGE_ENDS`. Measured: the share of default-type edges and links the parser had to reverse (stage 1 baseline 7.7% and 7.8%) | user, 2026-10-13 | built (`prompts.EDGE_DIRECTION`, `graph_annotate.edge_direction`) |
| Camera up/down must be captured: the footage call is asked to keep every action of the record with all its directions (stage 1: "right down" written as "right" on 18 ticks; up/down 0.59) | user, 2026-10-13 | built (`prompts.RECORD_ASK`); to be verified by stage 1 |
| Measure: Qwen's commands should generally track what the player did, not reproduce the labels' exact combinations | user | built (`graphs/tracking.py`) |
| How: 7 per-action channels scored by balanced accuracy against chance (1/k). With the record given, the footage score shows whether Qwen follows the record | agent | built, awaiting review |
| *(Removed 2026-10-13 with the choice in the annotation.)* Training commands are compared with evaluation commands (commands per tick, head shares) | agent | removed |
| **Held commands:** the choose call is shown what it chose at the clip's last 3 ticks, oldest first, and asked to use them only to carry a longer action through where it still fits what it sees, and otherwise to change course (user's wording after stage 1, 2026-10-13: the earlier "continue an action under way" made it choose "attack" nearly every tick), so evaluation commands do not alternate where an action must be held (turning around, mining) | user, 2026-10-13 (the proposal; the user's version kept the last 3 movement commands in Qwen's memory). **Evaluation only:** the footage call, which writes the training commands, is never shown a history (enforced in `prompts.command_text`, tested) | prompt built (`prompts.history_text`, `vllm_engine.commands(histories=...)`); chaining the history per episode belongs to the evaluation service (not built); the agent's choices: code keeps the history, not Qwen's memory; every command counts, not only movement; an invalid choice counts as nothing; the wording. Judged in closed-loop rollouts (the open-loop measure was dropped with the choice) |
| **A "walk" without a direction is read as "walk forward"**, in training and evaluation commands alike (Qwen writes "walk" alone to mean forward: stage 2's game records agree for 84% of 121 bare walks, 89% include forward). Chosen over filling the direction from the record, which would fix training commands only | user, 2026-10-14 | built (`prompts._bare_walk_forward`, in the command parser) |
| The footage call's routing is kept: edges from "vision" into a command (Qwen judges the command needs the screen) and from beliefs into "action" (stage 2: 387 and 35 per 2,060 answers had been dropped); nothing Qwen routes is excluded from the graph or from the counts | user, 2026-10-14 ("those nodes are important and we must keep the contents of the graph") | built (`prompts._routes`) |
| Command answers may run to 1,000 tokens (400 cut off a fifth of them; none looped: Qwen often restates its beliefs first, which helps it or not but is dropped by the parser) | user, 2026-10-13 | built (`vllm_engine.COMMAND_MAX_TOKENS`) |

## Data and staged generation

| Decision | Source | Status |
|---|---|---|
| Training graphs are written by Qwen, not built by code | user | built |
| The budget may rise, but generation is staged, with manual checks before anything at scale | user | stage 1 built; stages 2–3 not built |
| Stage 1: about 20 recorded clips (about 100 calls) plus 3 simulator rollouts; every graph reviewed by the user and the agent | user (the plan of e5-design.md, "Staged generation") | built (`stages/graph_sample.py`); not yet run or reviewed |
| Training graphs must match evaluation graphs: rollouts annotated like the clips and compared | user | built, compared task by task (`graph_annotate.by_source`) |
| Stage 2: 300–500 clips; statistics against thresholds, 30 random graphs reviewed, recorded clips against simulator frames | user (the plan) | built (`graph_sample.STAGE2_GROUPS`: about 400 clips stage 1 did not use, and 12 rollouts from two other runs; `modal_e5.e5_stage2`; `scripts/review_graphs.py --random 30`); not run |
| The stage-2 gate: pass levels fixed before stage 2 runs; stage 3 refuses to start unless stage 2's summary passes them all | AGENTS.md rule; the levels are the agent's, awaiting review | built (`stages/graph_gate.py`); stage 3's refusal is built with stage 3 |
| Stage 3: full annotation, cached per clip, resumable, starting only if stage 2's record passes | user (the plan) | built, not run (`modal_e5.e5_stage3`): the gate re-reads stage 2's run `af9d7fc6ae1a2c18` and its rerun `dc53f78a9c49fbdc` with the current parser and refuses unless both pass (both pass locally); the sample reads each pack once and takes every clip, validation included, plus the windows (`graph_sample.run_full_part`, 16 CPU parts, resumable per clip); annotation on 8 H100s, the windows on their own shard so they run in full batches (`graph_annotate.shard_ids`), resumable per chunk; then the graph table (`e5_graphs`). Shard and part counts are the agent's choices; **run 2026-10-14**: 66,653 ticks, gate passed overall and on the training clips, about $27.8 (status.md) |
| Clip length: keep GameWAM's 4.8 s event clips and add a few hundred 30 s windows from the raw VPT segments, for multi-step tasks where memory and subgoals matter | user (option 3 of e5-design.md, "Window length") | cutter built and verified (`data/vpt_windows`); the window stage built, not run (row below) |
| A window is 600 frames in GameWAM's frame space (idle frames skipped, as GameWAM's converter does), ending where the GameWAM clip ends; written in GameWAM's own format so pack, extract and labels take it unchanged | agent's interpretation of "30 s"; confirmed by the user 2026-10-14 ("as long as we have high quality longer duration video clips we can use for specific tasks") | built; checked against GameWAM's own files on 17 clips (exact actions and state; frames within re-encode noise) |
| **The window stage:** about 300 GameWAM clips chosen by task family (default: 40 sheep kills, 40 crafting tables, 100 tool chains, 60 smelting, 60 long mining; `configs/windows.py`), seeded, drawn from both sides of the split in proportion to the eligible clips (about 12% validation), at most one window per raw segment; cut on Modal CPU (resumable, committed every minute, network errors retried, segments answering 404 or not reproducing GameWAM's clip skipped and counted, replaced by the next clip in order); `clips.json` in the prepare stage's format, so pack → extract → labels take the windows unchanged; `window_data` packs and extracts them (DINOv3, 2 shards) only if the cut passes checks fixed beforehand | agent, implementing the user's option 3 and split rule; the mix, counts, seed and checks await the user (last section) | built (`stages/windows.py`, `stages/window_select.py`, `modal_app.windows` and `window_data`, keys `modal_s2.window_data_keys`; the image now ships `assets/` files, `modal_app.package_ignore`); tested offline; not run (about $0.8–1.5 with packing and extraction, status.md 2026-10-14) |
| The full annotation must be inexpensive, since it may need to run more than once | user, 2026-10-14 | measured at about $18 per full pass (speed check); cuts proposed in status.md |
| **Stage 3 also annotates the validation clips and the 30 s windows**, in the same pass, with the split kept strict: validation is by player (as E1–E4), a window takes the split of the player it was cut from, and no clip or window of a validation player is ever trained on | user, 2026-10-14 | windows: built (a window keeps its source clip's player, so its side; `stages/window_select.py`; checked again before `clips.json` is written; tested); stage 3: not built (the full sample counts training clips only, `modal_e5._full_ticks`) |
| **No choose call in stage 3.** The agent proposed storing, on every training tick, the commands Qwen would choose without seeing the future, as insurance for training on evaluation-like commands; the user declined: such commands need not agree with what the player did next, so as training inputs beside the player's actions they would contradict the labels. Robustness to imperfect commands at evaluation, if needed, comes from perturbing the footage commands at training time (free) | user, 2026-10-14 | stage 3 annotates belief and footage calls only (about $23) |
| **Before paying for stage 3, System 1's data path is dry-run on stage 2's annotation** (graphs assembled, paired with the cached DINOv3 features at every step, tensors built, one batch overfit), so a field the trainer needs is found missing before the full pass | user, 2026-10-14 (agent's proposal, accepted) | not built |
| **Speed-ups are classed by whether they change behaviour.** Those that only schedule work (preparing ticks ahead on a thread pool, chunks cut by frames, shards across GPUs) keep the system's behaviour and need no quality test; a change to what Qwen writes (the compact answer format) changes behaviour and must not replace the current path until a comparison shows no regression | user, 2026-10-14 | classification in status.md (2026-10-14, "Speed-ups by behaviour"); format change not built |
| **Cost cuts tested as opt-in settings, the stage-2 configuration kept as the default** (H100, belief and footage calls in separate batches, the bulk throughput measurement on): paired calls (each tick's footage calls batched with the next tick's belief calls), skipping the bulk measurement, and the GPU type, tested together on a B200 against the fixed comparison checks, then the full annotation re-projected; adopted only if the checks pass | user, 2026-10-14 | built (`annotate.annotate_clips(paired=...)`, `VllmEngine.footage_and_beliefs`, `graph_annotate.run(measure_bulk=...)`, `e5_annotate`/`e5_speed_check` `gpu`, `paired`, `measure_bulk`); defaults proven unchanged (engine requests, settings and parsing identical on a fake vLLM; prompts byte-identical; annotation records identical on 29 real clips with a deterministic fake engine), and paired mode gives identical records there. B200 run with paired calls (2026-10-14, `9f388e8728272e58`): gate passes, 18 of 19 checks pass (vision edges per tick 2% above the bound), but the full annotation projects to about $22 against about $17.9 on H100s, so **not adopted; the H100 stage-2 configuration stays** |
| **The current JSON answer format is the preserved baseline**; the compact format is added beside it as an option (part of the cache key), first checked free for reader equivalence on stored answers, then compared on the same 412 stage-2 clips against the JSON run (`dc53f78a9c49fbdc`) with criteria fixed before launch; it replaces nothing unless it passes | user, 2026-10-14 | built as an option (`graphs/lines.py`; `prompts.ANSWER_FORMATS`; `answer_format` of `VllmEngine`, `e5_annotate` and `e5_speed_check`, in the cache key); JSON prompts byte-identical to before; reader equivalent on all 4,045 stored answers that were valid JSON; checks fixed in `stages/format_comparison.py`; compared 2026-10-14 (`1ad598ad8e2d5779`): **regression** (gate fails; 16 of 19 checks fail; status.md), so **not adopted: JSON stays the annotation format**; the option stays in the code, unused |
| **The project's cost cap is $135** (from $50): the user approved the agent's estimate of $100–135 for the whole project ("I approve the cost cap"); the figure is the agent's reading, the top of that estimate | user, 2026-10-14 | recorded in DESIGN.md, "Compute"; spend so far about $51.5 |
| Every training run records the quantity of data and what it covers (clips, decision steps and hours, by event family and event, training and validation), next to its training time, GPU and cost, so architectures and prior approaches are compared at a known amount of data and compute | user | built (`mcgnn/data_card.py`, in the train stage's metrics) |

## System 1 (not built)

| Decision | Source | Status |
|---|---|---|
| **Arms B and C pass messages 4 rounds** (2 before): the smallest depth that reaches about 99% of nodes, whole ticks, task nodes and Qwen's patch routes; with 2, only 34% of ticks had every patch route reach the action (`scripts/graph_reach.py`, status.md 2026-10-14). The over-smoothing literature was weighed (residual connections each round; Kipf & Welling's residual GCN held its accuracy to 10 layers) | user, 2026-10-15 | built (`TrainConfig.graph_layers`, `modal_e5.E5_GRAPH_LAYERS`); B at 4 rounds is trained next, then evaluated. The 2-round checkpoints of B and C are kept (`E5_TRAINED["…@2"]`). Arm A's depth (2 layers) is not decided |
| **Arm A is a plain transformer matched to B:** full attention from the action and Qwen's nodes to every node, with no edge kinds and no use of Qwen's edges (nor edge words, slot links or vision routing); everything else as B (4 rounds, width, heads, each round's residual, LayerNorm and feed-forward, patches as fixed sources with B's offset features, the training recipe and data); its feed-forward width (3,713 against B's 1,024) brings its parameters to B's (both 60.50M; graph module 36.25M), since B's extra parameters are its per-edge-kind attention. The positive result for structure is A doing worse than B | user, 2026-10-15 | built (`qwen_fusion.QwenGraphFusion` arm `qwen_dense`, `matched_ffn_width`; tests: A ignores edges and reaches every node in one round, B needs both; equal parameter counts); training then evaluation launched. Arm C (39.5M) is not capacity-matched to A and B |
| **Structure tests: does the graph beyond its commands help?** Test 1: arm A's module (a plain transformer, parameter-matched to B) over the commands only, each command head merged with its arguments into one phrase node ("turn camera left slow"), embedded as one text; the screen and the action as in A. If it matches B, the commands are enough and Qwen is only steering. Test 2 (if test 1 falls short of B): arm B's module over the command subgraph only (heads, their argument nodes and argument edges, unmodified), with an edge from the screen to each command and from each command to the action. If it approaches B, the commands suffice but the separate nodes and graph structure help. Both trained and evaluated as A and B | user, 2026-10-15 | built: `graphs.views` (views `phrases`, `commands`), applied in `tensors.build`, so training and live evaluation share it; `PolicyConfig.graph_view`, checked against the table in training and the live graphs in evaluation; `e5_train --arms qwen_dense:phrases,qwen_transformer:commands`. A screen edge Qwen drew to a command keeps Qwen's word, as B reads it; other commands get "shows" (user, 2026-10-15). Agent's choices awaiting review: listed in `graphs.views` (screen edges to heads only; argument order; a head keeps its slot letter); invalid beliefs held as in B (the same ticks read). Both trained on the user's request (2026-10-15) |
| **Planned, after the regular arm C experiments:** arm C with attention instead of equal weighting on the edges from the DINOv3 patches to their destination nodes only (the rest of C unchanged) | user, 2026-10-15 | not built |
| **Held-out mob for S2: zombie.** Zombie clips are left out of System 1's training (filtered at training time; their annotation is kept) and the held-out test is killing a zombie | user, 2026-10-14 | training filter built (`TrainConfig.exclude_events`; zombie clips leave training and validation alike, so model selection never sees them); zombie evaluation task built (`evaluation.tasks`, `kill_entity:zombie`: JARVIS-VLA's released `kill_zombie.yaml`, read at commit 0aafd2e: world seed 3001859308298079279, `/time set night`, one zombie 3–10 blocks ahead, diamond sword, 300 steps; its unused `teleport` field left out, as JARVIS-VLA's evaluator does); not yet run |
| **The first tick's "I have just started" memory needs no change:** Qwen is not trained; System 1 trains on the graphs, and at evaluation Qwen starts every episode with the same text, so tick-0 graphs are made the same way in both | user, 2026-10-14 (closes the open item) | nothing to build |
| **Robustness to imperfect commands is a later, separate test:** after the initial arms, train again with the footage commands randomly dropped or perturbed and compare | user, 2026-10-14 | not built |
| **S1's design is reopened:** a single-arm check (arm A against E4-min) assumes arm A is representative; **the three arms are trained at once** (one seed each), each compared with E4-min | user, 2026-10-14 | built (`modal_e5.e5_train`, E4's T3 recipe with the arm in place of E4's targets and instructions); not run |
| **Watch the Modal usage limit** ($92.50 at $85.34 used; a $10 payment at $90 should raise it, per the dashboard; Modal's docs do not say whether running jobs stop at the usage limit): run the cheapest arm first and check the limit rose before the others; training resumes from its last epoch if stopped | user's concern, agent's procedure, 2026-10-14 | procedure |
| DINOv3 patch nodes update every System 1 step; the System 2 graph is held between Qwen's calls | user | not built |
| The graph always includes the vision patch nodes and action output node(s), and information must reach the action head | user | not built |
| How: Qwen writes only the task-level graph and is not told about these nodes; code adds, every step, the 576 DINOv3 patch nodes and one action node, with edges patch → action (all patches), patch → object (the patches under Qwen's box, or under the numbered slot it names), command → action (every command head), and a `readout` edge to the action node from any Qwen node with no path to it (e5-design.md, "System 1's graph") | agent proposal, approved by the user 2026-10-13 ("that makes sense"; recorded late); **partly superseded by the user's routing below** (Qwen is told of the vision and action nodes; no box edges) | not built |
| **No tracker and no Qwen boxes** feed System 1: iterate on the current design without the tracking modules, and revisit only if performance degrades (the $0.9 check on E4's checkpoint without its tracked object was declined) | user, 2026-10-13 | not built (System 1); Qwen is still asked for boxes until the routing below is built |
| The DINOv3 patch nodes are always kept, each with a skip edge to the action node whatever Qwen writes | user, 2026-10-13 | not built |
| **Qwen routes vision:** Qwen is told of one "vision" node (in reality the many patch nodes) and draws edges from it to the nodes it judges related; when the graph is built, every patch node gets an edge to each node Qwen linked the vision node to | user, 2026-10-13 | built: prompt and parsing (`prompts.ROUTING`, `schema.VISION`, the `shows` edge); graph assembly (`graphs/assemble.py`); System 1 model not built |
| **Qwen routes to the action:** Qwen is told of the action node. Every command head ("turn camera", "walk", …) is always linked to it; argument nodes (directions, manners) feed their head, not the action. Qwen may add edges from any other node to the action node as it sees fit | user, 2026-10-13 | built: the `informs` edge; `controls` edges from every command head (`graphs/assemble.py`) |
| The fallback stays beside Qwen's own action edges: code adds a `readout` edge to the action node from any Qwen node with no path to it | user, 2026-10-13 | built (`assemble.py`) |
| An object on a lettered slot also gets edges from that slot's patches, beside Qwen's vision-node edges (the slot pins the exact item) | user, 2026-10-13 | built (`assemble.slot_patches`: the patches a slot overlaps by ≥ 20% of its area) |
| Qwen is no longer asked for boxes (System 1 does not use them; fewer output tokens) | user, 2026-10-13 | built (belief prompt and example; the parser still accepts a box if one is written) |
| Slot letters are available at training and at evaluation: both letter the slots with the same function (`slots.slot_closeup`) from the frame and the menu state (the recordings' `gui_open`; the simulator's menu state), so slot → patch links are built the same way in both | agent's answer to the user's question | built for annotation and rollouts; the evaluation service is not built |

## Evaluation (step 6)

| Decision | Source | Status |
|---|---|---|
| Arm C is evaluated before arms A and B are trained | user, 2026-10-14 ("before running the next arms I want to see actual evaluation performance on arm C") | built (`modal_e5.e5_evaluate`); not run |
| The arms are evaluated in E4's evaluation stage (same tasks, worlds, trial seeds, caps, success checks); only the agent's input changes | AGENTS.md (same harness as the baseline) | built (`stages/evaluate.py`, `evaluation/agent.py`) |
| Evaluation graphs are built by the annotation's and training's own code (images, slots, parsing, rows, `tensors.build`, `step_ticks`) | agent, following "one System 2 service" above | built (`graphs/live.py`); checked equal to training's on 29 stage-2 clips (e5-evaluation.md) |
| Time stops while Qwen answers (the simulators wait), as E4's watch call did | agent proposal (e5-evaluation.md), awaiting the user | built |
| Qwen runs in its own H100 container with the annotation's engine and settings; the coordinator checks both sides hold the same graph code | agent proposal, awaiting the user | built (`modal_e5.system2_tick`) |
| Slots step in lockstep so Qwen answers every slot at a tick in one batch; a new trial waits at most 4 steps for a tick boundary | agent proposal, awaiting the user (scheduling only) | built (`stages/evaluate._Lockstep`) |
| A text seen in training keeps its stored vector; a new one is embedded live, rounded to float16 | agent | built (`text_embedding.TextVectors`) |
| **Reach before acting:** the prompt tells Qwen to make sure it is close enough before hitting or interacting with something, and that a failed attempt means it was too far (after the first smoke run: "attack" on 14 of 15 sheep ticks with the sheep out of reach on a ledge) | user, 2026-10-14 | built in the **choose call only** (`prompts.CHOOSE_REACH`): agent's reading, so the belief and footage calls that wrote the training graphs stay byte-identical (checked on 300 stage-2 rows) and System 1's inputs do not drift; no distances given (no geometry rules for Qwen); the wording, and its sentence that mining takes several seconds (so it does not contradict the history's "mining a block until it breaks"), are the agent's, awaiting review |
| **Get even closer than seems close enough:** the reach guidance tells Qwen to move closer than seems close enough, since being only just within reach is not reliable (after the second smoke run: "attack" on 29 of 30 sheep ticks with the first wording) | user, 2026-10-14 | built (`prompts.CHOOSE_REACH`, choose call only, about the same length); the wording is the agent's, awaiting review |
| **Each trial in its own world:** the 30 trials of a task must not share one world, or a good score may reflect one lucky world. Each trial gets a world seed hashed from the evaluation seed, task and trial index, the same for every policy, so arms stay paired. No extra time: every trial already launches a fresh game. JARVIS-VLA's released evaluator (and E4's) uses one fixed world per task, so results under this protocol are comparable only with others run the same way: E4-min's stored 16/30 (fixed world) is not | user, 2026-10-14 | built (`EvalConfig.vary_worlds`, `stages.evaluate.world_seed`; on by default in `e5_evaluate`, off in the E4 stage's default) |
| **Ablation: no command history.** The choose call can run without its history of earlier choices and the paragraph asking it to carry a longer action through; the history stays the default and is not discarded | user, 2026-10-14 (evaluation-time ablation) | built (`EvalConfig.system2_history_ticks`, `e5_evaluate --history-ticks 0`); smoke run on the third run's worlds |
| **30 s episodes:** the crafting trial nearly made the table, so episodes get 30 s (600 game ticks); success within each task's published cap is still reported from the same trials | user, 2026-10-14 ("increase the amount of time to 30 seconds") | built (`e5_evaluate --max-steps 600`, the harness's `max_steps_override`); agent's reading: the episode's time budget, for every task, not more frames per Qwen call |
| Tasks: sheep, crafting table, zombie (held out), 30 trials each; compared with E4-min on sheep only (its stored 16/30 on the same worlds) | agent proposal (acceptance.md, E5), awaiting the user | default of `e5_evaluate` |

## Open

- **Acceptance criteria for E5** (proposed in `acceptance.md`).

## Agent choices awaiting review

Choices the code makes that the user has not decided. Each shapes the data
or the measure.

- **Sample:** stage 1's 20 clips by event group (`graph_sample.STAGE1_GROUPS`)
  and the 3 rollouts (`STAGE1_SIM`, 24 steps each).
- **Task sentences:** "Kill a sheep.", "Make …" for crafting and smelting.
- **Prompt wording,** including the examples Qwen copies the format from.
- **The line format's wording and checks:** the line layout (`id | type | text | slot X`, `from | type | to`, sections NODES / EDGES / MEMORY), the command call shown its beliefs as lines in that format, and the comparison's tolerances (`stages/format_comparison.py`: graph sizes within 10% either way; routing and slot measures within the difference of two JSON runs, floored at 0.02 for shares and 0.05 for per-tick means; validity and footage tracking at most 0.02 lower).
- **Parsing:** at most 40 nodes per graph (more are cut); custom types of at
  most 3 words; boxes clipped to the image;
  the command call is shown the belief graph without boxes.
- **The labels' command thresholds,** used only to measure: camera turn
  ≥ 15°, slow < 30°, fast ≥ 60°; keys held ≥ half the second; attack ≥ 25%;
  the menu state at the second's first step decides camera or cursor.
- **The tracking measure:** channels camera left/right, camera up/down,
  forward, attack, use, jump, inventory (walking back or sideways, sneak,
  sprint, drop and hotbar are not measured); invalid answers are left out
  of the scores (their count is reported); both directions on one axis
  count as none.
- **The rollout comparison:** per task, on validity, size and node, edge and
  command-head shares; text embeddings and object correctness are left to
  the review sheets. Rollout frames show a tutorial hint and chat lines that
  recordings lack.
- **Rollouts' menu state** from the slot detector (≥ 30 slots), and the
  detector's own settings (`graphs/slots.py`: minimum 9 slots, GUI scales,
  border thresholds).
- **Slot letters** (`graphs/slots.py`): the menu's hotbar row found as 9
  columns one slot apart among the 4 bottom rows (else no slot is lettered
  as the hotbar); other menu slots J, K, … in reading order; the HUD
  hotbar's GUI scale measured from its outline on the frame's bottom row
  (kept from earlier ticks where not found, 1 at a clip's start); close-ups
  at least 54 px per slot. Known gaps: menus at a GUI scale below 1 (1 of
  20 stage-1 clips) are not detected, so those ticks get the hotbar's
  close-up. Fixed 2026-10-13 (the agent's suggestion, the user's go-ahead):
  false slots on dark areas framed in light (the player preview, tooltips)
  are rejected by the line just outside a slot's dark sides; inventory
  slots whose border a stack count or the cursor hides are filled in from
  the inventory's grid (3 rows of 9, the hotbar 4 GUI pixels lower). On
  stage 1's 177 menu frames: 124 false slots removed (one real armour slot
  lost in 2 frames), 254 hidden slots added. The large 26-pixel result
  slot (crafting table, furnace, villager trades) is detected too (the
  user saw it unlettered): found in 77 of the sample's menu frames; missed
  where the cursor and an item tooltip cover it (10 frames).
- **Routing** (`schema.py`, `prompts.ROUTING`, `graphs/assemble.py`): the
  routing paragraph's wording; edge type names `shows` (vision → node) and
  `informs` (node → action), and `reads`, `slot`, `controls`, `readout` for
  code's edges; routing is asked for in the belief call only (the command
  call sees the routed beliefs); any edge into "vision" or out of "action"
  is reversed whatever its type, and one between them dropped; a command
  head's action edge is always `controls`, whatever Qwen wrote; one action
  edge per node (Qwen's first type wins); a slot's patches are those it
  overlaps by ≥ 20% of its area.
- **Stage 2's sample and gate:** the group counts (`STAGE2_GROUPS`, stage
  1's mix 20 times larger), the 12 rollouts (`STAGE2_SIM`), and the pass
  levels (`graph_gate.STAGE2_LEVELS`: belief valid ≥ 0.95, footage valid
  ≥ 0.98, each action channel ≥ 0.85, recorded directions lost ≤ 8%,
  belief edges lost ≤ 2%, footage links lost ≤ 15%, vision edges on ≥ 90%
  of ticks). Mobs given a slot are tracked, not gated (user).
- **Windows** (`data/vpt_windows`): ids `7xx-w30-<episode>` (the source
  clip's episode index); video re-encoded with libx264 CRF 18 (as
  GameWAM); a window shorter than 600 frames where the segment starts
  sooner; GameWAM's event-key list and VPT's cursor sprite vendored with
  their sources and licences (Apache-2.0, MIT).
- **The window stage's choices** (`configs/windows.py`,
  `stages/window_select.py`, `stages/windows.py`, `modal_app.py`): the
  families and counts (sheep 40, crafting table 40, tool chain 100: wooden,
  stone, iron and diamond pickaxes and the furnace; smelting 60: iron and
  gold ingots, charcoal, glass, stone, cooked beef, porkchop, mutton and
  chicken; long mining 60: obsidian, diamond, iron and gold ore); seed 0
  (one generator per group and side); each group's count shared between
  training and validation in proportion to its eligible clips; only events
  at raw frame ≥ 591 (a full 600-frame window is possible); one window per
  raw segment, claimed wave by wave in config order; failed clips replaced by
  the next in order; 8 windows cut at once on 4 cores, a 3 h timeout; the
  checks before packing (`windows.gate`: at least 90% of the windows asked
  for, at least one validation window, at most 2% of attempts not
  reproducing GameWAM's clip, median length at least 540 frames); the
  windows' pack and extraction settings (16 packs, DINOv3 on 2 A100 shards).
- **System 1's arms** (`qwen_fusion.py`, 2026-10-14): a Qwen node starts as projected text vector + projected type vector + a belief/command embedding; edge-type words embedded as edge features, plus the screen offset on edges leaving a patch; patches are sources only; one action node from the router's summary; arm A attends over action, Qwen's nodes and all 576 patches with no edges; arm B is `TransformerConv` per relation; arm C averages `W (h_source + edge)` per relation; 2 graph layers, width and heads as E4's; an invalid tick holds the clip's previous graph (none before the first valid one); the task token is index 0 ("no task") for every E5 run.
- **Engine:** per-call token limits (belief 1200, commands 1000, thinking
  +3000); one sampling seed (0) for every request; model length 6144;
  bfloat16.
