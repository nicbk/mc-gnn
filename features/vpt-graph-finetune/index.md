# VPT Fine-Tuned on Graph-Conditioned Data (Direction, 2026-11-04)

**Kind:** experiment programme. **Status:** direction set by the user;
**nothing designed in detail, built or launched.** To be reviewed critically
with the user after a context compaction (user, 2026-11-04).

The evidence it builds on: [lessons.md](./lessons.md) (experiments 1–7);
prior VPT conditioning results: [prior-work.md](./prior-work.md); where longer,
more diverse data can come from: [data-sources.md](./data-sources.md).

## Goal (the user's words, 2026-11-04)

A highly sample-efficient way for System 1 to learn three behaviours jointly
— **chasing and attacking a specific mob** (not other mobs in frame), **mining**,
and **crafting** — where System 2 specifies an objective as a graph that System
1 follows, and where **the graph's structure is what makes learning efficient**:
a permutation-invariant graph learning module must give gains that neither a
plain transformer over the graph's nodes and edge tokens, nor a sequence
transformer over a JSON form of the graph (nodes in random order), can match.
The course requires PyG and a real graph-ML method (`high-level-research/course-requirements.md`).

## Decisions (user, 2026-11-04)

| Decision | Status |
|---|---|
| System 1 is the pretrained VPT model, fine-tuned with a head that is conditioned on graph-derived data | not built |
| Training graphs are generated in bulk by the local, self-hosted Qwen (cheap at large batch) | not built |
| Evaluation calls a cloud model (Fireworks AI) for System 2, **even though it is a different model** from the one that wrote the training graphs: accepted as approximate for time and money | not built; model not chosen |
| Fine-tuning data must cover crafting, mining, and chasing and attacking a specific mob over longer than the final kill, and teach not attacking other mobs in frame | not built |
| The graph must be informative and well structured for each task; it must **not artificially split** information so that set functions do badly (merging attributes into their node, as experiment 3 did, is valid and the baselines get it too); it must be a format that **truly needs** learned structure | not designed |
| Baselines the structured module must beat: a plain transformer over nodes and edge tokens (experiment 2's kind), and a sequence transformer over the graph as JSON with nodes in random order (experiment 4's kind, shuffled) | not built |
| The first check of VPT on its own is about motor competence (walking, turning, chasing), not task success: task-conditioned fine-tuning is what gives task competence | not run (about $1) |
| Money is very limited | — |
| **(Review, 2026-11-04)** VPT is **frozen** and an **adapter** is trained | not built; the adapter's form not chosen |
| The prior approaches (e.g. STEVE-1's or ROCKET's conditioning) are re-run on **the same limited training data**, so the comparison is at equal data size | not built; which ones not chosen |
| The 4.8 s kill clips (ending at the kill) are poor signal: the data must be **highly diverse**, even if small, for all three tasks | not built ([data-sources.md](./data-sources.md)) |
| All three tasks are evaluated: chasing and attacking a specific mob, mining, crafting | not built (the harness has `craft_item:crafting_table`, `kill_entity:sheep`, `kill_entity:zombie` only) |
| The first baseline is VPT itself on the chosen evaluations | not run |
| VPT's 128×128 input is acceptable if VPT crafts competently at it (the user's earlier objection, 2026-10-12, set aside on condition) | condition checked: VPT crafts through the GUI at 128×128 ([prior-work.md](./prior-work.md)); competence numbers there come from 420 h+ of full fine-tuning |
| The arms, proposed by the user: (1) set function, GPS with no positional encoding and no conv, over the graph's tokens; (2) TokenGT; (3) TransformerConv; (4) GraphGPS with positional encoding and a local conv; (5) the VLM writes a text summary of the task and beliefs, embedded, and the policy trains over its contextualised token embeddings | not built; the agent's queries on (2) and (5) are in "Not decided" |

## The agent's analysis, awaiting the user's review

1. **Where structure can matter.** From finding 3 of lessons.md: only when the
   graph contains two or more same-kind nodes that differ only by what they
   connect to, and that difference changes the right action. Candidates:
   - **crafting:** which ingredient goes in which slot of the recipe pattern
     (planks in slots 1, 2, 3 and sticks in 5, 8 for a wooden pickaxe); a bag
     of {planks, stick, slot 1, …} is ambiguous;
   - **several mobs or blocks in view:** which location, state or target edge
     belongs to which entity ("kill the sheep" with pigs nearby).
   - On single-target kill and mine tasks the agent predicts a tie between
     structured and set encoders, with VPT or without.
2. **A strong JSON baseline may already encode structure.** A JSON list of
   `[source, edge, target]` triples (experiment 4) carries connectivity inside
   each token; a sequence model over shuffled triples can still bind "planks →
   slot 1". The format that "truly needs" a graph module is an open design
   question: what can a GNN express that a transformer over shuffled triples
   cannot, for these tasks? To be settled before building.
3. **Leakage.** Training graphs must not carry information the evaluation graphs
   cannot (finding 2): no commands written from future footage; beliefs, or
   beliefs plus coarse movement commands, or graph content derived from the
   game's own data (recipes) and from the player's own past.
4. **Data.** Options, none chosen:
   - cut longer windows from the raw recordings (CPU only, about $0.5–1 for a
     few hundred; `stages/windows.py`);
   - hindsight goal relabelling: the player's next interaction (the entity it
     kills, the block it mines, the slots it clicks) labels the steps before it
     (`targets/hindsight.py` labels kills and menu clicks today; mining was
     dropped there because the tracker drifts on identical blocks);
   - a free audit first: per family, how many goal-labelled segments exist, how
     many include approaching or chasing, and how many have another mob in view.
5. **Evaluation cost with a cloud model** (agent's estimate, unmeasured): about
   10M input and 1.2M output tokens per 60-trial evaluation; at an
   aggregator-listed $0.20 per million for Qwen3-VL-8B on Fireworks (not checked
   against Fireworks' own page) about $2.3 of tokens, plus a shorter simulator
   bill: about $3–3.5 against $8.78 today. Bulk annotation stays local: about
   $80 through an API against about $7 self-hosted (earlier projection).
6. **Cheaper evaluation without changing models** (alternatives the agent
   listed): skip Qwen's command call for arms that do not read commands (about
   40% of Qwen's time in experiment 7); more simulators per evaluation for
   larger batches; a cheaper GPU for Qwen.
7. **Prior work to check against (primary sources):** VPT (OpenAI's pretrained
   Minecraft policy, in MineStudio); STEVE-1 (goal-conditioned VPT,
   arXiv 2306.00937); ROCKET-1 (a VLM marks the target with a segmentation mask
   and an interaction type; arXiv 2410.17856; reports a 76% absolute
   improvement over language and latent-goal prompting). The project listed the
   pretrained VPT controller as a fallback
   (`research/model-architecture/pretrained-components.md`).

## Not decided by anyone

- **the claim:** the agent proposed (2026-11-04 review) that no format can
  *require* a GNN (TokenGT, arXiv 2207.02505: node and edge tokens with node
  identifiers are at least as expressive as message-passing GNNs), so the
  testable claim is sample efficiency and generalisation to held-out
  combinations; the user accepted that the JSON form can't force a GNN;
- whether arm (2) is TokenGT proper (node and edge tokens with orthonormal
  node identifiers, permutation-invariant) or a sequence transformer over the
  serialised JSON text in random order (the earlier baseline); they differ;
- whether arm (5)'s summary is written in the same Qwen call as the graph (so
  both carry the same information);
- where the adapter conditions frozen VPT (STEVE-1's input position, Houlsby
  adapters, per-layer cross-attention), and whether the base is raw VPT or
  STEVE-1 (already trained to take a goal vector);
- which VPT checkpoint;
- the graph format for each task;
- the head and the conditioning beyond the adapter position above; VPT is
  frozen (decided);
- the data recipe and its size;
- the cloud model for evaluation;
- the tasks and worlds of the evaluation (single-target and distractor worlds;
  which crafting recipes);
- the confirmatory comparison and its test, written before running.

## Free checks available before any money

1. Count exact input tokens per Qwen call from the logged prompts and images
   (turns item 5's estimate into a number).
2. The data audit of item 4.
3. Count how often stored graphs contain the ambiguity of item 1.
4. Build the encoders on the swap test (`tests/test_fabrics.py`): RWSE
   concatenation, triple tokens, message passing; show which distinguish the
   swapped graphs.
