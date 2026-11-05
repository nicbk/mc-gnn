# Analysis Behind the VPT + Graph Design (2026-11-04)

The discussion and history behind [index.md](./index.md), the canonical
design. Items here are the agent's analysis; what the user decided is in
index.md, not here.

## First analysis (before the review, 2026-11-04)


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


## The review (2026-11-04 to 2026-11-05)

- **No format can require a GNN.** TokenGT (arXiv 2207.02505) proves node and
  edge tokens with node identifiers are at least as expressive as
  message-passing GNNs, so a sequence model over JSON with ids can in
  principle compute what a GNN can. The testable claim is therefore sample
  efficiency and generalisation to held-out combinations. The user accepted
  that the JSON form cannot force a GNN.
- **Where structure can win:** with attributes merged into their nodes, a set
  model reads single-target chase and mine graphs fully (a tie is expected);
  what merging cannot flatten is multi-hop dependency (recipe chains against
  the inventory). If System 2 resolves the answer itself, the graph collapses
  to one merged node and structure has nothing to do.
- **Frozen VPT was never trained to take a goal**: STEVE-1 got goal-following
  by training every parameter on about 750 h. Hence LoRA (the user's proposal)
  so VPT can learn to respond to the injected vector.
- **The risks, and the mitigations the user accepted (2026-11-05):**
  1. *VPT ignores the graph* (in kill clips "attack the nearest mob" fits the
     data): training windows where vision alone does not give the answer;
     goal dropout and classifier-free guidance; zero-initialised injection and
     LoRA; the counterfactual-goal test as a gate.
  2. *One vector per step cannot point at "which sheep"*: screen location as
     an entity node's attribute; per-layer cross-attention only if the gate
     fails; a ROCKET-style mask last (it breaks ResNet caching).
  3. *Overfitting 15 h, weak generalisation* (PGT found LoRA, BitFit, VeRA
     and full fine-tuning generalise worse than tuning the goal input alone,
     on frozen STEVE-1 and GROOT): small rank, attention only; held-out
     combinations; a goal-input-only ablation on the best arm.
  4. *Evaluation-model graphs differ from training graphs*: closed
     vocabulary; graph noise in training; a cloud-vs-local agreement check.
  5. *Movement gets worse* (experiment 7): movement metrics against VPT alone,
     offline then online.

## Is terrain route planning well motivated by graphs? (2026-11-05)

The agent's critical assessment, written before the probe ran, then the probe's
answer ([route-probe.md](./route-probe.md)).

**Before running.**

- *Real:* shortest-path planning over perceived costs is a graph algorithm;
  message passing with minimum aggregation mirrors Bellman-Ford, the setting
  where learned graph models are known to need fewer samples and to carry to
  larger graphs (Xu et al. 2020; Veličković et al. 2020); a classical planner
  cannot run without the move costs.
- *Weak:* on a flat 2-D grid a graph network is a convolution, and the
  standard grid planner (a value-iteration network) would likely tie; so the
  terrain must be multi-level (bridges over water, cliffs that can be dropped
  but not climbed), and the grid VIN is a required baseline.
- *Honest caveat:* the task is one chosen to give the graph a job. It is a real
  Minecraft problem (agents get stuck on detours) but not one of the user's
  three tasks.

**After the probe (synthetic worlds, synthetic noise; seeds 1–3).**

- The planners that pass information along the moves beat a transformer over
  the same nodes and a grid VIN by 0.4–0.6 in success at the training width,
  **with or without perception noise**, and from as few as 50 training worlds.
  This is the clearest structure-versus-no-structure gap the project has.
- Only planners shaped like the algorithm (`bellman`: a GNN of learned move
  costs, then Bellman-Ford rounds, trained end to end; or learned costs then
  Dijkstra) hold on maps 1.7–2.7× wider; a generic message-passing network,
  best at the training width, collapses on wider maps.
- End-to-end `bellman` beats learned costs + Dijkstra by about 0.1 at the
  smaller widths under noise and needs no move-cost labels; with perfect
  perception the classical algorithm wins. So the case for *learning* the
  planning step, rather than only the costs, is modest; the case for the
  *graph* is strong.
- Untested: a transformer given as many rounds as the graph arms (the first
  looped version did not train; a pre-norm version is being rerun).

**Adjusted design (the agent's proposal, not decided).**

- The planner is `bellman`-shaped: a graph network predicts each move's cost
  from what is perceived around it, and minimum-aggregation message passing
  (Bellman-Ford rounds, PyG `MessagePassing` with `aggr="min"`) turns the costs
  into the next waypoint; trained end to end from trip costs (in the real
  system: how long VPT actually took), so no per-move cost labels are needed.
- Baselines in the course comparison: transformer over the same place tokens,
  grid VIN, learned costs + Dijkstra, generic GNN; test on wider maps than
  training.
- What still decides whether the real system works, in order: (1) can VPT
  follow waypoints at all (the A* waypoint gate in the simulator, with true
  voxels); (2) can the place graph be built from VPT's features with
  perception errors no worse than the probe's.
