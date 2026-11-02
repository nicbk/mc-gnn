# System 2 Grounded Graph

**Kind:** experiment programme (five linked experiments, E0–E4, in one unit
so they can run back to back on 2026-10-12; see "Scope").

**Question:** does a graph built from grounded task targets help the
behavioural-cloning policy aim? Targets are written by a slow reasoner
(System 2, Qwen3.5) and tracked between its calls. The policy (System 1)
reads them through a GNN. Does that structure beat full attention over the
same information?

**Why:**
- The gate's policy cannot aim: on sheep its camera error (2.23°) barely
  beats never moving (2.28°), and the menu cursor random-walks.
- ROCKET-1/2 show that a target mask makes a Minecraft policy far more
  competent, but they fuse it without a graph and condition on one object.
- Compose by Focus feeds a VLM-built graph through a GNN, but never compares
  it against a transformer.
- See research/model-architecture/graph-evidence.md and the discussion log
  in ../feasibility-gate/status.md (2026-10-12).

**Design in one paragraph:**
- **System 1 trains without Qwen,** on hindsight targets:
  - for kill and mine clips, the object at the screen centre at the last
    attack before the event, tracked backward;
  - for crafting and smelting clips, the next three cursor clicks.
- **Targets are refreshed every 5 steps (1 s),** as System 2 will refresh
  them, and tracked in between by a DINOv3 patch-feature tracker. The same
  tracker runs at evaluation, so only the source of the point differs.
- **An off-screen target keeps a bearing,** dead-reckoned from the camera
  moves since it was last seen.
- **A PyG heterogeneous graph sits after the existing dense router.** Its
  nodes are the patch outputs, task, targets and action, and its edges are
  typed. The arms differ only in how the target mask enters.

**Scope:**
- **E0:** the targets stage and tracker, checked against SAM 2.
- **E1:** offline comparison of how the target enters (B0, A, C, C-full,
  C-rand) at two data sizes.
- **E2:** Qwen3.5 pointing probe.
- **E3:** online, System 1 with Qwen as System 2.
- **E4:** the full text graph with memory (conditional on E3). Design,
  user decisions, critique and open questions: [e4-design.md](./e4-design.md).
- **E5:** Qwen-written task graphs as System 1's input, with no task token;
  fully connected vs graph transformer vs GCN over Qwen's edges. Design and
  the user's decisions: [e5-design.md](./e5-design.md). **The decided design,
  one row per decision with where it is built: [e5-spec.md](./e5-spec.md)**
  (start there). What comes next, in order: [e5-plan.md](./e5-plan.md).
  **Results so far** (arms A and B, structure tests 1 and 2; runs, tables,
  videos and how each is made): [e5-results/](./e5-results/index.md).
