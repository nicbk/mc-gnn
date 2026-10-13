# Graph Evidence

Researched: 2026-10-09. Decided: not a decision. This is the evidence the
user's GNN architecture proposals draw on (see
[DESIGN.md](../../high-level-research/DESIGN.md), "Course Context").

Where graph structure might help a Minecraft agent built on frozen
perception and reasoning, what the literature says, and what a fair test
looks like.

## Headline

- **No published Minecraft agent places a learned GNN between a language
  or vision model and a keyboard/mouse policy.** Every Minecraft "graph"
  found so far is symbolic: searched, topologically sorted, or retrieved.
  The project is novel there, and it also has no direct precedent to lean
  on.

- **Closest precedent outside Minecraft (found 2026-10-12):** Compose by
  Focus (robot manipulation, 2025).
  - Grounded SAM segments the task's objects; a VLM labels the relations
    between them; a 2-layer GAT, mean-pooled, conditions a diffusion
    policy. The graph is rebuilt for each observation.
  - Its ablations compare against concatenated node features without a
    GNN, but **not against a transformer** over the same nodes.
  - So "a VLM-built graph, encoded by a GNN, conditioning a policy" is not
    new in general; it is new in Minecraft.
- **ROCKET-1 and ROCKET-2 condition on a single target mask, with no
  graph.**
  - ROCKET-1 trains on masks relabelled backward with SAM-2 from the
    interaction event, and at test time uses Molmo points tracked by SAM-2.
  - ROCKET-2 freezes a DINO ViT-B. It fuses the goal mask by channel
    concatenation, then runs full self-attention over the observation and
    goal tokens. Its goals come from a user, not a VLM.

## Placements, Strongest Evidence First

1. **A GNN over a crafting or subgoal dependency graph**, choosing the next
   subgoal and feeding the policy. The nodes are items, recipes or
   subgoals, with features from the language model or the inventory.
   - Plan4MC's skill graph beat LLM-only planning (Mine-Ores 0.267 vs
     0.030).
   - Removing Optimus-1's knowledge graph costs about 20%.
   - ADAM learns Minecraft's causal graph.
   - Wu et al. (NeurIPS'24) show GNN selection over task graphs beating
     LLM planning, more so on larger graphs.
   - Sohn et al. show subtask-graph encoders generalising zero-shot.
   - Fits the benchmark's crafting and smelting tasks. Recipes are
     dependency graphs, and subgoal order matters across the inventory
     steps.
2. **A memory graph across time** (topological, episodic, or place-event),
   for horizons longer than the policy's context.
   - Support: Neural Topological SLAM (over 50% relative gain), Visual
     Graph Memory, and AriGraph.
   - Counter-evidence: the Scene Memory Transformer, where flat attention
     memory beat recurrent memory. Compare against attention over the same
     memory.
3. **Graph message passing in an action-conditioned latent predictor or
   world model.**
   - C-SWM: replacing the GNN with a per-object MLP drops 10-step accuracy
     from 99.9 to 86–90, with no difference at one step. Structure helps
     multi-step rollouts.
4. **Entity or scene-graph reasoning, or attention masked by a graph**
   (Body Transformer style).
   - Body Transformer is the cleanest result where structure beat plain
     attention on the *same tokens*.
   - Relational deep RL shows large generalisation gains on Box-World.
5. **Weakest: a GNN over raw patch tokens within a frame.** A transformer
   already is message passing over the complete graph of those tokens.

## Fair Comparison

- **What a GNN must beat:**
  - a parameter-matched transformer over the same nodes and features;
  - a graph-masked-attention variant;
  - an equally tuned MLP or pooling head.
- **Ablations that test the structure itself:** remove or randomise edges,
  and keep the node features.
- **Equal tuning budgets for every variant.** Tuned simple baselines close
  much of the gap reported in graph-learning benchmarks.
- **Report seeds and spread** per [../benchmarks/task-suite.md](../benchmarks/task-suite.md).

## PyG Notes

- **Version:** PyG 2.8.0 (June 2026) supports PyTorch 2.9–2.12.
  `torch-cluster` is deprecated; `knn_graph` and `radius_graph` need
  `pyg-lib`.
- **Graphs rebuilt every step:** plain `Data` or `HeteroData` with
  `Batch.from_data_list` (block-diagonal batching, no padding) fits better
  than PyG's temporal APIs, which target event streams.
- **`torch.compile`** works with `MessagePassing`. Use `dynamic=True` for
  variable-size graphs.
- **LLM tooling:** `GRetriever` (2.6) and the `torch_geometric.llm` module
  (2.7) are precedents for GNN-to-LLM routing.

## Sources

- [Plan4MC](https://arxiv.org/html/2303.16563v2),
  [Optimus-1](https://arxiv.org/html/2408.03615v2),
  [ADAM](https://arxiv.org/abs/2410.22194),
  [Wu et al. 2024](https://arxiv.org/abs/2405.19119),
  [Sohn et al. 2018](https://arxiv.org/abs/1807.07665),
  [Goal-Oriented Graphs](https://arxiv.org/abs/2505.18607) — dependency
  and subgoal graphs.
- [Neural Topological SLAM](https://arxiv.org/abs/2005.12256),
  [Visual Graph Memory](https://openaccess.thecvf.com/content/ICCV2021/html/Kwon_Visual_Graph_Memory_With_Unsupervised_Representation_for_Visual_Navigation_ICCV_2021_paper.html),
  [AriGraph](https://arxiv.org/abs/2407.04363),
  [Ravichandran et al.](https://arxiv.org/abs/2108.01176),
  [Scene Memory Transformer](https://arxiv.org/abs/1903.03878) — memory
  graphs, and the counter-evidence.
- [C-SWM](https://arxiv.org/abs/1911.12247),
  [Graph networks as physics engines](https://arxiv.org/abs/1806.01242) —
  graph-structured world models.
- [Compose by Focus](https://arxiv.org/abs/2509.16053),
  [ROCKET-1](https://arxiv.org/html/2410.17856),
  [ROCKET-2](https://arxiv.org/html/2503.02505) — VLM-built scene graphs
  with a GNN for a policy; single-mask conditioning in Minecraft.
- [Body Transformer](https://arxiv.org/abs/2408.06316),
  [Relational deep RL](https://arxiv.org/abs/1806.01830),
  [AMORPHEUS](https://arxiv.org/abs/2010.01856),
  [MetaMorph](https://arxiv.org/abs/2203.11931),
  [Transformers as GNNs](https://arxiv.org/abs/2506.22084) — structure
  versus attention.
- [Tönshoff et al.](https://arxiv.org/abs/2309.00367),
  [Luo et al.](https://arxiv.org/abs/2406.08993) — tuned baselines.
- [PyG 2.8.0 release](https://github.com/pyg-team/pytorch_geometric/releases/tag/2.8.0),
  [PyG compile guide](https://pytorch-geometric.readthedocs.io/en/latest/advanced/compile.html),
  [PyG batching](https://pytorch-geometric.readthedocs.io/en/latest/advanced/batching.html) —
  library notes.
