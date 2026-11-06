# Graph-Mined Contrastive Training of a Memory Policy (Design, 2026-11-05)

**Kind:** experiment design. **Status:** stage A built and run (2026-11-06): no difference between the arms, both near zero ([results-stage-a.md](./results-stage-a.md)). Recorded before a
context compaction at the user's request (2026-11-05): "we need to record
down all the little details in everything I said, because there is a lot of
important details necessary for this to potentially work: if you assume
things I didn't say or hallucinate then this could fail."

**How to read this file.** Section 2 is the user's own design, as stated,
with quotes where the wording matters. Section 3 is what the agent proposed;
nothing there is decided unless section 2 says the user took it up. Section
4 lists what nobody has decided. When in doubt, section 2 and the user's
words win. Do not fill a gap from section 3 or from assumption: ask.

Context: this follows the user's "going back to experiments 1-7, let's make
the graphs work" (2026-11-05), after the situation-graph test found no graph
advantage ([../vpt-graph-finetune/situation-graph.md](../vpt-graph-finetune/situation-graph.md))
and the route-planning offshoot was scratched
([../vpt-graph-finetune/route-probe.md](../vpt-graph-finetune/route-probe.md)).
The evidence from experiments 1–7 is in
[../vpt-graph-finetune/lessons.md](../vpt-graph-finetune/lessons.md).

## 1. The idea in one paragraph (the user's)

Build a graph over the **training data**: one node per training frame, linked
in time within each episode and through hub nodes to clusters of similar
looks, similar actions and similar goals. Learn a graph embedding in which a
frame is close to frames that **look alike but serve a different function in
their trajectory**. Then train a task-conditioned policy with memory by
sampling those informative pairs, training on the subsequences leading to
each, and contrasting their memory states, instead of training uniformly over
the data (the baseline). The aim: learn more from each sample, so the policy
is trained more efficiently and performs better.

## 2. The user's decisions

### 2.1 Instances and the graph

| # | Decision (user) |
|---|---|
| U1 | **Precompute the DINO embeddings** over the training set, so the modelling over embeddings never recomputes them. (Fact: DINOv3 features are already cached, at 5 Hz decision steps; see 5.1.) |
| U2 | An **instance** is (DINO embeddings, actions, goal text embedding) for a single training frame (revised by the user 2026-11-05, second round: "instance now also composes of the goal as well"; first version was the pair (DINO embeddings, actions)). |
| U3 | **Probabilistically cluster over the DINO embeddings**, forming clusters of instances whose DINO embeddings are "highly similar beyond some threshold value". |
| U4 | **Separately, probabilistically cluster over the actions**, forming clusters of instances whose action embeddings are highly similar beyond some threshold value. |
| U5 | **Also cluster over the goal text embeddings** (the user's addition), so the graph also carries "superficial task similarity, but where individual instances along subsequences may also have a component of the trajectories up to that point still being informatively different". |
| U6 | **Temporal edges:** within a single episode, each instance is linked to its adjacent time step, forming a sequence. |
| U7 | **Hub nodes, not cliques:** "for each cluster we add a virtual/hub node that we label as being a non-instance node", connected to every member, so every two members are at most 2 hops apart. (Replaces the user's first wording, "each cluster ... forms a clique".) Applies to the DINO, action and goal-text clusters. |

### 2.2 The trajectory encoder (frozen before the graph embedding is learned)

| # | Decision (user) |
|---|---|
| U8 | An attention-based model over a sequence of instances from an episode, trained over all training episodes. "This is not meant to be used for a policy nor can we expect it to be performant": its purpose is, "given a sufficiently sized information bottleneck", to "capture some notion of trajectory similarity from the data". |
| U9 | **Its structure** (the user's revision, replacing attention over all previous inputs, which is "too many features given 20 Hz data"): at time step t it **outputs a memory embedding**; it **attends over every previous memory embedding at e.g. quarter-second intervals from the past five seconds, and the current full input features**; from these it generates the current memory embedding and its predictions. |
| U10 | **Its targets** (the user's final version): it generates **one current memory embedding**; it generates **the next five actions** (the user: "Ok let's predict up to t + 5"); and it predicts **the DINO embedding 3 seconds ahead**. The user's earlier "five action outputs at three seconds into the future" was **replaced** by the DINO embedding 3 s ahead ("instead of predicting actions 3 seconds ahead, let's just predict the dino embedding 3 seconds ahead, yes"). Purpose of the 3 s target: "this forces the model to try and learn some longer-term reasoning into the current memory". |
| U11 | After training it is **frozen** and run over all subsequences of the episodes, giving each instance a **trajectory embedding** (its memory embedding at that instance). |

### 2.3 The graph node embedding (the graph-learning part)

| # | Decision (user) |
|---|---|
| U12 | **node2vec-style random walks**, with p and q "to balance breadth search with depth search", starting from "a sane value". Random walks are the tractable approximation of "more complete" graph statistics on a graph this large. |
| U13 | **A learned encoder, not a table:** "we won't be able to do a separate embedding for every node in the graph. Instead, we will want to learn some model for the encoder jointly as well — this model takes in the graph node and outputs the graph node embedding". It shares parameters, so it "learn[s] more global information as well across different node neighborhoods". The user's motivation: over the large graph, a learned embedding gives "a more general, learned notion of similarity in graph & dissimilarity in trajectory embeddings that is more nuanced than simply collecting one or a few random walks then taking the most dissimilar trajectory embeddings". |
| U14 | **A unified space** that represents the joint objective ("the point of having a unified space is to represent this joint objective"). The user proceeded with the agent's **query/key form** of it (A9): two normalised vectors per node, scored by cosine similarity. |
| U15 | **Node input features: both sources of information.** The superficial features (look, action, goal) **and the memory embedding for the subsequence up to that node** from the frozen trajectory encoder: "It seems we need both sources of info as input to have the full modeling capacity ... the information for what distinguishes a trajectory and also what distinguishes individual nodes, altogether used as the input features". Reason: otherwise two superficially near-identical nodes with different trajectories cannot be told apart. |
| U16 | **The objective** (the user's final version, refining the original "the node embedding is most similar to the node along the random walk whose trajectory embedding is most dissimilar to the trajectory embedding of the origin node, and ... most dissimilar to the node ... along the random walk whose trajectory embedding is most similar"): **positives are (same look, different function)** pairs, pulled together; **negatives are (same look, same function)** pairs, pushed apart, "low cosine similarity, ensuring we measure on normalized query/key vectors to prevent pathological behavior from just modifying lengths of the vectors". The user: "this ensures that only (same look, different function) or (different look, same function) or (different look, different function) pairs can potentially be mapped close together, where the positive pairs are specifically (same look, different function)." ("Look" is closeness in the graph, via the walks; "function" is trajectory-embedding similarity.) |

### 2.4 Sampling for policy training

| # | Decision (user) |
|---|---|
| U17 | **Origins:** after the graph node embeddings are learned, sample a set of origin nodes with high distance between them, "to ensure we cover a high diversity of the training data's 'functional differences'", e.g. **K-means with K origins, taking the K medoids** in the graph node embedding space. |
| U18 | **Partners:** for each origin, sample a set of the **nearest points in the graph node embedding space**, to learn from in the policy, with a contrastive loss with the origin. |
| U19 | **Biased toward informative instances:** "our sampling process could in principle repeat training over highly informative pairs of subsequences instead of just uniformly training over the whole training set, which the baseline would do." (The user stated informative-pair sampling only; mixing in uniform samples is the agent's A2, **not** decided.) |

### 2.5 The policy and its training

| # | Decision (user) |
|---|---|
| U20 | **Task-conditioned:** the policy also takes the **text embedding of the task** as input. |
| U21 | **Memory:** the model outputs the policy (actions) and **updates an embedding vector representing memory**, which it uses as input for the next action. Its memory mechanism (the user's suggestion): **the previous five ticks of generated memory embeddings** ("short-term motor memory") and **the previous five seconds of quarter-second memory embeddings** ("longer-term memory"), from which it predicts both the current output memory and the current actions. |
| U22 | **Baseline:** "we train the model regularly" (uniformly over the training set). |
| U23 | **Experiment:** leverage the instance similarity / dissimilarity information to "more efficiently learn to extract more useful info from the sample to thus achieve better performance". |
| U24 | **Sequence training, memory kept consistent** ("RL style", though supervised): "we can't just train on isolated instances — ... each training episode has both a conditioned goal and also is made up of a well defined sequence of instances that make up the underlying MDP state, which the policy indeed models using a memory embedding and thus the memory must be consistent." Given the origin node and a neighbouring node, "update with supervised loss over the trajectory subsequence up to each of the two nodes, importantly making sure that we use the updated memory embedding over each next node in the subsequence when computing loss and updating gradients." |
| U25 | **The contrastive loss is on the memory:** at the two sampled nodes, "we specifically perform the contrastive update to push memory embeddings apart only between the two full subsequences (end of both subsequences)". |
| U26 | **Non-uniform feedback over a subsequence:** "weighting signal closer to the end of the subsequence greater than signal from earlier in the subsequence". The user's stated reason: actions in the underlying MDP have no immediate reward, only an ultimate sparse one. (The agent's different reason, memory warm-up, is A11.) |
| U27 | **Open question raised by the user:** whether there is "a gain here in the order in which gradient updates are performed by simply learning over a sequence of episode subsequences that have this high contrast". (The agent's answer is A12; not decided.) |

### 2.6 Data

| # | Decision (user) |
|---|---|
| U28 | **The data problem must be addressed:** "4.8s clips of just hitting things is all that the model will learn." How is not decided (section 4). |

### 2.8 Second round (user, 2026-11-05, after the compaction)

| # | Decision (user) |
|---|---|
| U29 | **Clustering is HDBSCAN-soft**, "thresholding similarity at some high value like 0.95". (The agent reads the threshold as a soft-membership probability ≥ 0.95 for joining a hub; **interpretation, to confirm**.) |
| U30 | **Starting cluster counts:** "perhaps 64 or 128 for vision, maybe 32 for actions, 32 for goals"; the agent chooses a sane starting value. (HDBSCAN has no K parameter; how the counts are reached is open, section 4.) |
| U31 | **Walks biased to breadth: high p and q.** The user's reason: similarity is built pairwise, so a few hops depth-wise "could just be an instance that is trivially highly different"; biasing toward breadth "can help stay within a truly similar neighborhood (with respect to instance similarity)". |
| U32 | **The action embedding:** "we use the best option" (the agent's choice; section 4). |
| U33 | **Hub nodes carry no feature:** "a separate type of node altogether that just links together nodes of other instances; in a random walk, we ignore the hub node when comparing node features." |
| U34 | **A10 resolved with the agent's earlier fix:** random nodes from outside the walk as extra negatives. |
| U35 | **Adapt to 5 Hz** (A13): long-term memory every 0.2 s over the past 5 s (25 memories); the "five ticks" short-term memory becomes the previous 5 steps (1 s), inside those 25; "t+5" is the next 5 steps; "3 s ahead" is 15 steps; actions still predicted per tick. |
| U36 | **The trajectory encoder is conditioned on the task text embedding** (replacing A16's same-task-family neighbours). |
| U37 | **Data: high quality and diversity**, "as long as we have or can generate the goal. (this is a simple goal label, it doesn't need to be some complicated labeling)". A14's 60 s windows from the raw recordings accepted. (Fact: the cutter records every event in a window with its frame, so each frame's goal can be its window's next event.) |
| U38 | **The policy's vision path:** keep the patch inputs with **grid-style edge information between patches** ("no need to take away this information now"), and no single action-node bottleneck: "a much simpler single transformer mapping from vision inputs and memory embeddings to an output action classifier". |
| U39 | **Judge by the policy's end-goal metrics.** Next-action accuracy is "not a good metric, recall from our earlier experiments. These statistics are not good and misleading." The user also prefers end-goal metrics over the trajectory-embedding check (A15). |
| U40 | **The memory contrastive loss's form (U25) and the weighting curve (U26) are the agent's choice**, with the user's condition on U26: "we do need good loss signal across the subsequence, regardless." |
| U41 | **Encoder bottleneck width:** the agent chooses a sane value. |
| U42 | **A4's question (user):** "are we doing GraphSAGE style message passing to construct the input features or to execute the actual graph node feature learning? Because I thought the graph node feature learning was done node2vec style?" (Answered in chat; the choice is open, section 4.) |

### 2.9 Third round (user, 2026-11-05): decisions and authorisation

| # | Decision (user) |
|---|---|
| U43 | **A4: option (a).** The node encoder is an MLP of the node's own inputs (look, action, goal, memory embedding); the graph enters through the walk-mined pairs only. No message passing. |
| U44 | **p and q on the instance level** (the agent's fix, agreed): a hop instance → hub → instance counts as one step, so two instances sharing a hub are at distance 1 for the node2vec bias; then high p and q keep walks among instances sharing a hub with the previous one. Starting values p = q = 4 (agent). |
| U45 | **HDBSCAN-soft counts and threshold:** the user's numbers (128 / 32 / 32) "were just guesses". Not every frame needs a cluster, "as long as there is a path across clusters where a random walk has significant probability of reaching". Lower the 0.95 threshold "only if well motivated". |
| U46 | **Evaluation tasks: crafting table, kill sheep, mining.** Kill zombie is dropped: "the policy can trivially learn to just keep attacking, do slight tracking and otherwise wait for the zombie to come up." |
| U47 | **Stage A authorised** (arm 1 uniform vs arm 4 the full pipeline, 3 seeds each), to run autonomously on the user's and the teammate's Modal workspaces, under the agent's quoted cap of **$30**. The agent's remaining round-two recommendations (9×16 pooled patch grid, the 88-number action embedding, bottleneck 64, the U25 hinge and U26 ramp) stand as quoted, since the user authorised the run on them. |

### 2.10 Agent decisions made during the autonomous run (to confirm)

| # | Decision |
|---|---|
| U48 | **(agent, 2026-11-05, while the user was away; to confirm)** The 0.95 threshold (U29) is applied to HDBSCAN's soft membership **given that the point is in some cluster** (each membership vector divided by its sum), and only to points HDBSCAN does not call noise. Evidence: HDBSCAN's raw membership vectors do not sum to 1 (the remainder is the chance of being noise) and spread over every cluster; on 6 perfectly separated synthetic clusters only 8% of points reached 0.95 raw (99% after normalising), and in the GPU shakeout 91% of instances were in no hub and 2% of walks reached a second look cluster, failing U45's own criterion. The threshold itself is not lowered. Goal texts: clustered directly (they are few); each goal HDBSCAN calls noise is its own hub. |
| U49 | **(agent)** Each instance is a partner at most twice (greedy over each origin's top 64 by q·k): the first shakeout's pairs used only 350 distinct partners in 31,456 pairs (inner-product "hubness"), against U17's aim of covering diverse functional differences. |
| U50 | **(agent)** 3,000 updates per training run (not 8,000): the shakeout measured 0.8 s per update on an L4, and 8,000 would have put stage A over the $30 cap. 3,000 × 32 × 50 steps is about 12 passes over the training steps; both arms the same. |
| U51 | **(user, 2026-11-06)** Look hubs: HDBSCAN's **leaf** cluster selection with minimum cluster size 50 (25 clusters on the real data), membership ≥ 0.95 given a cluster, **no noise condition**; "leave the 4 messy clusters alone for now". Evidence that led to it (agent, on 200 training episodes): the default selection gave 2 look clusters, one holding 86% of instances; leaf clusters with the noise condition took in 5% of frames (median 26 steps to a clustered frame, 51 of 200 episodes with none); without it, 22% (median 2 steps, 90th percentile 9, every episode). Contact sheets: `outputs/gct/looks-leaf-50*.png` (`scripts/gct_look_clusters.py`, `scripts/gct_look_thresholds.py`). Action and goal hubs unchanged. |
| U52 | **(user, 2026-11-06)** **Goal hubs removed from the graph for now**; walks move only through time edges, look hubs and action hubs. The goal stays an input to the trajectory encoder, the node encoder and the policy. Reason: the first real mining's pairs shared the goal 52% of the time (4% for random pairs) and looked *less* alike than random pairs (DINOv3 CLS cosine -0.14 vs 0.01), because every frame was in one of 16 huge goal hubs and walks moved through them. Added with it (agent): a check before the graph arm trains (`gct.pairs.gate`): pairs' CLS cosine must exceed random pairs' by 0.1 and their trajectory cosine must be lower. If it fails, the fallback discussed is a CLS ≥ 0.7 "same look" rule inside the walks. |
| U53 | **(user, 2026-11-06)** **Action hubs removed too**: "what is the point of having action clusters if the policy does not directly take action outputs as inputs? ... if there is a benefit then it would be that over sequences with similar image inputs the underlying trajectories are different". Walks now move through time edges and look hubs only, so "same look" comes only from look similarity. Actions stay in the trajectory encoder (its targets) and as a node-encoder input. |
| U54 | **(user, 2026-11-06)** **Importance weights dropped** (A2's prioritised-replay correction): every sample weighs 1 in both arms. The graph arm now differs from the baseline only in its sampling (half mined pairs, half uniform) and the memory loss (U25). Reason: the weights were a second difference from the baseline, and with N = 387,546 training steps and 64,000 pair ends they cut an origin's loss to 0.10 (each origin is in 16 pairs, about 49× its uniform rate) and a partner's to 0.28-0.38. |
| U55 | **(user, 2026-11-06) Stage A' training scheme**, after stage A's near-zero results: for a sampled node, **run the policy from the episode's start to the node** so memory is built as in play, **train from the node to the episode's end** (so every sample contains its window's event), **train the memory building** too (the user: "we can train in the memory building as well": the 25 steps before the node carry gradients, so the memory loss at the node trains memory-building), and **weight the event window ×3** (the last 25 steps, 5 s). The same scheme in both arms. Batch 12 episodes on 48 GB GPUs (22 GB ran out of memory); **2,000 updates**, about 3.6M supervised steps (user: "let's match experiment 1's compute"; cap raised). Correction (agent, 2026-11-06): experiment 1 had 2,385 updates of 64 windows × 16 steps, about 2.4M supervised steps (not 3.6M as first stated), so stage A' trains about 1.5× its supervised steps; its model (25M parameters, 577 tokens per step) was much larger; ×3 kept (user); evaluations on A10s. Built in `gct/train.py`; stage A's scheme is at commit `af444a9`. |

### 2.7 Things the user explicitly rejected or set aside

- **Trajectory stitching:** "I'm not necessarily arguing for trajectory stitching", with the concern "how different minecraft trajectories can be given the highly open-ended and complex world". Not part of the design.
- **Cliques:** replaced by hub nodes (U7).
- **Actions 3 s ahead:** replaced by the DINO embedding 3 s ahead (U10).
- **Random walks plus re-ranking as an "equivalent":** the user rejected it as an equivalent (U13); it may still be a **baseline** (A6), not decided.

## 3. The agent's proposals (not decided unless section 2 says so)

| # | Proposal (agent) | Status |
|---|---|---|
| A1 | Give each edge type its own walk transition probability, and down-weight hub edges by cluster size (e.g. 1/size), so huge clusters (e.g. "forward pressed", about half of all frames) do not dominate walks (metapath2vec-style typed walks) | **accepted** (user, round 2: "A1 yes") |
| A2 | Mix informative-pair batches with uniform ones (e.g. half and half), with importance weights, as in prioritised replay, to avoid forgetting easy frames and keep the data's true distribution | **accepted** (user, round 2: "A2 yes we can do that"); supersedes the earlier "not decided" |
| A3 | For "look" edges, use visual (DINO) similarity only; action hubs make frames that look nothing alike close | superseded: the user kept action and goal hubs (U4, U5, U7) |
| A4 | Superficial node features: DINOv3 CLS (linear projection); action (20 keys on/off plus camera bins; small MLP); goal text embedding from the hindsight event label, a learned "unknown" vector for unlabelled footage; a type vector; summed or concatenated then projected; then GraphSAGE-style message passing over temporal and hub edges, with two heads (query, key) | the inputs accepted in substance by U15, **plus** the memory embedding (U15); the exact encodings not confirmed |
| A5 | Hub-node features: the cluster's centroid in its own feature, plus a hub-type vector (visual / action / goal) | **rejected**: hubs carry no feature; they are a separate node type that only links instances, and walks ignore hubs when comparing node features (U33) |
| A6 | Baselines for the pair-mining stage: (A) random walks from each origin, re-ranked by trajectory dissimilarity; (B) a learned superficial embedding, then retrieve-and-re-rank; (C) the user's unified query/key embedding. C beating B shows the joint learned space adds something | **accepted** (user, round 2: "Yes this works") |
| A7 | The distance-space problem: a single distance cannot express "close in look, different in function" (triangle inequality: frames 1, 2, 3 with functions A, B, A want d(1,2) and d(2,3) small but d(1,3) large) | led to A9, which the user took up (U14) |
| A8 | Leaving the trajectory embedding out of the inputs (shortcut q = f(t), k = −f(t)) | **superseded by U15** (the user includes the memory embedding); the agent's condition on it is A10 |
| A9 | The unified space as **query/key inner products** (two vectors per node from the same encoder; inner product, not a distance, so not bound by the triangle inequality); retrieval by maximum inner-product search | taken up by the user (U14), with cosine on normalised vectors (U16) |
| A10 | **The agent's concern with U16, not raised to the user before this record:** the user's negatives are only (same look, same function). With the memory embedding as input (U15), pairs of **different look and different function** are left unconstrained, so the encoder could score them high (the shortcut), and retrieval over the whole set could return partners that look nothing like the origin. The agent's earlier fix was random nodes from outside the walk as extra negatives; the user's U16 explicitly allows different-look pairs to be close. **To raise with the user after the compaction.** | **accepted: the earlier fix** (user, round 2: "We can use your earlier fix"): random nodes from outside the walk as extra negatives (U34) |
| A11 | Weighting later steps more is also justified by memory warm-up ("burn-in", as in R2D2): early steps of a subsequence have too little context | **accepted** (user, round 2) |
| A12 | On U27: the precedent is for *sampling* informative examples more often (prioritised experience replay, online hard-example mining, curriculum learning; all from memory, unchecked); the **order** of updates matters much less than **what is in each batch** (both halves of a contrastive pair in the same batch) | **accepted** (user, round 2: "sure") |
| A13 | Adapt U9/U21 to the 5 Hz data (5.1): long-term memory every 0.2 s (25) or 0.4 s (13) over the past 5 s; short-term = the previous 5 steps (1 s); "3 s ahead" = 15 steps | **accepted: adapt to 5 Hz** (user, round 2); the mapping is U35 |
| A14 | Data fix: cut longer windows (≥ 8 s = 40 steps, for 5 s of history plus the 3 s target) from the raw VPT recordings with the existing window cutter (`stages/windows.py`; measured about $0.15–0.55 per 300 windows of 30 s), a few thousand windows, quoted first | **accepted** (user, round 2: "sure"), with the goal-label requirement U37 |
| A15 | Check, before using it, that the trajectory embeddings carry purpose: do they cluster by the hindsight goal (which event follows) on held-out clips (NMI)? | **rejected as a gate**: the user prefers the policy's end-goal metrics (U39) |
| A16 | Neighbours for "function" comparisons should come from the same task family, else disagreement measures task mixing | **replaced** by conditioning the trajectory encoder on the task text embedding (U36) |
| A17 | Policy arms: (1) uniform (U22); (2) decision-frame weighting, no graph (Wen et al. 2021, keyframe-focused imitation; "copycat problem", Wen et al. 2020; from memory, unchecked); (3) hard pairs by walks plus re-ranking; (4) the user's full pipeline. Same policy (U20, U21) in every arm. Offline first: held-out next-action accuracy on decision frames and which event comes next, at 25% and 100% of the data, 3 seeds; pass: (3) or (4) beats (1) and (2) at 25%; (4) must beat (3) for the learned embedding to count | **metric rejected**: next-action accuracy is "not a good metric ... misleading" (user, round 2); the arms are open again (section 4) |
| A18 | The policy's vision path: experiment 1's (DINOv3 patches through GPS rounds) | **replaced** by U38 (one transformer with grid edges between patches) |
| A19 | The online evaluation must need what the graph teaches (today's worlds spawn one mob straight ahead; validation loss did not predict play in experiment 7) | **accepted** (user, round 2: "yes") |

## 4. Not decided by anyone

- The clustering method behind "probabilistically cluster", and every threshold (DINO, action, goal text).
- The action embedding used for clustering (U4) and as input.
- p, q, walk length and walks per node (U12).
- How "same look" and "same function" are judged when forming positives and negatives (U16): which similarity, which thresholds, within a walk or globally.
- K, and how many partners per origin (U17, U18).
- The trajectory encoder's size, the bottleneck width, and its training data and length.
- How the data problem is addressed (U28), and from which source (raw VPT recordings, MineStudio, others; see [../vpt-graph-finetune/data-sources.md](../vpt-graph-finetune/data-sources.md)).
- The policy's size and exact architecture beyond U20 and U21.
- The contrastive loss's exact form (U25): margin, temperature, any positives for the memory loss.
- The weighting curve over a subsequence (U26).
- Evaluation tasks and worlds; offline and online metrics; seeds; the comparison and its test.
- Compute and cost; nothing is quoted.

## 5. Facts the design depends on (checked 2026-11-05)

### 5.1 The data as it is

- **Cached DINOv3 features are at 5 Hz decision steps**, each covering 4 ticks
  of 20 Hz play (`src/mcgnn/configs/extract.py`: `ticks_per_step = 4`;
  `src/mcgnn/stages/extract.py`: "5 Hz decision step").
- **Training clips:** GameWAM's `vpt_event` clips, 96 frames (4.8 s, 24
  steps) ending at the event (kill, mine, craft); 10,119 clips, 15.3 h; plus
  **261 windows of 30 s** cut from the raw recordings (`stages/windows.py`),
  which the sampler under-used (2.6% of samples for 14% of the footage).
- **Raw VPT recordings are still downloadable** for 7.x–10.x (6.x mostly
  gone); each tick's jsonl has actions, GUI state, inventory, yaw, pitch,
  position and cumulative `stats` (`mine_block`, `craft_item`, `kill_entity`,
  ...), but **no entity positions or which mobs are on screen**
  ([../vpt-graph-finetune/data-sources.md](../vpt-graph-finetune/data-sources.md)).
- The current online evaluation spawns **one mob 3–10 blocks straight ahead**
  (`src/mcgnn/evaluation/tasks.py`), which does not require telling look-alike
  situations apart.

### 5.2 Related results from this project (2026-11-05)

- Clustering VPT's hidden states gives recognisable situations that recur
  across held-out worlds; per-tick assignments flicker, fixed by a 10-tick
  causal average ([../vpt-graph-finetune/situation-graph.md](../vpt-graph-finetune/situation-graph.md)).
- In the transition test on those situations, an MLP on node features matched
  or beat a GraphSAGE model wherever counting failed; consistent with the
  link-prediction benchmark HeaRT (Li et al., NeurIPS 2023: a plain MLP on
  good node features close to GNNs). Rich node features make plain models
  hard to beat; the design above must be compared against such baselines.
- The only positive graph-learning signal so far: in the synthetic route
  probe, learning move costs through Bellman-Ford message passing beat learned
  costs + exact Dijkstra by +0.10–0.13 under noisy perception
  ([../vpt-graph-finetune/route-probe.md](../vpt-graph-finetune/route-probe.md); scratched as a direction).

### 5.3 Spend so far this session

About **$1.90** on the user's Modal workspace (simulator check, VPT rollouts
and latents, shakeouts, the transition test). Nothing is running.

## 6. Next steps (as of the second round)

See the open items of section 4 that the second round left: the HDBSCAN counts and threshold, A4's encoder, the patch storage, the arms and the evaluation budget.

### Earlier next steps (before the second round)

1. Raise A10 (the unconstrained different-look pairs) and A13 (5 Hz).
2. Decide the data fix (U28; A14 is one option) and quote it.
3. Then the remaining items of section 4, in the order building needs them:
   data → trajectory encoder → graph and its embedding → pair sampling → policy
   and baseline → evaluation.

## 7. Stage A as built (2026-11-05)

Code: `src/mcgnn/gct/` (one module per step; the package docstring lists them),
`src/mcgnn/stages/grid_extract.py`, `src/mcgnn/features/grid.py`,
`src/mcgnn/modal_gct.py` (entry points `data`, `stage_a`, `shakeout`). Tests:
`tests/test_gct_data.py`, `tests/test_gct_pipeline.py` (end to end on
synthetic data, CPU). The evaluation runs `mcgnn.stages.evaluate` unchanged
through `gct/evaluate_main.py` (memory agent and mining task added at import,
so earlier evaluations keep their keys).

**The agent's choices while building (not decided by the user; review):**

| Where | Choice |
|---|---|
| Data (U37) | 1,500 windows of 60 s in 9 groups, about 500 per family (`gct/data_config.py`); every step's goal is its window's event, as a task sentence embedded with Qwen3-Embedding |
| Storage (U47) | the 145 vision tokens are projected from 1024 to their top 256 principal components (fitted on training tokens) and requantised, so a training batch gathers 4× fewer bytes; the same projection runs live |
| Clustering (U29, U30, U45) | HDBSCAN on 16 PCA dims of the CLS and of the action embedding, fitted on 50k instances, `min_cluster_size` 100 (look) and 200 (action); goal texts clustered directly (`min_cluster_size` 2); membership threshold 0.95 |
| Walks (U12, U31, U44) | p = q = 4, length 20; each of an instance's time neighbours and hubs is one channel, picked uniformly (A1); bias by rejection sampling |
| Node embedding (U13-U16, U34, U43) | MLP 2,200 → 512 → 512, q and k of 128; InfoNCE at τ = 0.1 over [walk positive, walk hard negative, other anchors' positives]; candidates exclude the anchor's own episode within ±10 steps (2 s); 3,000 steps of 512 anchors |
| Trajectory encoder (U8-U11, U41) | 2 layers, width 256, bottleneck 64; 25 past memories; trained on whole episodes, truncated backpropagation every 50 steps, 20 epochs |
| Pairs (U17, U18) | K = 2,000 K-means medoids over [q, k]; 16 partners each, global top q·k, excluding the origin's own moment |
| Policy (U21, U38) | 4 layers, width 256, memory 256; grid-distance attention bias (Manhattan 0-4, 5+) per head |
| Training (U24-U26, U40, A2) | subsequences of 50 steps (10 s), batch 32, 8,000 updates, AdamW 3e-4 with warm-up and cosine; loss ramp 0.5 → 1; memory loss 0.1 · relu(cos); graph arm: 8 pairs + 16 uniform per batch, importance weights with β = 0.5; final weights kept (U39) |
| Evaluation (U46) | crafting table (400 ticks), kill sheep (300), mine iron ore (500; setup from MineStudio's `mine_iron_ore.yaml`); 30 trials each, each trial its own world, the same 90 worlds and seeds for every policy; 6 videos per task; temperature 1 |
