# Situation Graph from VPT's Own States: the Clustering Check (2026-11-05)

**Kind:** a check, run with the user's go-ahead (2026-11-05: "we can do that
check"). Parent: [index.md](./index.md). **Nothing decided**; the idea it tests is
the agent's proposal, below.

## The idea being checked (agent's proposal, not decided)

Cluster VPT's own hidden states over play into **situations** (graph nodes);
connect situations by the transitions that happen in play (edges, with how long
they take); reach a goal situation by a shortest path through the graph, while
VPT, given a light goal input (LoRA, as decided), only learns to make one hop at a
time. VPT's existing behaviours are chained into a task without teaching it new
ones.

- **Planner:** the agent's own reassessment (2026-11-05, on the user's question):
  with explicit edges, **counts of transitions + Dijkstra** is the best planner
  for this budget, not a learned one; a graph network would earn a place only
  for predicting **transitions never observed** (link prediction), to be compared
  with counts alone and with an MLP link predictor.
- **Prior work (checked 2026-11-05):** PTGM (Yuan et al., ICLR 2024) clusters
  goal states (MineCLIP embeddings of 16 frames, t-SNE then K-means++, 100
  clusters) into interpretable behaviours, trains a VPT-2x-shaped
  goal-conditioned policy and a "goal prior" over the next cluster, and picks
  clusters with RL (PPO). Its "attack a sheep" cluster also kills pigs and
  chickens: clusters are kinds of behaviour, not targets. SBD (Deng et al., ICCV
  2025) segments skills where a pretrained action model's prediction error
  spikes. Not found: clusters of VPT's own hidden states, or planning by
  explicit graph search over them.

## The check (`scripts/situation_clusters.py`; bars fixed before running)

- **Data:** the 38 recorded episodes (`waypoint/rollouts-*`: 17 + 4 + 17, about
  38 minutes of play, three data sets); VPT's states from `foundation-model-2x`
  with its memory carried through each episode (`waypoint/latents.py`,
  `modal_waypoint.vpt_latents`, an L4, **$0.23** for the container that
  finished; an earlier container of the same run appears to have restarted).
- **Split:** clusters fitted on even world seeds (20 episodes), scored on odd
  seeds (18 episodes, 8 worlds never seen in fitting).
- **Features:** VPT's hidden state, VPT's image encoding alone, pixels at
  16 × 16; each standardised, PCA to 64 dimensions, K-means with K = 32.
- **Behaviour labels** from the recording: attack, forward, jump, scripted turn,
  moving, turning.

| Feature | NMI with behaviour | Clusters in ≥ 5 held-out worlds | Median run | Next-cluster accuracy (always-most-common) |
|---|---|---|---|---|
| **VPT hidden state** | **0.361** | **0.91** | 2 ticks | **0.26** (0.09) |
| VPT image encoding | 0.232 | 0.81 | 2 ticks | 0.35 (0.15) |
| pixels | 0.193 | 0.78 | 2 ticks | 0.23 (0.08) |

| Bar | Result |
|---|---|
| (a) NMI ≥ 1.3× pixels | **pass** (1.87×) |
| (b) ≥ 70% of clusters in ≥ 5 held-out worlds | **pass** (91%) |
| (c) median run ≥ 10 ticks | **FAIL** (2 ticks: assignments flicker between neighbouring clusters) |
| (d) next cluster ≥ 2× the always-most-common guess | **pass** (2.9×) |

**By eye** ([situation-sheet.png](./situation-sheet.png), 8 held-out frames per
cluster): the clusters are recognisable situations: the inventory open (7
clusters, different screens), punching trees (3), mining stone or dirt (2),
walking or jumping over open ground (6), the scripted turns (2), near water.

**Post hoc** (`scripts/situation_clusters_posthoc.py`, run after the verdict,
so it does not change it): averaging the hidden state over the past 10 ticks
(causal, usable in play) with K = 12 gives a median run of 12 ticks, NMI 0.341
(the pixel baseline was not smoothed in the same way) and 83% of clusters in 5+
held-out worlds.

| K | Window (ticks, past only) | NMI | Median run | Clusters in ≥ 5 worlds |
|---|---|---|---|---|
| 32 | 1 | 0.361 | 2 | 0.91 |
| 32 | 10 | 0.311 | 7 | 0.81 |
| 32 | 20 | 0.281 | 13 | 0.75 |
| 12 | 1 | 0.364 | 2 | 0.92 |
| 12 | 10 | 0.341 | 12 | 0.83 |
| 12 | 20 | 0.310 | 20 | 0.83 |

## Reading (the agent's)

- VPT's own states do carry behaviour-relevant situations that recur across
  worlds, about twice as much as pixels by this crude measure, and the clusters
  look meaningful by eye.
- The flicker is real at the tick level; a short causal average and fewer
  clusters fix it, at a small cost in NMI. Whether the smoothed clusters still
  make good **hop goals** for VPT is untested.
- Limits: 38 minutes of play from VPT itself (with scripted turns), not human
  play; labels are keys and motion only (no "which mob is in view"); one seed of
  K-means; NMI is a crude score.
