# Route-Planning Probe and Simulator Check (2026-11-05)

> **Scratched by the user (2026-11-05):** "This is doomed then; this is a bad
> experiment. Scratch these ideas." Terrain route planning as the graph's job,
> and the waypoint follower built for it, are abandoned. The reason, found on
> the user's question: the probe gave every planner the **whole map** at once
> (noisy, but complete), so it tested planning over a known map, not what the
> real task needs (planning while exploring, from only what has been seen).
> Kept as a negative record; the code (`src/mcgnn/route_probe/`,
> `src/mcgnn/waypoint/`) is not used by anything else.

**Kind:** an offline probe (free, laptop CPU) and a simulator check (Modal,
about $0.02), run by the agent while the user was away (the user's go-ahead,
2026-11-05: "full permission to run experiments … explore this idea and see if
there is merit; otherwise, adjust"). Parent: [index.md](./index.md). Nothing
here is a decision; it is evidence for the next one.

## The question

Terrain route planning was proposed as the graph's job (the conversation of
2026-11-05, summarised in [analysis.md](./analysis.md)): the agent must plan a
route around obstacles it only perceives, which a classical planner cannot do
without the move costs, and which a graph network is shaped for (message
passing mirrors Bellman-Ford; Xu et al. 2020). The agent's own critique before
running: on a flat grid a graph network is just a convolution, so the
standard grid planner (a value-iteration network, VIN) must be a baseline, and
the terrain must be multi-level (bridges over water) so a top-down grid aliases.

The probe asks, before anything is built on VPT: **with perception noise, does
a graph planner beat a transformer over the same nodes, a grid VIN, and learned
move costs followed by Dijkstra, on maps up to 2.7× wider than training?**

## Design (`src/mcgnn/route_probe/`)

- **Worlds** (`worlds.py`): `W × W` columns with terraces (cliffs that can be
  dropped, up to 3 blocks, but climbed only 1), a two-wide river at height 0
  crossed by 1–2 plank bridges (a bridge column has two nodes: the deck and the
  water below), and walls 3 blocks high with one gap. Moves cost 1, climbing
  2, entering water 4 (swimming). The start needs a detour: its best route
  costs at least 1.4 × the straight-line step count, at least `W / 2` columns
  from the target.
- **Perception** (`observe.py`): each node's block type is wrong with
  probability 0.2, its height has Gaussian noise of 0.6 blocks, and 10% of
  nodes are unseen. Candidate moves are all pairs of nodes in adjacent columns,
  possible or not, with the perceived height difference.
- **Arms** (`arms/`), all outputting a predicted trip cost for every candidate
  move, all with hidden width 64 (VIN: 32 conv channels):
  - `gnn`: a generic message-passing layer (minimum aggregation, residual,
    LayerNorm) applied `2 W` times with shared weights;
  - `bellman`: learned move costs (from both ends' features and their
    neighbourhoods) and `2 W` rounds of Bellman-Ford through them, trained end
    to end on the trip costs, without move-cost labels;
  - `costs_dijkstra`: the same move-cost network trained on the true move costs
    (labels the simulator gives), then exact Dijkstra;
  - `transformer`: 4 layers over the nodes with Fourier features of their
    position relative to the target, no edges;
  - `vin`: a value-iteration network on the top-down grid (each column's
    highest node), `2 W` rounds. **Version 2** (2026-11-05): the first version
    gave value iteration a single cost per cell, which cannot express that a
    move's feasibility depends on the height difference between two cells; it
    was replaced with 8 terrain channels (results of version 1 kept in
    `outputs/route_probe/superseded/`, not reported as the VIN's);
  - `oracle`: the true trip costs (checks the rollout: 1.0 on every measure).
- **Training** (`train.py`): Adam, learning rate 1e-3, batches of 16, 2,000
  steps for every arm (and 6,000 for the baselines as a check that their
  budget is not what limits them), on 200 or 2,000 worlds of width 12.
- **Scoring** (`rollout.py`): greedy descent on the predicted trip costs in the
  true world (an impossible move wastes a step and is not retried); 100 test
  worlds per width (12, 20, 32), the same for every arm. Success, SPL (success
  weighted by path length), and next-step accuracy (the share of reachable
  nodes whose chosen move is on a best route).
- **Tests:** `tests/test_route_probe.py` (13; the oracle scores 1.0;
  Bellman-Ford on the true costs reproduces the true values; the grid keeps the
  deck, not the water).

## Results (2026-11-05; full tables: `python scripts/route_probe_table.py`)

Success rate (share of 100 test worlds reached), training width 12, default
noise; mean over seeds, range in brackets.

| Arm | Worlds | Seeds | W 12 | W 20 | W 32 |
|---|---|---|---|---|---|
| oracle | — | 1 | 1.00 | 1.00 | 1.00 |
| **bellman** | 200 | 3 | **0.81** (0.77–0.87) | **0.59** (0.56–0.63) | **0.37** (0.36–0.40) |
| **bellman** | 2000 | 3 | **0.82** (0.80–0.85) | **0.61** (0.60–0.62) | **0.36** (0.34–0.37) |
| bellman | 50 | 1 | 0.82 | 0.60 | 0.34 |
| costs_dijkstra | 200 | 3 | 0.68 (0.68–0.69) | 0.51 (0.49–0.53) | 0.32 (0.30–0.35) |
| costs_dijkstra | 2000 | 3 | 0.69 (0.66–0.71) | 0.51 (0.49–0.53) | 0.35 (0.33–0.38) |
| gnn (generic) | 200 | 1 | 0.75 | 0.00 | 0.00 |
| gnn (generic) | 2000 | 1 | 0.68 | 0.00 | 0.00 |
| gnn (generic), random rounds in training | 200 | 1 | 0.65 | 0.33 | 0.15 |
| transformer | 200 | 3 | 0.23 (0.19–0.26) | 0.09 (0.08–0.11) | 0.00 (0.00–0.01) |
| transformer | 2000 | 3 | 0.28 (0.25–0.34) | 0.10 (0.08–0.14) | 0.01 (0.00–0.02) |
| transformer, 3× steps | 2000 | 1 | 0.33 | 0.16 | 0.00 |
| vin | 200 | 3 | 0.16 (0.14–0.18) | 0.04 (0.03–0.06) | 0.00 (0.00–0.01) |
| vin | 2000 | 3 | 0.23 (0.15–0.31) | 0.09 (0.05–0.14) | 0.02 (0.00–0.04) |
| vin, 3× steps | 2000 | 1 | 0.14 | 0.05 | 0.00 |

Next-step accuracy (seed means, 2,000 worlds): bellman 0.88 / 0.89 / 0.87,
costs_dijkstra 0.89 / 0.88 / 0.87, gnn 0.90 / 0.80 / 0.47, transformer
0.82 / 0.72 / 0.65, vin 0.79 / 0.74 / 0.69 (widths 12 / 20 / 32).

Other conditions (seed 0, 2,000 worlds, success at W 12 / 20 / 32):

| Condition | bellman | costs_dijkstra | transformer | vin |
|---|---|---|---|---|
| no perception noise | 0.97 / 0.91 / 0.78 | **1.00 / 1.00 / 1.00** | 0.27 / 0.11 / 0.00 | 0.08 / 0.01 / 0.02 |
| patchy (correlated) noise | 0.72 / 0.62 / 0.26 | 0.70 / 0.51 / 0.29 | 0.31 / 0.13 / 0.02 | 0.10 / 0.04 / 0.00 |

### What the results say (the agent's reading)

1. **Using the graph's moves is what matters, by a wide margin.** Every arm
   that passes information along the candidate moves (`bellman`,
   `costs_dijkstra`, `gnn` in distribution) reaches 0.68–0.82 at width 12; the
   transformer over the same nodes reaches 0.23–0.28 and the grid VIN
   0.16–0.23. **The gap holds without any perception noise** (0.97–1.00
   against 0.27 and 0.08), so it is about planning, not denoising, and it holds
   under correlated noise. The largest structure-versus-no-structure gap this
   project has measured (experiments 2–5 tied).
2. **Sample efficiency:** `bellman` from 50 worlds equals `bellman` from 2,000
   (0.82 vs 0.82); the transformer gains little from 10× the data (0.23 → 0.28)
   or 3× the steps (0.33).
3. **Larger maps need the algorithm's shape.** The generic message-passing
   network is the best at the training width (next-step 0.90) but collapses on
   wider maps (success 0.00; next-step 0.47 at W 32): it was trained with 24
   rounds and is run with 40–64 (the known weakness of untied iteration
   counts). Trained with a random number of rounds (`W` to `3 W` per batch),
   it holds much better (next-step 0.87 / 0.87 / 0.80; success 0.65 / 0.33 /
   0.15), still below `bellman`. `bellman` and `costs_dijkstra` keep next-step 0.87 at 2.7× the
   training width; their success falls with width only because longer routes
   have more decisions to get wrong.
4. **Learned planning versus a classical one: a modest, consistent edge.**
   End-to-end `bellman` beats learned costs followed by exact Dijkstra by
   0.13 at W 12 and 0.10 at W 20 (three seeds each, ranges not overlapping), and
   ties at W 32, without any move-cost labels. But with perfect perception the
   classical algorithm is perfect and `bellman` is not (0.97 / 0.91 / 0.78), so
   the learned planning step earns its place only when perception is noisy.
   A reading: trained through the planner, the cost network learns the costs
   that matter for routes (XLVIN's "algorithmic bottleneck" argument).
5. **Baselines were given a fair chance, with limits.** The VIN's first
   version was replaced (one cost channel could not express height
   differences); with 3× the steps neither the VIN nor the transformer improves
   much. The VIN's errors grow with distance from the target (next-step 0.93
   within cost 10, 0.54 beyond 40, noise-free) and are worst on bridge decks
   (0.73, the aliasing); a better-tuned VIN might do better (not exhausted).
   **The looped-transformer control (one shared layer, 24 rounds, as many as
   the graph arms) did not train** (final loss 0.42, untrained level;
   next-step 0.45), so whether iteration depth alone closes the gap is
   **untested**.

### Limits

- Synthetic worlds and synthetic perception noise, not Minecraft frames or
  VPT features; one rollout rule; small models (hidden 64); 100 test worlds per
  width; 1–3 seeds.
- `2 W` rounds cap how far a value travels: `bellman`'s next-step accuracy
  falls from 0.98 to 0.81 beyond cost 30 (noise-free, W 12).
- What the probe cannot say: whether a place graph can be built from VPT's
  features with this little noise, and whether VPT can follow waypoints (the
  gates in [analysis.md](./analysis.md)).

## Simulator check (`evaluation/sim_info_check.py`, `modal_s2.sim_info_check`)

Run on the user's workspace, 2026-11-05 (app `ap-vEjqKQvNyQ6Qwu3X3l8xJf`): 4
CPUs, 12 GB, about 3 minutes of container time, **about $0.02** (estimate from
the rates; 97 s inside the simulator).

- **MineStudio 1.1.6 reports the player's position**: `player_pos` = `{x, y,
  z, pitch, yaw}`, and `location_stats` (with `xpos`, `ypos`, `zpos`, biome,
  light level).
- **`voxels`** (with `VoxelsCallback`): a list of `{x, y, z, type}` relative to
  the player; 58 entries for a 7 × 4 × 8 range (air is apparently left out).
- **Terrain commands work**: a `/fill` of a stone wall 3 blocks ahead showed as
  10 `minecraft:stone` voxels.
- **`mobs` came back empty** although two sheep were summoned 5–9 blocks away;
  not investigated (not needed for the route probe).
- **VPT-2x loads and acts**: `CraftJarvis/MineStudio_VPT.rl_from_early_game_2x`,
  248,495,294 parameters, 0.13 s per step on 4 CPUs at 128 × 128. Over 200
  steps it walked 36 blocks (turning away from the wall built in front of it),
  then stood still for the last 30 or more steps with its face against stone
  (the last frame), most likely punching it. Frames: start (the wall), middle
  (open terrain), end (stone close up), in `outputs/route_probe/sim_frames/`
  locally and `checks/sim-info/result/` on the Volume.

## Waypoint-follower data (gate 1's inputs; 2026-11-05)

The follower is to learn "go to this point" from VPT's own play relabelled
afterwards (GCSL): each tick's goal is where VPT was some ticks later
(`waypoint/rollouts.py`, `modal_waypoint.rollouts`; statistics by
`scripts/waypoint_rollout_stats.py`). Plains worlds, 1,200 ticks (60 s) each.

| Data | Episodes | Forward / attack pressed | Under 1 block in 5 s | Goal ahead / right / left / behind (5 s, of the rest) | Cost |
|---|---|---|---|---|---|
| `rl-from-foundation-2x` (the decided checkpoint) | 16 | 0.16 / 0.59 | 0.67 | 0.80 / 0.10 / 0.08 / 0.02 | $0.41 |
| `foundation-model-2x` | 4 | 0.49 / 0.39 | 0.50 | 0.94 / 0.03 / 0.03 / 0.00 | $0.09 |
| `foundation-model-2x` + scripted turns | 16 | 0.57 / 0.13 | **0.14** | **0.51 / 0.17 / 0.17 / 0.15** | $0.42 |

- **VPT's own play is poor waypoint data.** The decided checkpoint mostly
  punches (the RL fine-tune gathers resources), and both checkpoints walk
  where they face and rarely turn, so future positions are almost always
  straight ahead: a follower trained on it could learn "stay" or "go straight",
  not "turn and go there".
- **The adjustment (the agent's):** scripted camera turns (45–180°, either way,
  at 10° per tick, every 3–7 s) inserted into the play; those ticks' labels are
  the turn in VPT's own action indices, so the follower sees "goal to the side →
  turn". Checked: the turns rotate the player 10° per tick and are recorded as
  one camera class. With them, goals spread to every side.
- **Not decided:** this data is from `foundation-model-2x`, not the decided
  `rl-from-foundation-2x` (which barely walks); the follower's base checkpoint
  is the user's call.
- **Shakeout of the follower's training** (5 steps on an L4, $0.085, app
  `ap-FOFVmAzkFw6WdLBFTMSqCw`): LoRA on the 8 attention projections (790,528
  trainable parameters), training, the offline gate and saving all run. Its gate
  numbers (true 4.3719, shuffled 4.3726, none 4.3766 nats) are noise at 5 steps;
  the gate now needs a 0.05-nat margin, fixed before any full run.

**Spend in this session** (estimates from the rates): simulator check $0.02,
rollouts $0.41 + $0.09 + $0.42, shakeouts about $0.13: **about $1.10**.
