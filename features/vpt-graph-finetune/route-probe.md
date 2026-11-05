# Route-Planning Probe and Simulator Check (2026-11-05)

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

## Results

(Being filled in as runs finish; seed 0 only so far.)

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
