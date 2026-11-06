# Stage A results (2026-11-06)

Arm 1 (uniform sampling, U22) against the graph arm (graph-mined pairs + memory
loss, U17-U19, U25), 3 training seeds each, on the design as built
([index.md](./index.md), section 7, with U51-U54). Evaluation: crafting table,
kill sheep, mine iron ore (U46), 30 trials each, each trial its own world, the
same 90 worlds and seeds for every policy, temperature 1, on A10 GPUs (Modal
had no L4s). One seed of training per policy; trials are paired by (seed, task,
trial).

## Online success

| Policy | Crafting table | Kill sheep | Mine iron ore | Total |
|---|---|---|---|---|
| Uniform, seed 0 | 0/30 | 0/30 | 2/30 | 2/90 |
| Uniform, seed 1 | 0/30 | 0/30 | 2/30 | 2/90 |
| Uniform, seed 2 | 0/30 | 0/30 | 1/30 | 1/90 |
| Graph, seed 0 | 0/30 | 0/30 | 1/30 | 1/90 |
| Graph, seed 1 | 0/30 | 0/30 | 1/30 | 1/90 |
| Graph, seed 2 | 0/30 | 2/30 | 1/30 | 3/90 |
| **Uniform, all** | 0/90 (0-4.1%) | 0/90 (0-4.1%) | 5/90 (2.4-12.4%) | 5/270 (0.8-4.3%) |
| **Graph, all** | 0/90 (0-4.1%) | 2/90 (0.6-7.7%) | 3/90 (1.1-9.3%) | 5/270 (0.8-4.3%) |

Intervals are 95% Wilson. Paired (same seed, task and trial), exact McNemar on
the discordant trials: sheep 2 graph-only vs 0 uniform-only, p = 0.50; iron ore
3 vs 5, p = 0.73; all tasks 5 vs 5, p = 1.0. **No difference between the arms**;
both are near zero. No trial errored (540 of 540 finished).

## What the videos show (agent, from sampled frames)

- Both arms open the inventory early in most trials and stay in it
  (`outputs/gct/videos/`). The mining successes are an inventory detour, then
  mining the block once in view. The graph arm's two sheep kills: one with the
  sheep straight ahead; one hitting a pig first, then following and killing
  the sheep.
- Likely contributors (readings, not confirmed): the inventory key toggles a
  menu that the data rarely shows being closed; every window step is labelled
  with the window's final event; the decisive last seconds of a window get
  about a tenth of a middle step's supervision, because subsequences end at
  the sampled step and reach back 50 steps (both arms; mined pair ends fall in
  the last 10 steps 3.3% of the time, as uniform ends do).

## Checks that ran

- Graph mining (key `44cbf73e…`): 23 look hubs (17% of instances), no action
  or goal hubs (U52, U53); 2,000 origins, 32,000 pairs, 21,434 distinct
  partners; pairs' CLS cosine 0.162 vs 0.004 random (gate: +0.1), trajectory
  cosine 0.78 vs 0.81 (gate: below). An earlier mining with goal hubs failed
  this check (CLS -0.14 vs 0.01) and was stopped before training.
- Training: losses fall from about 12.6 to 4.3-4.6 in every run, no NaNs;
  validation loss 4.41-4.76 (uniform) and 4.48-4.84 (graph); the graph arm's
  memory loss falls from about 0.55 to 0.03-0.09.

## Keys and costs

| Stage | Keys | Cost |
|---|---|---|
| Windows, pack, grid extraction, labels | `1b8fe157…`, `1a53d8cd…`, `81532139…`, `7e618906…` | $3.19 |
| Dataset | `735c8d0b…` | $0.09 |
| Mining used | `44cbf73e…` | $1.00 |
| Uniform trainings (seeds 0, 1, 2) | `5aaa11eb…`, `31c4f079…`, `156c3a1f…` | $2.29 |
| Graph trainings (seeds 0, 1, 2) | `1832bfec…`, `b83bc7e9…`, `c423938b…` | $2.59 |
| 6 evaluations (A10 rate; their records price an L4) | under `results/` | $4.54 |

Plus shakeouts, smoke runs, a stopped first mining and the stopped runs: about
$2-3. **Stage A total: about $16-17** (under the $30 cap).

## Stage A' (stopped by the user, 2026-11-06 05:50 UTC)

Training scheme U55 (run-up from the episode start, train node → end, memory
building trained, ×3 on the last 5 s), 2,000 updates × 12 episodes, on L40S
GPUs; evaluations on A10s, the same 90 worlds. The user stopped the stage to
move to a new direction; three policies were evaluated, the other three
trainings were stopped at about update 1,700-1,800 and never evaluated.

| Policy | Crafting table | Kill sheep | Mine iron ore | Total | Stage A, same arm, seed and trials |
|---|---|---|---|---|---|
| Uniform seed 0 | 0/30 | 2/30 | 2/30 | 4/90 | 2/90 |
| Uniform seed 1 | 0/30 | 0/30 | 2/30 | 2/90 | 2/90 |
| Graph seed 0 | 0/30 | 2/30 | 5/30 | 7/90 | 1/90 |

The new scheme raised success on the same trials (13 vs 5 for these three
policies; sheep 4 vs 0). The graph seed is ahead of both uniform seeds, but it
is one seed, within the uniform seeds' spread (2-4), and mostly iron ore; no
conclusion about the arms. Training cost about $2 per run on L40S (the three
completed: $1.95-2.16); the stopped ones were billed up to the stop.
