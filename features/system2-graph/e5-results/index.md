# E5 Results: Graph Structure Against Full Attention, and Two Structure Tests

- **Dates:** runs 2026-10-14 to 2026-10-20; this record 2026-11-02.
- **Status:** concluded for these runs; **preliminary** (one training seed
  per arm, one evaluation each).
- **Runs:** the table in "Setup"; every run of the project is in
  [../../run-inventory/](../../run-inventory/index.md).
- **Generated tables:** [comparison.md](./comparison.md)
  (`scripts/e5_compare.py`). **How every number and video is made:**
  [methods.md](./methods.md). The dated history of these runs is in
  [../status.md](../status.md) (2026-10-14 to 2026-10-20).

## Question and hypothesis

Fixed before any run (acceptance.md, E5, 2026-10-13; the structure tests by
the user on 2026-10-15, e5-spec.md, "Structure tests"):

- **Structure claim (S2):** does a graph module reading Qwen's graph along
  its edges (B, graph transformer) beat a plain transformer reading the same
  nodes with full attention (A), when both have the same parameters?
  - Supported if B or C beats A by more than the spread over at least two
    seeds, on the held-out tasks; otherwise reported as "no advantage from
    structure".
- **General (S2):** on a mob held out of training (the zombie), does the
  best arm's success have a 95% interval that excludes 0?
- **Structure tests** (user's rule):
  - **Test 1:** A's module over the commands only, each command merged with
    its arguments into one phrase ("turn camera left slow"). If it matches
    B, the commands are enough and Qwen is only steering.
  - **Test 2:** B's module over the command subgraph only (heads, argument
    nodes, their edges; the screen linked to each command). If it
    approaches B, the commands suffice, but separate nodes and structure
    help.

## Setup

**Shared by every arm:**
- **Data:**
  - DINOv3 ViT-L features of the gate extraction plus the kill supplement
    (extracts `b9ddf4c6…`, `812311e6…`, `5f1cae0f…`);
  - 10,119 training clips, 1,390 validation (held-out players), 325 held
    out;
  - **zombie clips excluded from training**, so the zombie is a held-out
    task.
- **Training:**
  - 12 epochs, batch 64, learning rate 3e-4, seed 0;
  - 16-step windows, joint camera head, 4 rounds of message passing;
  - about 60.5M parameters (A's feed-forward widened to B's count);
  - H100.
  - All four trained **before** the training-loss fix (`3b72750`).
    Checked: each record's `code_tree` hash is reproduced by a commit that
    predates the fix (status.md, 2026-10-19).
- **Qwen:**
  - Qwen3.5-9B at revision `c2022362…`, vLLM 0.30.0, instruct decoding, on
    its own H100.
  - The same prompts, parser and schema in all four evaluations (checked
    2026-11-02). The graph-code fingerprint differs between A/B
    (`abd53980…`) and the tests (`4d0ee97a…`) only by the view code the
    tests need (`graphs/views.py`, the view argument in `live.py` and
    `tensors.py`).
- **Evaluation:**
  - 30 trials per task, each in its own world (the same worlds for every
    arm);
  - 600-tick (30 s) episodes, with successes within the published 300-tick
    cap reported from the same trials;
  - no command history, 8 simulators, evaluation seed 0.
  - A and B also played the crafting table; the tests did not.

**The arms** (`modal_e5.E5_TRAINED`, `E5_EVALUATED`):

| Label | Arm | Module | Reads | Training key | Best val. loss* | Train $ | Evaluation key | Eval $ (Qwen) | Evaluated |
|---|---|---|---|---|---|---|---|---|---|
| A | `qwen_dense@4` | plain transformer (full attention) | full graph, edges ignored | `2a143a4f…` | 5.938 | 3.20 | `ff72c14a…` | 9.70 (6.77) | 2026-10-15 |
| B | `qwen_transformer@4` | graph transformer along Qwen's edges | full graph | `1f9e2401…` | 5.577 | 6.10 | `991c680a…` | 10.15 (7.08) | 2026-10-15 |
| test 1 | `qwen_dense:phrases@4` | plain transformer | commands as phrases | `df3a4a01…` | 5.665 | 2.74 | `4a65b2ef…` | 5.81 (4.07) | 2026-10-20 |
| test 2 | `qwen_transformer:commands@4` | graph transformer | command subgraph | `5d10ba44…` | 5.569 | 5.43 | `797a121e…` | 6.37 (4.46) | 2026-10-20 |

\* Validation graphs carry hindsight commands (written from the player's
own actions), so these losses are not evidence about the policies; only the
evaluations are.

- **Arm C** (`qwen_gcn`, mean aggregation) was trained at 2 rounds
  (`de276ca1…`) and only smoke-tested. It was never fully evaluated.

### Comparability

- All four arms share data, training settings, seed, Qwen, the evaluation
  harness and the worlds. They differ only in the graph module and in what
  part of the graph it reads.
- Arms trained on the current code (with the loss fix) are **not**
  comparable with these four unless all are retrained with it.

## Results

**Successes within the 600-tick budget** (Wilson 95%):

| Task | A | B | test 1 | test 2 |
|---|---|---|---|---|
| sheep | 12/30 (0.25–0.58) | 17/30 (0.39–0.73) | 8/30 (0.14–0.44) | 12/30 (0.25–0.58) |
| zombie (held out) | 7/30 (0.12–0.41) | 15/30 (0.33–0.67) | 15/30 (0.33–0.67) | 10/30 (0.19–0.51) |
| both | 19/60 | 32/60 | 23/60 | 22/60 |
| crafting table | 0/30 | 1/30 | not played | not played |

**Within the published 300-tick cap:** sheep A 8, B 15, test 1 8, test 2 10;
zombie A 7, B 8, test 1 13, test 2 7 (of 30 each).

**Paired exact McNemar** (worlds only one arm won; within 600 ticks):

| Pair | Sheep | Zombie | Both |
|---|---|---|---|
| A vs B | 4 / 9, p = 0.27 | 3 / 11, p = 0.057 | 7 / 20, p = 0.019 |
| test 1 vs B | 2 / 11, p = 0.022 | 7 / 7, p = 1.0 | 9 / 18, p = 0.12 |
| test 2 vs B | 2 / 7, p = 0.18 | 6 / 11, p = 0.33 | 8 / 18, p = 0.076 |
| test 1 vs A | 4 / 8, p = 0.39 | 12 / 4, p = 0.077 | 16 / 12, p = 0.57 |
| test 2 vs A | 5 / 5, p = 1.0 | 7 / 4, p = 0.55 | 12 / 9, p = 0.66 |

Within the cap, no pair differs at 0.05. Every pair, both budgets, and the
lists of worlds are in [comparison.md](./comparison.md).

**Behaviour** (sheep and zombie trials; definitions and caveats in
methods.md):

| Measure | A | B | test 1 | test 2 |
|---|---|---|---|---|
| trials with an inventory press | 30/60 | 9/60 | 11/60 | 18/60 |
| attack share when Qwen says "attack" | 0.57 | 0.47 | 0.60 | 0.50 |
| attack share otherwise | **0.23** | 0.13 | 0.13 | 0.06 |
| sheep on screen, failed trials | 0.68 | 0.67 | 0.75 | 0.55 |
| zombie on screen, failed trials | 0.56 | 0.65 | 0.64 | 0.70 |

## What the videos show

Clips and overview images are on the Volume under `reports/e5-videos/`, one
folder per pair (`B_vs_A`, `A_vs_test1`, `B_vs_test2`, `test1_vs_test2`).
`scripts/e5_videos.py` regenerates them (methods.md). Each finding below
comes from a handful of worlds; where a measure over all trials was
checked, it is given.

- **B against A** (B won, A lost: 9 sheep and 11 zombie worlds; both have
  video on sheep 0, 4 and zombie 0, 1, 3, 5):
  - **A swings when not told to:** it digs into the ground (sheep 0), hits
    a cow (sheep 4) and mines into stone (zombie 0).
    - Over all trials: attack share without an "attack" command, A 0.23
      against B 0.13.
    - Inventory presses: A 30 of 60 trials, B 9.
  - **A is killed by the zombie** on zombie 1 and 3 (chat: "MineRLAgent0 was
    slain by Zombie"). The game respawns it, so this never shows in the
    success counts. Not counted over all trials (methods.md, "Not
    automated").
  - **Seeing the target is not the difference on sheep:** on failed trials
    Qwen sees the sheep as often for A as for B (0.68, 0.67). On sheep 4, A
    ends up next to a sheep and still does not kill it.
  - **Hypothesis (agent's, untested):** B's action node receives messages
    only along typed edges (commands → action, screen → target object),
    where A's attends to every node and patch at once. That routing could
    make B's actions follow the commands more closely and its stray actions
    rarer. A free check would be to look at which nodes A's attention
    weights.
- **A against test 1** (A won, test 1 lost: 8 sheep worlds, 1, 2, 8, 14, 15,
  19, 23, 27; all have video):
  - Test 1 usually finds animals but does not commit to the sheep:
    - it hits a pig (1);
    - it passes a sheep it is facing (8, 15, 23);
    - it digs into the ground (2, 15);
    - it opens the inventory (27).
  - **Hypothesis:** test 1 reads only the commands ("attack", "walk
    forward"). No node names the sheep, and no E5 arm has a task token. The
    zombie walks up to the player, so "attack what is in front" works there,
    which fits test 1 equalling B on zombie (15/30).
- **B against test 2** (B won, test 2 lost: 7 sheep worlds, 0, 1, 5 with B
  video, 17, 24, 25, 29 with test 2's only):
  - B wins these fast: 6 of 7 by tick 130.
  - Test 2 loses the sheep after first contact. On 0 it hits the sheep about
    tick 60, the sheep runs, and it never reacquires it.
  - It is stuck in the inventory on 4 of the 7 (0, 1, 17, 24), and wanders,
    digs or falls into water or a cave on the rest.
  - **It obeys "attack" as B does** (0.50 against 0.47 over all trials), so
    the gap is not obedience.
  - **Hypothesis:** B's belief graph names the sheep and links it from the
    screen and from the subgoal into the command. Test 2 reads only "attack"
    and "walk forward", so once the sheep leaves view nothing it reads says
    what to look for.
  - **Qwen is imperfect too:** on sheep 0 at tick 50, Qwen's beliefs (unread
    by test 2) say "sheep died" while it is alive.
- **Test 1 and test 2 on a world both won** (zombie 11): both approach the
  zombie, keep it centred and hit it repeatedly; no exploit (test 1 in 81
  ticks, test 2 in 176).

## Conclusion

- **Structure claim: not established.**
  - B beats A on every task, and pooled over sheep and zombie the paired
    difference is significant (20 against 7 worlds, p = 0.019).
  - But that pooled test was not fixed in advance, the per-task tests are
    not significant, and the pre-registered criterion needs at least two
    seeds. There is one.
  - Within the published cap, A and B are close on zombie (7 against 8).
    B's zombie advantage comes after tick 300.
- **General: met for B.** Zombie, never trained on: 15/30 within 600 ticks
  (0.33–0.67) and 8/30 within the cap (0.14–0.44). Both intervals exclude 0.
- **Structure tests:**
  - Neither test reaches B (pooled 23 and 22 of 60, against 32).
  - By the user's rule, the commands alone are not enough (test 1). The
    command subgraph's structure without the beliefs does not recover B's
    advantage (test 2).
  - So B's advantage, if real, needs the belief nodes. Both tests also score
    at or above A, which has the beliefs but no edges. That suggests the
    structure over the beliefs matters; no run isolates it directly.
- **Cost:** about $49.50 by the records for these eight runs (four trainings,
  four evaluations). Modal's October bill for the whole project is in
  [../../run-inventory/](../../run-inventory/index.md).

## Open

- A second training seed of A and B (the structure claim's own test).
- Counting deaths by the zombie in every trial (methods.md).
- Arm C's full evaluation.
- B's videos beyond trial 5 (a replay, about $1 per trial).
