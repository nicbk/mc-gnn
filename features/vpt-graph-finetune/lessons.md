# What Experiments 1–7 Established (2026-11-04)

The evidence the new direction ([index.md](./index.md)) builds on. Every
number is from the evaluation records (60 trials: 30 sheep, 30 zombie,
600-tick episodes, the same worlds for every arm, one training seed each;
details in [../proposal-experiments/status.md](../proposal-experiments/status.md)).

## Results

| Exp | What it was | Sheep | Zombie | Total /60 |
|---|---|---|---|---|
| 1 | DINOv3 patches only (GPS over 577 tokens), no graph, no task | 7 | 26 | 33 |
| 2 | graph node + edge tokens, global attention, no connectivity | 13 | 14 | 27 |
| 2a | 2, commands only | 13 | 11 | 24 |
| 3 | 2, each command merged with its arguments into one phrase | 17 | 18 | 35 |
| 3a | 3, commands only | 14 | 14 | 28 |
| 4 | the graph as one JSON document of triples | 14 | 21 | 35 |
| 5 | 2 + message passing (GINEConv) + structural encodings | 12 | 14 | 26 |
| 5a | 5, commands only | 12 | 16 | 28 |
| 6 | vision only through the graph, temporal links, 50% command dropout | 0/4 | 0/4 | stopped after 8 |
| 7 | vision GPS + graph GPS over beliefs only (RWSE channels), summed | 0 | 7 | 7 |

E5's arm B (TransformerConv along Qwen's edges) against arm A (a dense
transformer) was 32 vs 19 (paired p = 0.019), but **the user judged it
misleading (2026-11-04)**: arm A was a weaker baseline than the proposal's
re-done baselines 1–3, and against those, B (32) is level. B also ran on older
code (before the loss fix, without the CLS token).

## What the user observed in the rollout videos (user, 2026-11-03/04)

- Every arm that kills simply attacks whatever mob is nearby; when the target
  leaves the view and other mobs are in frame, those get attacked instead. No
  arm selects the tasked mob.
- Neither experiment 1 nor 3 follows a mob that moves quickly or leaves the
  view, nor recovers when the player moves past it. Experiment 1's zombie
  score comes from spamming attack with basic tracking while the zombie walks
  up to the player: little turning, no chasing.
- Experiment 6 walks around and hits random things, not recognising mobs.
- Experiment 7 simply does not walk (not explained by the inventory: outside
  menus it still pressed forward on about 4% of steps). Unexplained; no bug
  was found (live graphs as healthy as experiment 5's; same code path; its
  validation loss equal to experiment 1's).

## Findings, and how sure each is

1. **The training data teaches attacking.** 10,119 clips, 15.3 h; the 4.8 s
   kill clips end at the kill, so they show the last approach and hits; chasing
   and searching are mostly in the 261 windows of 30 s, which the sampler
   under-uses (2.6% of samples for 14% of the footage; not fixed, user
   2026-11-03). *Fact (counts); its effect on behaviour is the user's and the
   agent's reading.*
2. **The training commands leak the answer.** They are written from the next
   second's footage and the game's record of keys; at evaluation Qwen chooses
   them without seeing ahead (early sample: exact agreement 1 tick in 100).
   Commands-only arms equal full-graph arms. *Fact (how they are made);
   that the arms rely on them is a well-supported reading.*
3. **Graph structure did not help on these tasks.** 5 vs 2: 26 vs 27. The
   likely reason: the graphs are small and unambiguous (one mob, one subgoal),
   so a set of node and edge-word tokens already says everything. Structure
   is needed only when two same-kind nodes differ only by what they connect
   to (which location belongs to which mob; which item goes in which slot).
   *A reading, consistent with the known-answer test in
   `tests/test_fabrics.py`; the frequency of such ambiguity in the graphs has
   not been counted.*
4. **Merging attributes into their node helps a set model** (experiment 3's
   phrases; the user calls this valid). A structure test must give the set
   baseline that merging too.
5. **Vision needs its direct path** (experiment 6), and removing commands
   without a substitute removes movement (experiment 7).
6. **Validation loss does not predict play.** Experiment 7's leak-free
   validation loss (6.082) was about experiment 1's (6.098); it killed 7 mobs
   against 33.
7. **Per-world unions of two arms measure luck, not complementary skill**: the
   observed unions equal what independent trials predict. (An agent's error,
   2026-11-04, withdrawn.)

## Costs

- The user's estimate of the total so far, both workspaces, credits and
  personal money: **about $200** (2026-11-04). Not yet reconciled against the
  bills.
- An evaluation (measured on experiment 7's record): **$8.78**, of which Qwen
  on an H100 **$6.13 (70%)**; Qwen was busy **3,403 s of the 4,706 s run
  (72%)**, 1,672 calls in batches of up to 8. The simulators wait while Qwen
  answers. Experiment 1's evaluation, with no Qwen: $0.81.
- Trainings: graph arms $3.0–4.3; experiment 1 $15.27; 6 $6.98; 7 $9.62.
