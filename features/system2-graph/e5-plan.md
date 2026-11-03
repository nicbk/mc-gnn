# E5 Plan: What Comes Next

The order of the remaining E5 work, agreed with the user on 2026-10-13. The
decided design is in [e5-spec.md](./e5-spec.md); what ran and what it cost
is in [status.md](./status.md). Each paid step still needs its own go-ahead
with a cost estimate (AGENTS.md, "Spending money is a decision"), and each
has its expected outputs written down in `status.md` before it launches.

| # | Step | Cost | Gate before the next | State |
|---|---|---|---|---|
| 1 | **Prompt fixes and a stage 1 check run.** The held item's hotbar letter (named on 18 of 79 ticks without a menu; Qwen wrote "slot" nodes instead), and memories copying prompt text (6 of 115). The run also checks the parser fixes on fresh answers (controller nodes Qwen declares; edges written `{"from": a, "<type>": b}`) | about $0.30 (belief and footage calls only) | its expected outputs, reviewed with the user on the sheets | done (status.md, 2026-10-13) |
| 2 | **Stage 2: 300–500 clips.** Pass levels written from stage 1 before launch (validity, routing coverage, slot naming, footage tracking of the record); 30 random graphs reviewed; recorded clips against simulator rollouts | about $1–1.5 | stage 2's record passes its fixed levels (stage 3 refuses to start otherwise) | done 2026-10-14: every stage-2 gate level passes (JSON answers; the line format was tried and dropped as a regression; status.md) |
| 3 | **30 s windows from the raw VPT segments** (option 3 of e5-design.md, "Window length"), built before the full annotation so they are annotated in the same pass | small (CPU) | windows decoded and checked against their labels | done 2026-10-14: 300 windows cut (261 training, 39 validation; split checked), packed, extracted (44,905 steps) and labelled, about $0.6 (status.md) |
| 4 | **Stage 3: full annotation**, cached per clip, resumable | about $27.8 (quoted about $25) | — | done 2026-10-14: 66,653 ticks (training, validation, windows), gate passed overall; graph table `d0ad0ece0b1d4f53` (status.md) |
| 5 | **System 1**, built in parallel with steps 2–4 on CPU for free from stage 2's output: node text and type words embedded with Qwen3-Embedding-0.6B; the assembled graphs (`graphs/assemble.py`) as tensors on the cached DINOv3 features; arms A, B and C with the rest of the policy shared; the data card and training time on every run | training runs priced when proposed | acceptance criteria decided (`acceptance.md`, E5) before any comparison | started: graph tables, batches, text encoder, arms A/B/C in the policy and train stage; dry run passed (every arm overfits one batch on real features, 2026-10-14) |
| 6 | **Evaluation service and closed-loop rollouts:** Qwen chooses commands live with its command history, System 1 acts; compared with E4-min on sheep and crafting | priced when proposed | the smoke run's expected outputs (status.md) before the full run | done: smoke runs on arm C (2026-10-14); full evaluations of A and B (2026-10-15) and of structure tests 1 and 2 (2026-10-20); arm C never fully evaluated. Results, runs and methods: [e5-results/](./e5-results/index.md) |

## Waiting on the user

- E5's acceptance criteria (proposed in [acceptance.md](./acceptance.md)).
- The agent choices awaiting review ([e5-spec.md](./e5-spec.md), the last
  section).
- The proposal is written, and a new set of experiments for the milestone
  (due 2026-11-10) will run on the newest code and fixes (user, 2026-11-02).
  - The plan was decided on 2026-11-03 and is its own unit:
    [../proposal-experiments/](../proposal-experiments/index.md). Every arm
    there is retrained on the current code, with the corrected loss
    (`3b72750`), so none is compared with the arms in e5-results/.
