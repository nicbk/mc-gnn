# Costs of the Original Setup

Parent: [index.md](./index.md).

- **Source:** Modal's own billing, read 2026-11-11 with `modal billing report` per app for each
  workspace. **The bill is the authority.** Run records' estimates are only for attributing
  spend to runs ([../run-inventory/](../run-inventory/index.md), regenerated 2026-11-11).
- **Workspaces:** `nicbk` (yours) and `koa-lanakila-chang` (your teammate's).

## By app (billed compute)

| Period | Workspace | App | What ran there | Billed |
|---|---|---|---|---|
| October | yours | `mcgnn` | feasibility gate, shared stages (prepare, extract, pack, labels, supplement) | $15.34 |
| October | yours | `mcgnn-s2` | System 2 E0–E4 | $29.90 |
| October | yours | `mcgnn-e5` | E5 (annotation, trainings, evaluations) | $101.62 |
| October | yours | probes and checks (`mcgnn-probes`, `-qwen-pr…`, `-groundi…`, `-target-…`, `mc-gnn-vpt-gp…`, `-sim-ch…`, `-pilot`, `-watch-p…`, `-minest…`, `-volume-…`) | one-off checks | $2.06 |
| | | | **October total, yours** | **$148.92** |
| October | teammate's | `mcgnn-e5`, `mcgnn-access-c…` | access checks | $0.02 |
| November 1–11 | yours | `mcgnn-proposal` | proposal experiments 1–7 (trainings, CLS stage, tables, experiments 1 and 6 evaluations) | $76.42 |
| November 1–11 | teammate's | `mcgnn-proposal` | evaluations of 2, 2a, 3, 3a, 4, 5, 5a, 7 | $61.26 |
| November 1–11 | teammate's | `mcgnn-e5` | — | $0.04 |

**Original setup** (gate, E0–E5, proposal experiments 1–7), billed:
$148.92 + $0.02 + $76.42 + $61.26 + $0.04 = **$286.66**.

- Earlier spending outside Modal: about $50, with no record here (run-inventory/index.md).
- Not counted above: the later directions (app `mcgnn-gct` $37.08, `mcgnn-crafting` $23.21,
  `mcgnn-waypoint` $1.54, `mcgnn-situati…` $0.50, `mcgnn-image-t…` $0.69, all in your November
  bill).

## By experiment (run-record estimates and logged spend)

| Experiment | Cost | Basis |
|---|---|---|
| Feasibility gate | about $14.56 cumulative at its last entry | the gate's status log |
| E0 | about $0.5 | targets, SAM 2 calibration |
| E1 | about $12.8, plus about $4.3 for a first launch on bad targets | the status log |
| E2 + E2b | about $0.26 + $0.33 | the status log |
| E3 | about $1.5 (stopped) + $0.24 | the status log |
| E4-min | about $10.7 (spend went from about $34.5 to about $45.2) | the status log |
| E5, eight trainings and evaluations | about $49.50 | records |
| E5, Qwen annotation of training graphs | $33.20 | 19 records |
| Proposal trainings | $64.87 (1–5a: $48.27; 6: $6.98; 7: $9.62) | records |
| Proposal evaluations | $103.77 on the teammate's records; 1: $0.81; 6: no record | records |
| Proposal CLS stage + graph tables | $3.46 + $1.63 | records |

- **The teammate's evaluation records overstate.** They count from the first attempt's start,
  waiting included. Their billed total is $61.26, against $103.77 by the records.
- **Wasted spend recorded in the proposal runs:**
  - trainings that died at start, about $1.20;
  - experiment 4's crash, about $2;
  - DINOv3 licence refusals, $0.38;
  - trials lost to the resume bug, about $5;
  - 2a's full rerun, about $6.
