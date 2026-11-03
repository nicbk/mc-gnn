# Run Inventory

Every paid stage of the project writes `record.json` last, as its
completion marker (`runs.write_record`), into its result directory on a
`mcgnn-data` Modal Volume: the user's, or since the proposal's experiments
also the teammate's (features/proposal-experiments, "Budget"). [runs.md](./runs.md) lists all of them, one
row per run, and [runs.jsonl](./runs.jsonl) keeps each record's config and
scalar summary. Both are **generated** by
[`scripts/run_inventory.py`](../../scripts/run_inventory.py) from the
records themselves, never retyped, so they cannot drift from what ran.

    uv run --no-sync python scripts/run_inventory.py features/run-inventory

It reads each workspace's keys from the environment (`MODAL_API_TOKEN_ID` and
`MODAL_API_TOKEN_SECRET`, and the same names ending `_2` for the teammate's),
and skips a workspace whose keys are not set. A run copied to the teammate's
Volume for an evaluation there (`scripts/copy_to_workspace.py`) is listed as
a `copy` and not counted twice.

It only reads (free). Rerun it after every batch of paid runs and commit the
result with the runs' status entries. A cloud session needs the setup in
[modal-from-cloud-session.md](../../research/compute-infrastructure/modal-from-cloud-session.md).

## State at 2026-11-02

- **125 result directories:** 106 complete runs, 19 directories without a
  record.
  - The 19 are runs that failed or were stopped before writing their
    record; the dated entries in each unit's `status.md` say why.
  - They are kept, not deleted: a stopped stage resumes from them.
- **By stage** (records' own estimates):

  | Stage | Runs | Estimated $ |
  |---|---|---|
  | evaluate | 30 | 42.81 |
  | train | 19 | 38.23 |
  | e5_annotate (Qwen writes the training graphs) | 19 | 33.20 |
  | extract (DINOv3 features) | 6 | 5.33 |
  | everything else (targets, pack, prepare, windows, samples, graph tables, …) | 32 | 1.09 |
  | **total** | **106** | **120.66** |

- **Against Modal's bill** (`modal billing summary --for "last month"`,
  read 2026-11-02):

  | Workspace | Compute | Storage | Credits applied | Billed |
  |---|---|---|---|---|
  | `nicbk` (the user's), October | $148.68 | $8.74 (free allowance) | −$80.00 | **$68.68** |
  | `koa-lanakila-chang` (the teammate's), October | $0.02 | $0.00 | −$0.02 | $0.00 |

  - The bill's $148.68 is $28 above the records' $120.66. The difference is
    work that writes no record here: failed and stopped runs (the 19
    above), the probes (Volume folders `probes/`, `pilot/`, `checks/`),
    image builds, and idle containers.
  - The bill is the authority for spend; the records are for attributing
    it to runs.
  - The user's earlier spending was outside Modal (about $50, user,
    2026-10-16); that has no record here.

## Gaps against the record standard (AGENTS.md, "A result is only as good as its record")

- **E5's own stages** (`e5_sample`, `e5_annotate`, `e5_graphs`,
  `e5_legibility`, in `modal_e5.py`) write a smaller record: no key, status,
  resources, environment or code-tree hash. The code is identified only by
  the hashes in their configs (`engine_code`, the annotation's settings).
  The inventory reads what they have (key from the directory, cost and
  seconds from the summary). **Not fixed here:** it means editing paid
  stages, so it is left for the user to decide.
- **No git commit in any record:** Modal containers have no `.git`, so
  `git_commit` is always empty. The `code_tree` hash identifies the code;
  to find the commit, hash the tree at candidate commits
  (`runs.code_tree_hash`), as done for the loss-fix check
  ([system2-graph status, 2026-10-19](../system2-graph/status.md)).
