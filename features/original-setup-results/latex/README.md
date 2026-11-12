# LaTeX Results Tables

Parent: [../index.md](../index.md). `results-tables.tex` holds the report's results tables, and `training-cost-table.tex` the
training runs' GPU, time and estimated cost (from each training record, with the report's arm names).

- **Contents:** E5's results and paired tests, proposal experiments 1–5a's results and paired
  tests, the full pairwise matrix, and the arms table.
- **Generated, never hand-edited:** generated on 2026-11-12 from each evaluation run's stored
  per-trial results, and compile-checked with pdflatex.

## Regenerate

1. `compute_results.py <dir>`
   - Reads E5's `outputs/e5/<arm>/results.jsonl` and the proposal's
     `<dir>/proposal_eval/<exp>/results.jsonl`, fetched from the Volume with the evaluation keys
     in `src/mcgnn/proposal.py` (`EVALUATED`).
   - Checks that every arm has sheep and zombie trials 0–29 with no duplicates.
   - Computes Wilson intervals and exact McNemar tests with `mcgnn.evaluation.stats`.
   - Writes `tables_out.json` and `pairs_out.json` into `<dir>`.
2. `write_tables.py <dir> results-tables.tex` turns those into LaTeX.

**Preamble the tables need:** `booktabs` and `amsmath` (for `\text` in the arm symbols).

**Arm symbols:** these follow the report draft's notation. `E_rev,2a` (experiment 5a) is not
named in the draft yet.
