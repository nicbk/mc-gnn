# Proposal Experiments: Status

Dated entries, newest last. The canonical plan is [index.md](./index.md).

- **2026-11-03 (plan decided with the user; built and checked locally; $0,
  nothing launched):**
  - **The plan** is in [index.md](./index.md):
    - experiments 1–5 and their (a) ablations, from the proposal;
    - 600-tick evaluations;
    - every arm trained on the current code;
    - $40 of the teammate's credits, the rest the user's.
  - **How the plan was reached.** The quotes, from the old runs' records:
    - all 12 arms the proposal implies, evaluated to 300 ticks: about
      $110–135 (too much, said the user);
    - 9 arms at 300 ticks: about $62–76;
    - 9 arms at 600 ticks: **about $84–98**, which the user chose;
    - training $33–47 in every case. A Qwen evaluation of 60 trials cost
      $5.81 and $6.37 at 600 ticks (E5's structure tests); 54–58% of the
      simulated ticks fall within 300.
  - **Built:** see [review-guide.md](./review-guide.md).
    - Views `none`, `full_phrases`, `full_json` and `commands_json`.
    - The JSON document and its token vectors.
    - Arms `qwen_gat` and `qwen_json`, each matched to B's parameter count.
    - Evaluation without Qwen for the `none` view.
    - The experiment table and its launchers.
    - The copy to the teammate's Volume.
    - The inventory of both workspaces.
  - **Measured (free):**
    - **JSON document lengths** over stage 3's 66,361 training ticks with a
      graph (`scripts/json_lengths.py`):
      - full view: triples mean 259, 99th percentile 528, max 989 tokens
        (objects with keys: 422, 862, 1,494);
      - commands view: mean 71, max 437;
      - hence 2,048 positions: no training document is cut.
    - **The GAT and edge labels:** 38% of Qwen's own edges arrive alone at
      their target (every 5th tick of the full table), where a GAT's
      attention cannot weigh the edge's label (index.md, interpretation 4).
    - **Parameter counts** of the graph module (d 512, 8 heads, 4 rounds):
      - B 36,250,624;
      - A 36,248,584;
      - GAT 36,252,664;
      - JSON 36,247,560.
  - **Checks:**
    - **New tests:**
      - views (`tests/test_graph_views.py`);
      - JSON document (`tests/test_json_document.py`, including a slow
        check with the real tokenizer);
      - arms (`tests/test_qwen_fusion.py`: GAT edge-label property,
        parameter counts, JSON token order);
      - no-Qwen and JSON evaluation paths (`tests/test_live_graphs.py`);
      - the table (`tests/test_proposal.py`);
      - inventory copies (`tests/test_e5_compare.py`).
    - **End to end:** every arm and view of the table trains on synthetic
      features on the CPU (`tests/test_train.py`, slow; 11 passed). This
      needed MineStudio's Python package and its pure-Python dependencies
      installed in the local environment only; nothing was committed for
      them.
    - **Full suite:**
      - Before MineStudio's packages were installed: 308 passed, 7 failed,
        3 skipped. The same 7 failed on the code before these changes, for
        want of those packages.
      - With them: 385 passed, none failed (41 deselected: the slow,
        simulator and GPU tests).
      - Ruff check and format are clean on every changed file.
    - **The copy script, free:** run on test 1's training run, which was
      copied by hand in October, all six files read back as "already
      there" (SHA-256 compared).
    - **The inventory now reads both workspaces:**
      - 129 directories (125 the user's, 4 the teammate's);
      - the teammate's 4 are the October copies, listed as copies and not
        counted;
      - total still $120.66.
  - **Next:**
    - the user reviews the modules (review-guide.md);
    - then, for each paid launch: a quote, its expected outputs written
      here, and the go-ahead.
