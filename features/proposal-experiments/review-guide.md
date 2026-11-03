# Review Guide: the Modules Built for the Proposal's Experiments

The user asked to review every module before anything runs (2026-11-03).
This lists what changed, in reading order. Each item says what to check
against the proposal and gives the test that pins it. The decisions and
the agent's interpretations are in [index.md](./index.md).

Each new module is small and does one thing. A changed file names the
proposal's experiments where its new code begins.

## 1. The experiment table

- [`src/mcgnn/proposal.py`](../../src/mcgnn/proposal.py) (new, about 100 lines).
  - **What:** each experiment's arm and view, the evaluation every
    experiment gets, and the registries of trained and evaluated keys.
  - **Check:** the table matches the proposal; `EVALUATION` is 600 ticks,
    sheep and zombie, 30 trials.
  - **Tests:** `tests/test_proposal.py`.

## 2. What each arm reads: the views

- [`src/mcgnn/graphs/views.py`](../../src/mcgnn/graphs/views.py).
  - **What:**
    - `none` (experiment 1) returns no graph;
    - `full_phrases` (experiment 3) is the new `_merge_arguments` at the
      bottom;
    - `full_json` and `commands_json` (experiment 4) are named here and
      applied in step 3.
  - **Check:** the merge rules in `_merge_arguments`' docstring.
  - **Tests:** `tests/test_graph_views.py`, the last four tests.

## 3. The JSON document (experiment 4)

- [`src/mcgnn/graphs/json_document.py`](../../src/mcgnn/graphs/json_document.py)
  (new, about 90 lines).
  - **What:** `document` writes the triples; `token_graph` turns the
    document into token nodes.
- [`src/mcgnn/graphs/tensors.py`](../../src/mcgnn/graphs/tensors.py), in
  `build`.
  - **What:** four lines apply the JSON form after assembly.
- [`src/mcgnn/text_embedding.py`](../../src/mcgnn/text_embedding.py).
  - **What:** `tokens` and `token_vectors` (the tokenizer and the input
    embedding table of the same pinned model).
- **Check:** the document's format and the agent's choices listed in
  `json_document`'s docstring.
- **Tests:** `tests/test_json_document.py`. Its slow test uses the real
  tokenizer and checks that the tokens join back to the document.
- **Measured:** `scripts/json_lengths.py`.

## 4. The arms: GAT and JSON (experiments 4 and 5)

- [`src/mcgnn/qwen_fusion.py`](../../src/mcgnn/qwen_fusion.py).
  - **What:**
    - the module docstring's new paragraphs;
    - `QWEN_ARMS`, `DENSE_ARMS`, `MATCHED_ARMS`;
    - `matched_ffn_width` now takes the arm;
    - in `__init__`, the `GATConv` branch and the JSON arm's position
      embedding;
    - in `_dense`, the two lines adding positions.
  - **Check:**
    - the GAT reads edge labels only through attention (index.md,
      interpretation 4);
    - parameter counts match B's.
  - **Tests:** `tests/test_qwen_fusion.py`:
    - `test_the_gat_reads_an_edge_type_only_where_edges_compete`;
    - `test_the_matched_arms_have_the_graph_transformers_parameter_count`;
    - `test_the_json_arm_reads_token_order_and_arm_a_does_not`.

## 5. Experiment 1's evaluation without Qwen

- [`src/mcgnn/graphs/live.py`](../../src/mcgnn/graphs/live.py), `no_qwen`.
  - **What:** an empty graph for every tick, and no call to Qwen.
- [`src/mcgnn/stages/evaluate.py`](../../src/mcgnn/stages/evaluate.py).
  - **What:**
    - `NO_QWEN` and `uses_qwen`;
    - `_live_graphs` picks `no_qwen` for the `none` view and token vectors
      for a JSON view.
- [`src/mcgnn/modal_app.py`](../../src/mcgnn/modal_app.py), `evaluate`.
  - **What:** no Qwen function is needed, and no Qwen cost is added, when
    the settings are `NO_QWEN`.
- [`src/mcgnn/modal_e5.py`](../../src/mcgnn/modal_e5.py).
  - **What:**
    - `e5_evaluate` passes `NO_QWEN` for the `none` view;
    - `trained_graphs_key` reads the training run's own table;
    - `split_arm` refuses a JSON view without the JSON arm, and the reverse;
    - `e5_graphs` gives a JSON view's tokens their token vectors;
    - `E5_GRAPH_LAYERS` adds the two new arms at 4.
- **Tests:** in `tests/test_live_graphs.py`:
  - `test_without_qwen_every_tick_holds_an_empty_graph`;
  - `test_evaluation_needs_qwen_for_every_view_but_none`;
  - `test_a_json_view_episode_reads_document_tokens_with_token_vectors`.

## 6. Launching, and the second workspace

- [`src/mcgnn/modal_proposal.py`](../../src/mcgnn/modal_proposal.py) (new, about 60 lines).
  - **What:** `train` and `evaluate`, which call E5's functions with the
    table's settings.
- [`scripts/copy_to_workspace.py`](../../scripts/copy_to_workspace.py) (new).
  - **What:** copies a policy and its graph table to the teammate's Volume
    and checks each file's SHA-256.
  - **Checked for free on 2026-11-03:** run on test 1's run, which was
    copied in October, every file read back as "already there".
- [`scripts/run_inventory.py`](../../scripts/run_inventory.py).
  - **What:** reads both workspaces, and counts a copied record once
    (`mark_copies`).

## 7. What every evaluation keeps (index.md, "What each evaluation records")

- [`src/mcgnn/evaluation/worker.py`](../../src/mcgnn/evaluation/worker.py).
  - **What:**
    - `world_state`: the simulator's report at each step;
    - `_Recording`: the lossless frames, saved on a thread;
    - `serve` waits for the saves before it exits.
- [`src/mcgnn/evaluation/agent.py`](../../src/mcgnn/evaluation/agent.py).
  - **What:** `_choice_stats` and `_tick_action`, logged in `_log_step`. They
    draw no random numbers, so sampling is unchanged.
- [`src/mcgnn/stages/evaluate.py`](../../src/mcgnn/stages/evaluate.py).
  - **What:**
    - every trial gets a frames path;
    - `world.jsonl` is written;
    - `results.jsonl` stays as it was.
- **Tests:**
  - `tests/test_worker_recording.py`;
  - the coordinator test in `tests/test_live_graphs.py`
    (`test_evaluation_steps_slots_in_lockstep_and_logs_every_tick`).

## End-to-end check

`tests/test_train.py::test_e5_arms_train_on_annotated_clips_only_without_a_task_token`
trains every arm and view of the table on synthetic features on the CPU.
It is marked slow; run it with `pytest -m slow tests/test_train.py -k e5_arms`.
