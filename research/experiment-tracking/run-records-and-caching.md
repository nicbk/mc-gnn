# Run Records and Result Caching

Researched: 2026-10-11. Decided: 2026-10-11.

How expensive runs are configured, keyed, cached, launched and recorded,
so that the notebook never pays twice for the same result (DESIGN.md,
"Experiment Workflow"; AGENTS.md, "Never pay twice for the same result").
Every result must also carry the record AGENTS.md requires ("A result is
only as good as its record"). Jobs run on Modal (see
[../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)).

## Decision

- **Configs are frozen dataclasses.**
  - One per stage: features, training, evaluation.
  - Named presets live in one module.
  - An ablation is one `dataclasses.replace(...)` away from its baseline,
    and a misspelt field fails loudly.
  - `tyro` may be added later as a command-line front-end; it builds on
    the same dataclasses.
- **Cache key: the SHA-256 of a canonical JSON**, built with `asdict`,
  normalised (tuples to lists, paths to strings, enums to values, NaN
  rejected), and dumped with sorted keys and no whitespace. It covers:
  - the stage's config;
  - the **code tree hash**, `git rev-parse HEAD:src/<package>`: it changes
    with any package source file, but not with docs or notebook edits;
  - the lockfile hash, as the environment fingerprint;
  - the pinned Hugging Face revisions of every frozen model;
  - the dataset manifest hash;
  - the seeds;
  - the upstream stage's key: features, then training, then evaluation.

  Python's built-in `hash()` is never used, because it is salted per
  process.
- **A dirty working tree cannot launch a paid run.** The deployed Modal
  function carries its own code tree hash, and refuses requests whose key
  was computed from a different one. A stale deployment therefore cannot
  write results under the wrong key.
- **Results live on a Modal Volume (v1), one write-once directory per
  key:** `results/<key>/`. It holds:
  - checkpoints;
  - `metrics.parquet`;
  - H.264 MP4s;
  - plots;
  - **`record.json`, written last, as the completion marker.**

  The record holds:
  - the resolved config and the key;
  - the full git commit and the code tree hash;
  - seeds, and data and model revisions;
  - a hash of `pip freeze`;
  - the GPU type;
  - start and end times;
  - the estimated cost;
  - the status, and the traceback on failure.
- **One entry point, `run(config)`, called from the notebook or the
  command line:**
  1. **Hit:** `record.json` exists (read with `Volume.read_file`). Return
     it immediately; re-running a cell is free.
  2. **In progress:** a `running` stub exists. Poll its job with
     `FunctionCall.from_id(...).get(timeout=0)`.
  3. **Miss:** print an estimated cost (stage time table × Modal's
     per-second rates) and the remaining budget (the sum of recorded
     costs). Launch only on explicit confirmation. Then write a `running`
     stub with the call ID, deadline and estimate, and `spawn()` the job.
- **Paid functions run with a hard stop:**
  - `timeout` of about 1.5× the estimate;
  - `retries=0`, because each retry gets a fresh timeout and multiplies
    the cost;
  - `scaledown_window=2`, so idle containers are not billed.
- **The notebook calls deployed functions** (`modal deploy`, then
  `Function.from_name`). It authenticates through Colab secrets. Modal
  functions are never defined inside the notebook, because local and
  remote library versions would have to match.
- **The submission snapshot is public.** A curated copy of `results/`
  (records, metrics, selected clips) is pushed to a public Hugging Face
  dataset repo, pinned by revision. Without a Modal token, the notebook
  reads from that snapshot, so graders can see every result for free.

## Volume I/O (Measured 2026-10-11, Binding)

The Modal Volume (v1, `mcgnn-data`) is **fast for large files and slow per
file**.

| Read pattern | Measured rate | Time for the gate's 5,683 clip files (about 4.5 GB) |
|---|---|---|
| One small file at a time, inside a training container | 0.6 s per file (about 1.4 MB/s) | about 63 min |
| 16 parallel readers, otherwise idle CPU container | about 10.7 files/s (9 MB/s) | about 9 min |
| 64 parallel readers, same container | about 4.1 files/s (3.5 MB/s): *slower*, contention | about 23 min |
| The same files soon after a full read (warm) | 34–44 MB/s | about 2 min |
| One 1 GiB file, fresh container | 735 MB/s | (packed: about 6 s) |

Ignoring this cost a training launch: about $0.74 of two L4s waiting on
reads that would have outrun the 1 h timeout. The rules:

- **No paid GPU stage reads many small files from the Volume.** Anything a
  GPU stage reads in bulk is first packed into a few large files (arrays or
  shards) by a cheap CPU stage. The pattern is `mcgnn.stages.pack`.
- **Parallel small-file reads use about 16 readers, not more.** More readers
  were slower.
- **Writing many small files is acceptable,** for example one file per clip
  as an idempotent resume unit. They are packed before anything reads them in
  bulk. The per-clip feature cache (features/feature-cache) uses shards of
  many clips, not one file per clip.
- **Commit at milestones.** A container that is killed loses its uncommitted
  writes. Modal restarts killed containers even with `retries=0`, so progress
  and attempt markers are committed as soon as they are written.
- **Measure before relying on a rate.** Any new process that moves data
  between a container and the Volume gets a small, cheap measurement of its
  own pattern (file count × size × readers) before it is part of a paid run.
  Cold and warm reads differ about 4×.

## Considered Options

- **Hydra/OmegaConf:**
  - Notebooks must use the Compose API, which loses features.
  - Its global `initialize()` conflicts with re-running cells.
  - Interpolations complicate hashing.
- **pydantic:** validation that is not needed. It still needs sorted keys
  for a canonical hash.
- **fiddle:** last released in April 2024.
- **joblib.Memory, Hamilton:** local-disk caches that miss changes in
  called helper functions, so they return stale results silently.
- **DVC, Metaflow, Snakemake:** git-, CLI- or file-centred workflows that
  neither launch Modal jobs nor ask before spending.
- **`modal.Dict`:** entries expire after 7 days of inactivity. It is not
  a result store.
- **Google Cloud Storage, Google Drive, GitHub:** a second cloud, a small
  shared quota, and file-size limits respectively.
- **Keying on the full git commit** would invalidate every result on any
  documentation edit, which wastes real money. **Keying on hand-picked
  files** would miss helper changes.

## Reasoning

- **The key is the record of what produced a result.** Hashing everything
  that can change the output (config, code tree, environment, model and
  data revisions, seeds, upstream key) is what makes a cache hit safe.
- **Write-once directories with a last-written marker** avoid two
  failures: writers colliding on a Volume with no locking, and a
  half-written result being mistaken for a finished one.
- **A small project-owned `run()` is cheaper than adopting a workflow
  engine.** It does exactly the three things required: look up, estimate
  and confirm, then launch. No existing tool does all three.

## Sources

- [Python `dataclasses`](https://docs.python.org/3/library/dataclasses.html),
  [Python `__hash__` salting](https://docs.python.org/3/reference/datamodel.html#object.__hash__) —
  `replace`, frozen instances, `asdict`, and why `hash()` is unsuitable.
- [tyro](https://brentyi.github.io/tyro/examples/overriding_configs/),
  [Hydra Compose API](https://hydra.cc/docs/advanced/compose_api/),
  [pydantic serialization](https://pydantic.dev/docs/validation/latest/concepts/serialization/),
  [fiddle on PyPI](https://pypi.org/project/fiddle/) — config alternatives.
- [git revisions (`<rev>:<path>`)](https://git-scm.com/docs/gitrevisions) —
  tree hashes of a directory.
- [Hamilton caching](https://hamilton.apache.org/concepts/caching/),
  [joblib caching caveat](https://tpcp.readthedocs.io/en/v2.3.0/_sources/auto_examples/recipies/_01_caching.rst.txt),
  [DVC run cache](https://doc.dvc.org/user-guide/pipelines/run-cache) —
  why existing caches were not adopted.
- [Modal Volumes](https://modal.com/docs/guide/volumes),
  [`modal.Volume`](https://modal.com/docs/reference/modal.Volume),
  [`modal.Dict`](https://modal.com/docs/reference/modal.Dict),
  [Modal pricing](https://modal.com/pricing) — commit and reload
  semantics, `read_file` from outside Modal, Dict expiry, storage price.
- [Modal timeouts](https://modal.com/docs/guide/timeouts),
  [Modal cold start (`scaledown_window`)](https://modal.com/docs/guide/cold-start),
  [`FunctionCall`](https://modal.com/docs/reference/modal.FunctionCall),
  [job queue](https://modal.com/docs/guide/job-queue),
  [deployed functions](https://modal.com/docs/guide/trigger-deployed-functions),
  [Jupyter notebooks](https://modal.com/docs/guide/jupyter-notebooks) —
  hard stops, per-retry timeouts, polling, 7-day result expiry, and
  calling from notebooks.
- [Hugging Face storage limits](https://huggingface.co/docs/hub/storage-limits),
  [Hugging Face downloads by revision](https://huggingface.co/docs/huggingface_hub/en/guides/download) —
  the public submission snapshot.
