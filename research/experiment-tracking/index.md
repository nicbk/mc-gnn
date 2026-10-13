# Research: Experiment Tracking

Status: decided (2026-10-11).

A tidy way to organize and record experimental runs, so that baselines and
each experimental iteration can be compared easily (see
[DESIGN.md](../../high-level-research/DESIGN.md)). This category picks the
tooling and layout that satisfy [AGENTS.md](../../AGENTS.md), "A result is
only as good as its record".

## Questions To Answer

- How are run configurations defined, composed, and stored? Candidates
  include config libraries and plain dataclasses.
- What tracking tool, if any, records metrics, artifacts, and rollout
  videos? Self-hosted, hosted free tier, or plain files, and what does each
  cost?
- How is every run tied to its code version, config, seeds, data and
  checkpoint versions, environment, and dollar cost?
- How are runs grouped (by experiment, ablation, or baseline) and compared,
  including variance across seeds?
- How do results flow back from rented machines into the project's records
  and into the Colab notebook that presents them?
- **Result caching.** Per DESIGN.md, "Experiment Workflow", re-running a
  notebook cell must not repeat paid work. How is each expensive result
  keyed (resolved config, hyperparameters, code version, seeds, data and
  checkpoint versions) so that an unchanged request returns the stored
  result? Where are the results stored so the notebook can reach them? How
  is a cache miss turned into a cost estimate and a confirmation prompt
  rather than a silent launch?
- How are rollout videos recorded and stored so the notebook can embed
  them?

## Dependencies

- Report format coordinated with
  [../documentation-conventions/index.md](../documentation-conventions/index.md).

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [run-records-and-caching.md](./run-records-and-caching.md) — Decided. Frozen-dataclass configs; a SHA-256 cache key over config, code
  tree, lockfile, model and data revisions, seeds and upstream key;
  write-once result directories on a Modal Volume; `run(config)` returns a
  hit or estimates cost and asks before launching; a public Hugging Face
  snapshot for graders. **Binding Volume I/O rules** (measured): the
  Volume reads small files slowly and large files fast, so GPU stages read
  only packed files.
- [monitoring-and-presentation.md](./monitoring-and-presentation.md) —
  Decided. No tracking service (W&B optional); ntfy alerts inside
  and outside jobs; cost estimated per job; a Modal spend limit as the
  backstop; curated H.264 clips embedded in the notebook.
