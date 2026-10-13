# Research: Coding Conventions

Status: decided (2026-10-11).

Language tooling, style, and code organization for a maintainable, readable,
and extensible research codebase (see
[DESIGN.md](../../high-level-research/DESIGN.md) and
[AGENTS.md](../../AGENTS.md)). Each concern below gets its own decided
topic file.

## Questions To Answer

- Which Python version, package and environment manager, and lockfile, and
  how is the same environment reproduced on rented machines?
- Which formatter, linter, and type checker, and how strict?
- How are tensor shapes, dtypes, and observation/action specs documented
  and, where practical, checked?
- What is the repository layout for environments, models, training,
  evaluation, and scripts, in line with the AGENTS.md rule to manage
  complexity through folder structure?
- What naming, docstring, and comment conventions apply?
- How is the repository packaged so the CS 224W Colab can install it and
  invoke experiments through a small, documented entry point? Per
  DESIGN.md, "Experiment Workflow", the notebook drives experiments and the
  repository holds the tooling, so experiment logic is never copied into
  the notebook.

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [python-tooling.md](./python-tooling.md) — Decided. uv with a
  lockfile and Modal `uv_sync`; `src/` layout with light core dependencies
  and `[train]`, `[gnn]`, `[sim]` extras; Ruff; basedpyright strict;
  jaxtyping shapes checked under pytest; pre-commit with a fast commit
  hook and a full pre-push gate.
