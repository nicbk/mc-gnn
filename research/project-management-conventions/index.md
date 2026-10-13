# Research: Project Management Conventions

Status: decided (2026-10-11).

How work moves from decided research to scoped units in `features/`, how it
is tracked and committed, and how it lines up with the CS 224W final
project's deliverables and deadlines (see
[course-requirements.md](../../high-level-research/course-requirements.md)).

## Questions To Answer

- Which candidates fit a short course project by a team of two, each
  directing coding agents, and which are too heavy?
- How is work divided between the two team members and their agents,
  so that parallel work does not collide?
- How are experiments planned and tracked, as opposed to code features? An
  experiment has a hypothesis and a result rather than acceptance criteria.
  Coordinate with
  [../experiment-tracking/index.md](../experiment-tracking/index.md).
- Version control: the project is not yet a git repository. When should it
  be initialized? Is there a hosted remote (which decides whether CI and
  pull requests exist at all)? What stays out of version control?
- How does the plan work back from the course deadlines? What must exist
  for the proposal (2026-10-20) and the milestone (2026-11-10), and what
  are the cut-off dates for experiments, so the team has time to write the
  blog post by hand before 2026-12-10?

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [workflow-and-schedule.md](./workflow-and-schedule.md) — Decided.
  Feature and experiment units in `features/<slug>/` with four files;
  claiming via `status.md`; git now (private, personal account),
  trunk-based, squash-merged, Conventional Commits; schedule with an
  experiment cut-off of Nov 24.
