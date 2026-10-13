# Documentation Index

The root of this project's documentation hierarchy. Start here and follow
links only into the documents the current task needs (see
[AGENTS.md](./AGENTS.md), "Documentation hierarchy and limited context").

## Guidelines

- [AGENTS.md](./AGENTS.md) — Binding guidelines for every agent working in
  this project. Read in full before any task.

## Goals

- [high-level-research/DESIGN.md](./high-level-research/DESIGN.md) — What
  the project is for: autonomous Minecraft agents built from pretrained
  perception and reasoning models, with the research focus on the policy and
  the information routing that connects them, under a small personal
  budget plus course Google Cloud credits. Also covers the team (two
  members, who write the graded prose themselves) and the experiment
  workflow (a repository of tooling, driven from a Colab, with expensive
  results cached). As the CS 224W final project, the central question is whether a
  significant graph-based (GNN) component gives a measurable advantage over
  non-GNN baselines. Also defines the workflow below (research, then
  features, then implementation).
- [high-level-research/course-requirements.md](./high-level-research/course-requirements.md) —
  What CS 224W requires: deadlines (proposal 2026-10-20, milestone
  2026-11-10, final 2026-12-10), deliverables (a Medium blog post and a
  Colab that reproduces the results), the grading rubric, and course
  compute credits. External constraints on every category.

## Research

- [research/index.md](./research/index.md) — Researched decisions, one
  folder per category. Decisions recorded here are binding constraints on
  features and implementation.

## Features

- [features/index.md](./features/index.md) — Units of work (features and
  experiments), each with its description, acceptance criteria, status
  and the research it implements.
