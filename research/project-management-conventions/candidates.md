# Candidates: Project Management Conventions

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are re-checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall"). They are sized for a short course project by a team of two.

## Units of Work

- **A unit is one feature or one experiment.**
  - A *feature* is a thin end-to-end slice that runs, e.g. load data, train
    for a few steps, and evaluate, all at tiny scale. A horizontal layer
    with nothing runnable on top is not a unit by itself.
  - An *experiment* is a single falsifiable question with a fixed metric,
    data split, and seeds.
- **Size by INVEST** (Independent, Negotiable, Valuable, Estimable, Small,
  Testable). "Independent" also means file-disjoint: two units in progress
  at once, possibly by parallel agents, should not edit the same files. If
  they would, re-slice them or run them in sequence.
- **One folder per unit**, at `features/<slug>/`. The slug is kebab-case
  with no date prefix; dates live in `status.md`. A minimal file set:
  - `description.md`: what the unit does and why.
  - `acceptance.md`: the acceptance criteria. For an experiment, these are
    the hypothesis, metric, data split, and seeds.
  - `status.md`: current state plus a dated log.
  - `research.md`: links to the decided research documents the unit
    implements.

  Add `plan.md`, `testing.md`, or a `tasks/<slug>/` subfolder only when a
  unit is large enough to need them. Each file is specific to its unit and
  does not restate its parent's.
- **Traceability is mandatory.** If a unit needs a decision that has not
  been made in `research/`, it is discussed and decided there first, never
  improvised during implementation.

## Claiming and Status

- **The unit folder is the single source of truth** for the unit's content.
  Any tracker or index holds only status and links, never a second copy of
  the plan or criteria.
- **Claim before starting.** An agent checks that `status.md` says
  `Not started`, then sets it to `In progress (<agent/session>, <date>)`. An
  in-progress unit is a hard "do not start" signal to other agents. This
  prevents duplicate work, including duplicate paid runs.
- **Closing is explicit.** `status.md` is set to `Complete` with the date
  and links to results (run IDs, commit). Never rely on automation to do
  that bookkeeping silently.

## Version Control

- **Trunk-based development.** There is a single `main` branch. Each unit
  gets a short-lived branch, created from the latest `main`, named after its
  slug (e.g. `gnn-memory-ablation`), with no `feature/` or `fix/` prefix.
- **Parallel agents work in separate git worktrees**, one per agent, each on
  its own branch, never in a shared checkout. Collisions are avoided first
  by file-disjoint units. If they still happen, the first branch to merge
  wins and the other rebases.
- **Squash-merge**, so `main` has one commit per unit.
- **Large artifacts stay out of git.** Datasets, checkpoints, logs, and
  secrets are tracked elsewhere (see `experiment-tracking/` and
  `compute-infrastructure/`).

## Commit Messages

- **Conventional Commits**: `<type>[(scope)]: <description>`, e.g.
  `feat(policy): add GNN memory encoder` or
  `fix(data): correct frame/action alignment`.
- **Types:** `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`,
  `build`, `ci`, `style`.
- **Scope is optional.** Use an area such as `policy`, `data`, `eval`, or
  `infra`.
- **Breaking changes** are marked with `!` or a `BREAKING CHANGE:` footer.
  A change that invalidates saved checkpoints or preprocessed data counts
  as breaking.
- **Which commits it applies to.** The convention applies to the commit
  that lands on `main`; with squash-merge, that is the squash message.
  Commits on a short-lived branch may be informal.

## Review Gates and Definition of Done

- **Three gates, in order.** Each must pass before the next.
  1. **Agent self-review.**
     - Run the change end to end at tiny scale and look at the outputs.
       Passing unit tests alone does not count.
     - Re-read the diff for bugs and needless complexity. Go deepest where
       a bug would invalidate results: data pipeline, loss or reward,
       evaluation metrics.
     - Check for train/eval leakage, seed handling, and exposure to
       accidental spend.
  2. **Automated checks** (format, lint, type check, fast tests), run by
     one command. A failure blocks handoff.
  3. **Human review.** Does the change match the *intent* of the acceptance
     criteria, and does it fit the experimental design?
- **The Definition of Done is uniform and stated once.** It applies to
  every unit, so units do not restate it:
  - acceptance criteria met
  - tests pass
  - traceable to decided research
  - no regressions
  - conventions followed

  Acceptance criteria are per-unit.
- **Enforce mechanically where it is cheap** (formatters, linters, type
  checks, commit-message checks). Reserve human attention for intent and
  design.

## Sources

- [monday.com — vertical slice](https://monday.com/blog/rnd/vertical-slice/),
  [zenhub.com — vertical slicing](https://www.zenhub.com/blog-posts/vertical-slicing-for-cross-functional-team) —
  thin end-to-end slices as the unit of work.
- [towerhousestudio.com — INVEST](https://towerhousestudio.com/blog/how-to-evaluate-your-user-stories-using-the-invest-criteria/),
  [LogRocket — INVEST](https://blog.logrocket.com/product-management/writing-meaningful-user-stories-invest-principle/) —
  sizing criteria.
- [github/spec-kit](https://github.com/github/spec-kit),
  [GitHub blog — spec-driven development](https://github.blog/ai-and-ml/generative-ai/spec-driven-development-with-ai-get-started-with-a-new-open-source-toolkit/) —
  specify → plan → tasks → implement for agent-driven work.
- [WebProNews — requirements as code](https://www.webpronews.com/requirements-as-code-emerges-to-ground-ai-coding-agents-in-team-decisions/),
  [arXiv 2602.00180](https://arxiv.org/html/2602.00180v1) — agents citing
  settled decisions; traceability.
- [Augment — git worktrees for parallel agents](https://www.augmentcode.com/guides/git-worktrees-parallel-ai-agent-execution),
  [MindStudio — worktrees for parallel coding agents](https://www.mindstudio.ai/blog/git-worktrees-parallel-ai-coding-agents) —
  one worktree per agent.
- [Atlassian — trunk-based development](https://www.atlassian.com/continuous-delivery/continuous-integration/trunk-based-development),
  [Mergify — trunk-based vs Gitflow](https://mergify.com/blog/trunk-based-development-vs-gitflow-which-branching-model-actually-works) —
  short-lived branches off one trunk.
- [anttih.com — squash merge](https://anttih.com/blog/squash-merge-all-the-things/) —
  one commit per unit on `main`.
- [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) —
  commit message format.
- [GitHub changelog — PR titles as squash messages](https://github.blog/changelog/2022-05-11-default-to-pr-titles-for-squash-merge-commit-messages/) —
  where the convention applies under squash-merge.
- [Atlassian — Definition of Done](https://www.atlassian.com/agile/project-management/definition-of-done),
  [AltexSoft — acceptance criteria vs DoD](https://www.altexsoft.com/blog/acceptance-criteria-definition-of-done/) —
  uniform DoD separate from per-unit criteria.
- [GitHub blog — reviewing agent pull requests](https://github.blog/ai-and-ml/generative-ai/agent-pull-requests-are-everywhere-heres-how-to-review-them/) —
  gated review of agent-written changes.
