# Workflow and Schedule

Researched: 2026-10-11. Decided: 2026-10-11.

How work is scoped, tracked and committed by two team members, each
directing coding agents, and how the plan works back from the course
deadlines (see
[course-requirements.md](../../high-level-research/course-requirements.md)).
It adapts this category's [candidates.md](./candidates.md) to a short
research project.

## Decision

### Units of Work

- **Two kinds of unit, one folder each, under `features/<slug>/`:**
  - A *feature* is a thin end-to-end slice of code that runs, e.g. "the
    feature cache for one encoder, from download to stored array".
  - An *experiment* is one falsifiable question. Its folder holds the
    experiment report in the format of
    [../documentation-conventions/experiment-reports.md](../documentation-conventions/experiment-reports.md).
- **Files per unit:**
  - `description.md`: what and why.
  - `acceptance.md`: the acceptance criteria, or for an experiment its
    hypothesis, metric, split and seeds.
  - `status.md`: state plus a dated log.
  - `research.md`: links to the decided research it implements.

  Add a `tasks/` subfolder only when a unit needs to be split.
- **Traceability:** a decision a unit needs, but which `research/` has not
  made, is decided there first.
- **Claiming:**
  - Before starting, an agent sets `status.md` to
    `In progress (<member>/<agent>, <date>)`. An in-progress unit is off
    limits to everyone else.
  - Units that run in parallel must touch disjoint files.
  - Each team member owns the units they claim, and only they launch
    paid runs for them.

### Version Control

- **Initialise git now,** with a private GitHub repository under one
  member's personal account. A personal account means the Gitleaks Action
  needs no licence.
- **Never committed:** `.env`, data, features, checkpoints and results.
  Those live on the Modal Volume.
- ~~**Trunk-based development:**~~ **Corrected 2026-11-03 — see below**
  - ~~one short-lived branch per unit, named by its slug and created from
    the latest `main`;~~
  - ~~one git worktree per concurrently running agent;~~
  - ~~squash-merge, so `main` has one commit per unit.~~
- **Commits on `main` follow Conventional Commits**, e.g.
  `feat(policy): …`. A change that invalidates cached features or
  checkpoints is marked breaking.
- **Gates before merging** (before pushing to `main` since 2026-11-03, and
  gate 3 dropped; see below):
  1. The agent self-reviews, including a tiny end-to-end run.
  2. The automated checks pass
     ([../testing-qa/testing-strategy.md](../testing-qa/testing-strategy.md)).
  3. A team member reviews.

  The definition of done is stated once and applies to every unit.

### Schedule (Working Back From the Deadlines)

| Dates | Work | Must exist at the end |
|---|---|---|
| Oct 11–19 | Finish research reviews. Set up the repository and Modal skeleton (config, cache key, `run()`). Build the feature cache for the gate clips | Proposal inputs. **The team writes the proposal by hand (due Oct 20)** |
| Oct 20–Nov 2 | Feasibility gate: V-JEPA 2 vs DINOv2 features, small policies, the VPT-2x reference, 2 tasks × 30 trials online | Go/no-go on the encoder, recorded as an experiment report |
| Nov 2–9 | Foundation baseline trained and evaluated on all 9 tasks | **Milestone (due Nov 10):** a working pipeline and baseline numbers |
| Nov 10–24 | GNN variants against parameter-matched controls, plus ablations (the user's proposals) | **Experiment cut-off: Nov 24.** No new experiments after this date |
| Nov 24–Dec 9 | Reruns for variance; curated videos and figures; public result snapshot; Colab notebook | Material for the blog post. **The team writes the blog by hand (due Dec 10)** |

**The dates are latest-by, not targets (user, 2026-10-11).** The user is
working ahead: the feasibility check is being run on 2026-10-11, to
establish early whether a baseline can be trained to a reasonable policy
within the budget and time.

The schedule is re-planned at each row boundary, decided with the user,
by shrinking scope (fewer variants or tasks) rather than extending dates.

## Reasoning

- **The candidate structure survives, reduced to four files per unit.**
  Experiments become first-class units because research is the output.
- **Squash-merged trunk development with worktrees** is the established
  pattern for several agents working in parallel. Claiming in
  `status.md` keeps two people's agents from duplicating work or paid
  runs.
- **The schedule leaves about two weeks after the experiment cut-off.**
  The team must write the graded prose by hand (AGENTS.md, "Graded
  writing is the team's own"), and reruns need slack.

## Revision (2026-11-03): commit straight to `main`

- **Decision (user, 2026-11-03):** new work is committed straight to `main`,
  with no feature branches.
- **Why:** on 2026-11-02 the user asked to merge every branch into `main` so
  that work continues on a single path. Every branch was merged
  (nicbk/mc-gnn#3).
  - The user approved deleting the two merged branches
    (`claude/loving-galileo-r9fy1x`, `fix/training-loss-prefetch`). The
    cloud session's git access refused the deletion (pushes to `main`
    work), so the user deleted them on GitHub (2026-11-03). `main` is now
    the only branch.
- **What stays:**
  - Conventional Commits on `main`, with a change that invalidates cached
    features or checkpoints marked breaking;
  - nothing secret, and no data or results, in git;
  - before a push: the agent's self-review, including a tiny end-to-end
    run, and the automated checks.
- **No team member's review before a push (user, 2026-11-03):** asked
  whether the third gate should become a review after the push or be
  dropped, the user answered "yes its okay means that you can merge to
  main". An agent pushes to `main` once its own gates pass, without
  waiting for a review.
- **Agent's practice:** pull `main` before starting; push only after the
  checks pass; never force-push `main`.

## Sources

- [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) —
  commit format.
- [Atlassian — trunk-based development](https://www.atlassian.com/continuous-delivery/continuous-integration/trunk-based-development),
  [Augment — git worktrees for parallel agents](https://www.augmentcode.com/guides/git-worktrees-parallel-ai-agent-execution) —
  short-lived branches; one worktree per agent.
- [GitHub Docs — Actions security hardening](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions),
  [gitleaks-action](https://github.com/gitleaks/gitleaks-action) — CI
  secrets posture; no licence needed for personal-account repositories.
- [CS 224W course home](https://web.stanford.edu/class/cs224w/) — the
  deadlines.
- This category's [candidates.md](./candidates.md) — the INVEST sizing,
  spec-driven workflow and Definition of Done sources.
