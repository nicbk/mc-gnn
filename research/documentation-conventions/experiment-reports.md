# Experiment Reports

Researched: 2026-10-09. Decided: 2026-10-09.

How an experiment is written up. The project's final graded artifact is a
blog post plus a Colab that reproduces its results (see
[course-requirements.md](../../high-level-research/course-requirements.md)).
The team writes the blog post by hand. Experiment reports are the internal
record it draws on, so they should produce its material (results, tables,
figures, gameplay video) as a by-product rather than leaving it to be
reconstructed at the end.

## Decision

- **One report per experiment**, i.e. per falsifiable question. A rerun or
  a small tweak gets a new run entry in the existing report, not a new
  report.
- **Sections, in order:**
  1. **Header:** title, dates, status (`planned`, `running`, `concluded`),
     and links to its runs (the run-record format is owed to
     [../experiment-tracking/index.md](../experiment-tracking/index.md)).
  2. **Question and hypothesis:** the one question, the expected outcome,
     and what result would count against it. These are written *before*
     any run.
  3. **Setup:**
     - the code version
     - benchmark tasks and data split
     - the baseline being compared against
     - the one variable being changed (AGENTS.md, "Change one thing per
       comparison")
     - the metric
     - seeds and trials
     - how significance is judged
     - the estimated cost
  4. **Log:** dated entries for observations, anomalies, and changes of
     plan, while the experiment runs.
  5. **Results:**
     - a table with spread across seeds, not just the best case
     - figures, each with an informative caption
     - at least one rollout GIF or video where agent behaviour matters
  6. **Conclusion:** whether the hypothesis was supported, what that does
     and does not show, the actual cost, and the next question if any.
     Negative results are concluded and kept like positive ones.
- **Reports are internal records, not drafts of the blog.** Agents may
  write them (see AGENTS.md, "Graded writing is the team's own"). They
  supply the blog's raw material, not its prose. Figures and videos are
  saved as files next to the report, at a quality the blog and the
  notebook can use unchanged.
- **Where reports live** depends on how units of work are organized, so it
  is owed to
  [../project-management-conventions/index.md](../project-management-conventions/index.md).
  The format above does not depend on the location.

## Reasoning

- Writing the hypothesis and setup before the run is what keeps the
  comparison honest. It fixes the metric and seeds before results can
  influence them (AGENTS.md, "A result is only as good as its record").
- The rubric's "insights + results" criterion asks for multiple
  well-executed analyses (ablations, architecture comparisons, subsets).
  Its "figures" criterion asks for captioned figures integrated into the
  text. Reports in this shape are those analyses, already written up.
- A dated log is the cheapest way to keep anomalies and dead ends. Those
  are what stop a later run from repeating them.
- "One question per report, new run for a tweak" keeps reports few and
  comparable, which fits the time budget.

## Sources

- [skills.sh — ML experimentation](https://skills.sh/ericmjl/skills/ml-experimentation) —
  one testable hypothesis per experiment, a new run for a tweak, a running
  journal of observations, and a report with methods, results, and
  conclusion.
- [UT Austin CS 391L — experimental ML paper template](https://www.cs.utexas.edu/~mooney/cs391L/paper-template.html),
  [Cornell CS 478 — report format](https://www.cs.cornell.edu/courses/cs478/2006sp/project/CS478_ReportFormat.htm) —
  the standard experiment/results/discussion structure, with the
  discussion judging the hypothesis.
- [CS 224W project instructions](https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit?usp=sharing),
  [CS 224W rubric](https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit?usp=sharing) —
  the blog's audience, its figure and analysis criteria, and Colab
  reproducibility.
