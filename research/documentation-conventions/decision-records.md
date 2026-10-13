# Decision Records

Researched: 2026-10-09. Decided: 2026-10-09.

How a research decision is written down in `research/`. Every other
category's documents use this format, so it is decided first (see
[../index.md](../index.md), "Suggested Order").

## Decision

- **Adopt a lightweight Architecture Decision Record (ADR)**, in this order:
  1. `# Title Case Heading`
  2. A `Researched: <date>. Decided: <date>.` line. `Decided:` reads
     `pending user review` until the user confirms.
  3. An intro paragraph stating the question, with links to prerequisite
     decisions
  4. `## Decision`: bullets, each with its lead phrase in bold
  5. `## Reasoning`: why, tied to project constraints (see
     [DESIGN.md](../../high-level-research/DESIGN.md) and
     [course-requirements.md](../../high-level-research/course-requirements.md))
     or to AGENTS.md principles
  6. `## Sources`: one bullet per real, linked URL, with what it supports
- **Optional `## Considered Options`**, placed before `## Reasoning`, when
  real alternatives were weighed. List each option with its main pro and
  con, so the rejected path does not have to be re-researched.
- **Say where a choice came from.** Reasoning states plainly when a choice
  is the user's judgement rather than something derived from sources.
- **Category `index.md`:**
  - `# Research: <Category>`
  - A `Status:` line: `not started`, `in progress, N/M`, or
    `decided (<date>), N/M`
  - An intro paragraph
  - `## Questions To Answer`, while any remain open
  - `## Topics`, as `[file.md](./file.md) — Decided. <summary>.` entries
- **Revisions are visible, never silent.** Strike the superseded claim
  (`~~...~~`) with a pointer, `**Corrected <date> — see below**`. Then add
  `## Revision (<date>): <what changed>`, stating the evidence behind the
  change.
- **Empirical claims are checked by measurement where it is cheap.** This
  covers claims about a library's, simulator's, or provider's behaviour.
  If the claim cannot be measured yet, the decision says so and names when
  it will be checked.
- **Boundaries, not cross-edits.** A decision that depends on an undecided
  category says what is owed to it, and does not decide on its behalf.
- **Capabilities over tools** where the tool is incidental, e.g. the
  coding-agent harness. Concrete tools go in a labelled, non-binding note.
- **Formatting:** Title Case headings, relative markdown links, prose
  wrapped at about 80 characters (by convention, not tooling).
- **Scope:** this format is for decisions only. User-facing documentation
  (a README, how-to-reproduce instructions) follows the Diátaxis split
  instead. Experiment write-ups have their own format, in
  [experiment-reports.md](./experiment-reports.md).

## Considered Options

- **Michael Nygard's original ADR.** Title, Status, Context, Decision,
  Consequences. Close to the adopted format, but it has no slot for
  sources, which this project requires ("Research over recall").
- **MADR 4.0.0.** Lean, and its optional sections let short decisions stay
  short. Its full template (decision drivers, per-option pros and cons,
  confirmation, YAML front matter) is more ceremony than a short course
  project needs. Its "Considered Options" section is borrowed, as optional.
- **No fixed format.** Rejected: decisions become hard to scan, and missing
  sources are not visible.

## Reasoning

- The format is a known pattern (ADR) rather than a bespoke one, so it is
  recognisable to anyone, human or agent, who has seen ADRs.
- Mandatory sources make "Research over recall" checkable: a decision
  without them is visibly unresearched.
- The time budget ([../index.md](../index.md), "Time Budget") favours the
  smallest format that still records why. Optional sections are added only
  where they earn their place.
- The `pending user review` state follows AGENTS.md, "Discuss before
  executing". Agents research and draft; the user decides.

## Sources

- [MADR](https://adr.github.io/madr/) — the current MADR template (4.0.0,
  2024-09-17); which sections are required and which optional.
- [pyvista-wasm — use MADR](https://pyvista-wasm.readthedocs.io/en/latest/decisions/0000-use-markdown-architectural-decision-records.html) —
  optional sections let short decisions stay short.
- [JabRef — use MADR](https://devdocs.jabref.org/decisions/0000-use-markdown-architectural-decision-records.html) —
  the alternatives usually weighed (Nygard, Y-statements, formless).
- [Michael Nygard decision record template](https://github.com/joelparkerhenderson/architecture-decision-record/blob/main/locales/en/templates/decision-record-template-by-michael-nygard/index.md) —
  the original ADR sections.
- [Cognitect — Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) —
  the original ADR proposal.
- [diataxis.fr](https://diataxis.fr/start-here/) — documentation types for
  user-facing docs.
