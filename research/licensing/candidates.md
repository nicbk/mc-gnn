# Candidates: Licensing

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall"). None of these claims has a source attached yet, so finding one
is part of deciding.

## The Project's Own Licenses

- **Code: Apache-2.0.** It is as permissive as MIT and adds an explicit
  patent grant. A root `LICENSE` file holds the full text, and the package
  metadata declares the SPDX identifier `Apache-2.0`. Copyleft (GPL/AGPL)
  serves no purpose for a small publish-and-share project. Apache-2.0 and
  MIT dependencies combine cleanly either way, so this is a preference, not
  a compatibility requirement.
- **Written content and figures: CC BY 4.0**, kept separate from the code
  license, because software licenses fit prose poorly. The split is stated
  once in the root `LICENSE` or README, not per file. Course or university
  policy on the report may override this.

## Third-Party Material

- **Check every license at its source**, never from memory or reputation:
  the registry's license field, the repository's license metadata, or the
  model or dataset card. Record each dependency, checkpoint, and dataset
  in one table with its license, its role, and any use restrictions.
  Checkpoints and datasets often carry non-OSI or restricted terms, so they
  are audited like code.
- **Copyleft components are flagged individually**, with the usage that
  keeps their obligations off the project's code:
  - AGPL: run unmodified as a separate process or service.
  - LGPL: invoke as an external binary, never vendored or linked.

  Re-check whenever such a component is added.
- **Read each source's attribution terms** and record what is required, and
  in what form. Where a source requires credit "in published materials"
  without mandating wording, one text credit or link in the report
  suffices. Distinguish required attribution from optional citation
  requests, such as a suggested BibTeX entry.
- **Bundled third-party files keep their license text alongside them.**
- **Re-run the audit whenever a dependency, checkpoint, or dataset is
  added**, and re-read the actual license text before publishing.
