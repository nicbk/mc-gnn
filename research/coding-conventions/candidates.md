# Candidates: Coding Conventions

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are re-checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall"). Where a convention depends on a tool, the Python tool is left to
research.

## Comments and Docstrings

- **Comments explain *why*, not *what*.** Write one only when it captures
  something the code cannot:
  - non-obvious reasoning
  - a trade-off
  - an external constraint (a library quirk, a detail from a paper)
  - a workaround

  Test: if deleting the comment would not confuse a future reader, it
  should not exist.
- **Docstrings and comments have separate jobs.** Docstrings are for users
  of an API: behaviour, intent, caveats, and tensor shapes and dtypes.
  `#` comments are for readers of the implementation. Docstrings do not
  restate type hints or parameter names, which would drift.
- **Docstrings are required** on anything used across module boundaries,
  unless its behaviour is evident from its name and types.
- **No commented-out code.** Delete it; version control remembers.
- **TODOs carry a reference**, e.g. `TODO(<unit-slug>): ...`, so they can be
  traced to the work that will resolve them.

## Files and Folders

- **Split on real siblings, not on size.** A module starts as one file. It
  becomes a folder once it gains things that belong beside it: a private
  helper, a sub-part, or its tests. There is no line-count trigger.
- **Colocate by default.** Helpers and tightly coupled parts live next to
  the code that uses them. Whether tests are colocated or kept in a
  top-level tree is owed to `testing-qa/`.
- **Organize by area, not by kind.** Use areas such as environments,
  models, training, evaluation, and launching. A shared layer holds only
  code used by more than one area.
- **Promote to shared code on the second consumer**, not speculatively
  before it.
- **Thin entry points.** Command-line scripts, launch handlers, and
  framework callbacks pass straight through to plain, importable, testable
  functions.
- **Keep generated files apart from hand-written ones.** Generated files
  are never hand-edited.
- **One package, one repository.** Areas are separated by folders, not
  by multi-package tooling. That tooling adds overhead with no benefit for
  a two-person team, and splitting later is a mechanical refactor.
- **Config is validated once, at startup**, so bad config fails fast rather
  than mid-run on a rented GPU. A committed `.env.example` documents every
  environment variable; the real `.env` is git-ignored. Secrets rules are
  in `compute-infrastructure/`.

## Formatting, Linting, and Types

- **Prefer one tool for formatting and linting**, with one config file,
  over a combination of tools and plugins. The linter should include
  bug-catching rules, not just style.
- **Enforce in two layers:** a fast auto-fix on changed files at commit
  time, plus a full project-wide check that is the real gate, because
  commit hooks can be bypassed. Generated code is excluded.
- **Strict static typing as the baseline.** Skip any flag that is widely
  reported as high-friction for little gain. Avoid `Any`; narrow unknown
  values instead.
- **Type-check everything that runs**, including experiment and launch
  scripts and tests, not only the library code.
  Strictness only binds the files the checker is given.

## Naming and Imports

- **One casing rule per kind of identifier**, applied uniformly and
  following the language's standard norms. Constant casing is for true
  module-level constants only.
- **Don't encode the type in a name.**
- **Names must be safe on case-insensitive filesystems.** Code moves between
  a macOS laptop and Linux machines, so never rely on two names that differ
  only in case.
- **Re-export modules only at stable public boundaries.** Never use wildcard
  re-exports.
- **Imports are grouped from most foreign to most local:** standard library,
  third-party, project-absolute, then relative. Sort within each group. Use
  relative imports for nearby code and absolute imports for distant code.
- **Make the safe form the default.** Heavyweight import-time side effects
  should be impossible by structure rather than avoided by vigilance. An
  example is importing GPU-only or simulator-only dependencies in code that
  runs on the laptop.

## Functions

- **Extract a function for readability alone** when it names one cohesive
  concern and genuinely shortens a long function, e.g. a training or
  evaluation loop. Don't extract when following the jump costs more than
  it saves. There is no numeric threshold.
- **Return a named structure** for three or more values, or whenever
  positional order is not self-evident. Positional tuples are fine only
  for an obvious pair.

## Sources

- [Google TypeScript style guide](https://google.github.io/styleguide/tsguide.html) —
  doc comments versus implementation comments, required docs on exported
  APIs, no restating types, `TODO(ref):` form. These principles are
  language-independent; the guide's syntax is not.
- [Coding Horror — code tells you how, comments tell you why](https://blog.codinghorror.com/code-tells-you-how-comments-tell-you-why/),
  [hostilefork — what vs why in commenting](http://blog.hostilefork.com/what-vs-why-in-commenting/) —
  the why-not-what rule.
- [Josh Comeau — file structure](https://www.joshwcomeau.com/react/file-structure/),
  [Robin Wieruch — folder structure](https://www.robinwieruch.de/react-folder-structure/) —
  colocation and promoting to shared code on the second consumer.
- [falldowngoboone — avoiding premature abstractions](https://www.falldowngoboone.com/blog/how-to-avoid-premature-abstractions-in-react/) —
  no speculative extraction.
- [devtoolsguide — linting and formatting](https://www.devtoolsguide.com/linting-and-formatting/) —
  a commit-time hook plus a full check as the real gate.
- [TkDodo — please stop using barrel files](https://tkdodo.eu/blog/please-stop-using-barrel-files) —
  restraint with re-export modules.
- [dev.to — naming conventions that scale](https://dev.to/adarshasnah/kebab-case-filenames-and-pascalcase-classes-naming-conventions-that-scale-7dp) —
  case-sensitivity hazards across operating systems.
