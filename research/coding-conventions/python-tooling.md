# Python Tooling and Packaging

Researched: 2026-10-11. Decided: 2026-10-11.

Which tools manage environments, packaging, formatting, linting and types,
and how the repository is packaged. Code runs in three places:
- Modal containers: Python 3.10 for simulator images (MineStudio 1.1.6
  needs it), CUDA PyTorch for GPU images.
- The Colab notebook: Python 3.12, which only installs the repository and
  calls a documented entry point (DESIGN.md, "Experiment Workflow").
- The laptop.

## Decision

- **uv** (0.13) manages the environment, with a committed `uv.lock`.
  - Modal images install from it with `Image.uv_sync(...)`, then add the
    package source with `add_local_python_source`, so code edits do not
    rebuild the dependency layer.
  - CUDA PyTorch comes from a per-platform index in `[tool.uv.sources]`,
    with markers so macOS falls back to PyPI.
  - Before deploying, run `uv lock` and commit; `uv_sync(frozen=True)`
    fails on a stale lock.
- **`src/` layout with light core dependencies and optional extras:**
  - Core: the Modal client, config handling and a thin launcher. This is
    all the Colab notebook installs (`pip install "pkg @ git+…@<sha>"`).
  - `[train]`: PyTorch and training libraries.
  - `[gnn]`: PyTorch Geometric.
  - `[sim]`: MineStudio. It is imported lazily inside functions, never at
    module top level, so a light install works without it.
  - Developer tools go in a `dev` dependency group, not an extra.
- **MineStudio's pins may conflict** with the rest of the lock
  (`av==13.1.0`, `opencv-python==4.8.0.74`, `x_transformers==0.27.1`,
  among others). If `uv lock` fails, declare `[tool.uv] conflicts` or give
  the simulator image its own install, rather than loosening its pins.
  This is settled when the first image is built.
- **Ruff** (0.17) is the single formatter and linter.
  - Rule sets: `E, F, I, UP, B, SIM, C4, PERF, RUF, NPY, PT, TC, D`.
    Docstring rules use the Google convention and are relaxed in tests.
  - `F722` is disabled for jaxtyping shape strings, as jaxtyping's FAQ
    advises.
  - `target-version` is set explicitly, because 0.17 changed the default.
- **basedpyright** (1.40) is the type checker, in strict mode, with a
  baseline if adoption needs one. Astral's `ty` (beta) may run as a
  non-blocking extra.
- **Tensor shapes and dtypes** are written as jaxtyping annotations at
  function boundaries (AGENTS.md, "Code readability and documentation").
  They are checked at runtime by beartype only under pytest, through
  jaxtyping's import hook, not in paid runs. jaxtyping's latest release
  needs Python ≥3.11, so the 3.10 simulator image gets an older version;
  check that this works when the image is built.
- **Hooks: the pre-commit framework.**
  - On commit (fast): Ruff check and format, and Gitleaks.
  - On pre-push and in CI (full gate): basedpyright and the test suite
    (see [../testing-qa/testing-strategy.md](../testing-qa/testing-strategy.md)).
  - prek is a compatible faster drop-in, if hook speed becomes a nuisance.

## Considered Options

- **pip + venv:** no lockfile. Kept only as the Colab install path.
- **Poetry:** works with Modal, but is slower and resolves less well
  across Python versions.
- **Pixi / conda:** good for JDK and system libraries, but the simulator
  images already get those from apt, and pixi ignores uv's sources.
- **Black + Flake8 + isort:** three tools for what Ruff does in one.
- **mypy:** mature, but slower. basedpyright gives strict defaults and
  incremental baselines.
- **lefthook:** does not manage Python tool environments the way
  pre-commit does.

## Reasoning

- Only uv combines four things:
  - first-class Modal support (`uv_sync`, `uv_pip_install`);
  - one lock across Python 3.10 and 3.12;
  - per-platform CUDA indexes;
  - standard `pyproject.toml` metadata that a plain `pip install git+…`
    in Colab can read.
- Light core dependencies keep the notebook install from replacing
  Colab's preinstalled PyTorch, and keep the simulator's heavy
  dependencies out of the notebook.
- One linter and formatter, plus one type checker, follows the candidate
  convention of one tool per job, with a fast commit hook and a full gate.

## Sources

- [Modal `Image` reference](https://modal.com/docs/sdk/py/latest/modal.Image),
  [Modal images guide](https://modal.com/docs/guide/images) — `uv_sync`,
  `uv_pip_install`, `add_local_python_source`.
- [uv releases](https://github.com/astral-sh/uv/releases),
  [uv resolution](https://docs.astral.sh/uv/concepts/resolution/),
  [uv dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/),
  [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/),
  [uv build backend](https://docs.astral.sh/uv/concepts/build-backend/) —
  the universal lock, conflicts, CUDA indexes, extras versus groups, and
  the `src` default.
- [MineStudio on PyPI](https://pypi.org/pypi/MineStudio/json) — MineStudio's
  pinned dependencies.
- [Colab backend info](https://github.com/googlecolab/backend-info) — Colab
  runs Python 3.12 with PyTorch preinstalled.
- [Ruff releases](https://github.com/astral-sh/ruff/releases),
  [Ruff linter](https://docs.astral.sh/ruff/linter/),
  [Ruff rules](https://docs.astral.sh/ruff/rules/),
  [Ruff vs Black](https://docs.astral.sh/ruff/formatter/black/) — version,
  rule sets, and formatter differences.
- [basedpyright docs](https://docs.basedpyright.com/latest/),
  [ty](https://github.com/astral-sh/ty),
  [Astral — ty](https://astral.sh/blog/ty) — type checker status.
- [jaxtyping FAQ](https://docs.kidger.site/jaxtyping/faq/),
  [jaxtyping runtime checking](https://docs.kidger.site/jaxtyping/api/runtime-type-checking/),
  [jaxtyping on PyPI](https://pypi.org/pypi/jaxtyping/json) — `F722`,
  import hook, Python ≥3.11 for the latest release.
- [pre-commit](https://pre-commit.com/),
  [prek](https://github.com/j178/prek),
  [ruff-pre-commit](https://github.com/astral-sh/ruff-pre-commit) — hooks
  and stages.
- [pip VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/),
  [PyPA src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) —
  `pkg[extra] @ git+…@sha`, and why to use a src layout.
