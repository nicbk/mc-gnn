# Testing Strategy

Researched: 2026-10-11. Decided: 2026-10-11.

What is tested, how, and where. In ML code the costly failures are silent:
a broadcast shape, a misaligned action, a leaked seed, a reward that never
fires. Tests therefore cover data and model correctness as well as ordinary
units (AGENTS.md, "Verify against intent, by running it"). Tooling follows
[../coding-conventions/python-tooling.md](../coding-conventions/python-tooling.md).

## Decision

- **pytest 9** runs the tests from `tests/`, testing the installed `src/`
  package.
  - pytest-xdist parallelises CPU-only tests.
  - hypothesis is used for pure functions such as action encoding and
    decoding, and graph construction.
- **Three tiers, selected by markers:**
  - **Default, CPU, seconds.** Plain functions behind thin entry points:
    - action encode/decode round trips;
    - frame/action alignment of dataset windows;
    - config hashing (cache keys are stable, and change when any input
      changes);
    - graph construction;
    - policy forward shapes on tiny, randomly initialised models.

    Frozen encoders are replaced by fakes of the right shape. Their
    weights are never loaded in CI.
  - **`sim`** (marked, skipped by default, run with `--runsim`): wrapper
    and benchmark-config tests against the real simulator. The modules use
    `pytest.importorskip("minestudio")`, so a light install skips them.
  - **`gpu`/`slow`** (marked, manual or on Modal): real encoder feature
    extraction, and short training runs.
- **Cheap model checks with known answers:**
  - the policy can overfit one small batch (loss falls towards zero);
  - shape and dtype contracts hold, checked by jaxtyping and beartype
    under pytest;
  - same seed, same result on CPU, seeding `random`, NumPy and PyTorch,
    with deterministic algorithms and seeded DataLoader workers. PyTorch
    documents that results may differ across platforms and devices, so
    the determinism test runs on CPU only.
- **Pre-flight before any paid run.** A paid job is launched only after
  the default tier passes, and the same code path has run locally with a
  tiny config (AGENTS.md, "Shake out problems for free first").
- **Simulator positive control.** Before an evaluation result is trusted,
  a scripted action must make the task's success event fire (see
  [../simulation/simulator-stack.md](../simulation/simulator-stack.md),
  "Measurements"). Success detection seen only returning "no" is
  unverified.
- **CI: GitHub Actions on hosted, CPU-only runners.**
  - The default tier, Ruff, basedpyright and Gitleaks.
  - Actions pinned by full commit SHA.
  - A read-only `GITHUB_TOKEN`; no cloud credentials; the plain
    `pull_request` trigger.
  - `uv sync --locked`, so CI uses the committed lock.
- **Coverage gating is not used.** At this project's scale it costs more
  than it returns.

## Reasoning

- **Markers keep the default suite fast and free, while keeping the
  expensive checks one flag away.** The simulator and GPU tiers are exactly
  where the costly bugs live, so they are run before paid jobs, not
  skipped forever.
- **Fakes for frozen encoders keep CI CPU-only and credential-free.** That
  satisfies the candidate rule that CI can never spend money.
- **The checks with known answers are those AGENTS.md calls for.**
  Overfitting one batch, the positive control and determinism catch whole
  classes of silent failure cheaply.

## Sources

- [pytest markers](https://docs.pytest.org/en/stable/example/markers.html),
  [pytest configuration](https://docs.pytest.org/en/stable/reference/customize.html),
  [pytest reference (`importorskip`)](https://docs.pytest.org/en/stable/reference/reference.html) —
  custom markers, skip-by-default flags, and `exc_type`.
- [pytest-xdist distribution](https://pytest-xdist.readthedocs.io/en/latest/distribution.html),
  [hypothesis](https://pypi.org/project/hypothesis/) — parallel and
  property-based testing.
- [PyTorch randomness notes](https://docs.pytorch.org/docs/2.14/notes/randomness.html),
  [PyTorch testing](https://docs.pytorch.org/docs/2.14/testing.html) —
  deterministic settings, worker seeding, cross-device caveats, and
  `assert_close`.
- [jaxtyping runtime checking](https://docs.kidger.site/jaxtyping/api/runtime-type-checking/) —
  the pytest import hook for shape checks.
- [uv GitHub integration](https://docs.astral.sh/uv/guides/integration/github/),
  [GitHub Actions security hardening](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions),
  [gitleaks-action](https://github.com/gitleaks/gitleaks-action) — SHA
  pinning, read-only token, `--locked`, and secret scanning (no licence
  needed on a personal-account repository).
