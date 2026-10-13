# Research: Testing & QA

Status: decided (2026-10-11).

What is tested, how, and with what tooling. In ML code the commonest
failures are silent: a broadcast shape, a misaligned action, a leaked seed.
Testing here therefore covers correctness checks on data and models as well
as conventional unit tests. See [AGENTS.md](../../AGENTS.md), "Verify
against intent, by running it".

## Questions To Answer

- Which test runner and layout should be used?
- Which sanity checks are standard for this kind of system, and which
  should be automated? Examples: overfitting a single batch, random and
  scripted policy baselines, and frame/action alignment.
- How are environment wrappers and the agent interface tested without
  launching a full Minecraft client, and when must the real client be used?
- How is determinism checked (same seed, same result) where it is expected?
- Which checks gate a paid run? This means a free local smoke test before
  any rented GPU time is spent.

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [testing-strategy.md](./testing-strategy.md) — Decided. pytest
  in three marked tiers (CPU default, `sim`, `gpu`/`slow`); fakes for frozen
  encoders; overfit, shape, determinism and positive-control checks; a
  pre-flight before paid runs; CPU-only GitHub Actions with no secrets.
