# Research: Compute Infrastructure

Status: decided (2026-10-11).

Where training and inference jobs run, how they are launched, and what they
cost. Per [DESIGN.md](../../high-level-research/DESIGN.md), the budget is a
small personal budget plus course Google Cloud credits, with total spend
capped at $50 for now. Every experiment must still train on the cheapest
reasonable configuration. Experiments are invoked from the Colab
notebook (DESIGN.md, "Experiment Workflow"), and expensive jobs go out only
after explicit confirmation.

## Questions To Answer

- How much do the course credits cover? On what terms (expiry, eligible
  services), and how are they linked to a project and to Colab?
- Which Google Cloud GPU types and regions are available to the team, and
  what quota must be requested? Quota approval "can take a few days", so it
  is requested early.
- What does each GPU type cost on demand versus spot/preemptible? For each
  job type (feature precomputation, policy training, evaluation with
  simulators), which configuration gives the lowest cost *per experiment*
  in reasonable wall-clock time? Can CPU-heavy simulation run on cheaper
  non-GPU machines?
- How is a job submitted from the notebook or the laptop with a cost
  estimate and a confirmation step? How are hard time and cost caps
  enforced, and how is teardown verified?
- How do code, data, and checkpoints get to the machine, and how do results
  come back? What do storage and egress cost?
- How are secrets (cloud credentials, model-hub tokens) stored and passed
  to jobs without being committed, logged, or exposed in a shared notebook?
- What can run for free (the laptop, a free Colab runtime) for smoke tests
  and small evaluations?

## Dependencies

- Result caching, so that paid work is never repeated, is decided in
  [../experiment-tracking/index.md](../experiment-tracking/index.md). Job
  submission here must consult that cache before asking to spend.

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [budget-plan.md](./budget-plan.md) — Decided. Free compute
  first (Kaggle and Colab free tiers, two accounts each). Expected total
  ~$10–20 of usage (mostly covered by
  Modal's included credits) against a $50 ceiling for the whole project. Paid GPU work on
  Modal, with RunPod as fallback (Google Cloud GPU quota refused); paid compute only where free
  tiers fall short (e.g. an optional Qwen3.6 comparison); no
  8-GPU H200/B200 machines.
- [modal-from-cloud-session.md](./modal-from-cloud-session.md) — How-to.
  Making Modal work from a Claude Code cloud session: install
  `modal[api-proxy-support]` (the session's HTTPS proxy) and map the
  environment's `MODAL_API_TOKEN_*` keys, for either account, to
  `MODAL_TOKEN_*`.
