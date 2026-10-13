# Candidates: Testing & QA

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are re-checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall"). Test-runner and other tool choices are left to research.

## Structure

- **Test plain functions directly.** Entry points, framework callbacks,
  simulator wrappers, and data-loader glue stay thin (see
  `coding-conventions/`). The logic they wrap is unit-tested without a GPU,
  a simulator, or framework mocks. A separate integration check confirms
  the wrappers are wired correctly.
- **Decide explicitly, per test tier, what is real and what is faked.** The
  Minecraft simulator is the main case: it is heavy, so state which tier
  launches a real client and which uses a stand-in. Prefer the real
  dependency whenever it is cheap. A stand-in is a second implementation
  to keep consistent.
- **Do expensive setup once and share it.** Examples are loading a model,
  booting an environment, and opening a dataset. Each test is isolated
  cheaply rather than by repeating the setup. A test about the setup itself
  opts out explicitly.
- **Asynchronous outcomes are asserted on the end state** (a checkpoint
  exists, a run's status is `complete`), polled with an explicit timeout.
  Tests do not add special completion signals to the code.

## Mocking External Services

- **Mock where the call actually crosses.** Use in-process interception
  when caller and test share a process. When the call comes from another
  process or container, swap the endpoint by configuration and run a stub.
- **Mock rate-limited or nondeterministic services in automated runs**, e.g.
  model hubs, hosted LLM APIs, and dataset hosts, and state the coverage
  gap that leaves.
- **Stubs validate requests the way the real service does**, so a broken
  call still fails.
- **Keep a few hand-curated fixtures** for small, stable responses. Use the
  real service's sample outputs where available, and skip record-and-replay
  tooling.
- **One mocking mechanism per tier.** A new one is adopted deliberately,
  never ad hoc.
- **Confirm the seam exists in the installed version** before planning
  around it. If it does not, re-derive the seam from where the request
  really crosses, keeping the intent.

## Automated Gate

- **The command used locally to judge the suite matches the automated
  gate's configuration.** Otherwise local-only failures get misread as
  regressions. A separate fast command for iterating on one test is fine.
- **If the repository is hosted on GitHub, CI is GitHub Actions on hosted
  runners.** That means CPU only, so GPU and simulator tests stay local or
  manual.
  - Use the plain `pull_request` trigger, never `pull_request_target`.
  - Pin every third-party Action by full commit SHA, not by tag; tags can
    be repointed to malicious code.
  - CI holds no cloud credentials and cannot launch paid jobs.
- **Secret scanning** (e.g. Gitleaks) is the highest-value security check
  for a repository that may become public. Static security analysis such
  as Semgrep is optional for an experiment codebase.
- **If a slow tier is taken off the gate for speed**, record which tier,
  what covers the gap, and how to restore it.
- **Coverage gating is low priority** at this project's scale. If adopted,
  use a ratchet (coverage may not drop below `main`'s baseline) rather than
  a fixed percentage, which rewards shallow tests.

## Sources

- [GitHub Docs — secure use reference](https://docs.github.com/en/actions/reference/security/secure-use) —
  trigger safety and pinning Actions by SHA.
- [GitHub Docs — GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) —
  hosted runner resources.
- [GitHub Docs — approving workflow runs from forks](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks) —
  outside-contributor approval.
- [Orca Security — Pull Request Nightmare](https://orca.security/resources/blog/pull-request-nightmare-github-actions-rce/) —
  why `pull_request_target` is dangerous.
- [The Hacker News — Trivy GitHub Action compromise](https://thehackernews.com/2026/03/trivy-security-scanner-github-actions.html),
  [GHSA-69fq-xp46-6x23](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23) —
  a real tag-hijack incident, which motivates SHA pinning.
- [appsecsanta — secret scanning tools](https://appsecsanta.com/secret-scanning-tools) —
  Gitleaks among secret scanners.
- [devsecops.ae — Semgrep + Gitleaks pattern](https://devsecops.ae/blog/github-advanced-security-alternative-claude-code-2026/) —
  combining secret scanning with static analysis.
