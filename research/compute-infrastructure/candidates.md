# Candidates: Compute Infrastructure

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are re-checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall").

## Secrets

- **Never commit secrets**, not even encrypted. Ciphertext in a pushed
  history is permanent exposure: rotating keys or rewriting history does
  not undo it, and forks keep it. This holds even while the repository is
  private, since visibility can change.
- **Secrets live in a git-ignored `.env`** (`chmod 600`), with a committed
  `.env.example` of placeholders. The real values are also kept in a
  password manager as the backup.
- **Credentials that can spend money get extra care.** Prefer scoped or
  short-lived tokens over one permanent all-powerful key.
- **Keys never reach logs, config dumps, run records, or checkpoints.**
  Experiment tooling that records "the full config" must exclude them.
- **Automated CI holds no cloud credentials.** Launching paid jobs stays a
  manual action from the laptop.
- **Rotation is manual and rare:** edit `.env`, then restart whatever uses
  it.

## Reproducible Environments

- **One environment definition, run the same way on the laptop and on
  rented machines.** Local-only settings live in a separate override that
  the remote invocation never loads. With Docker Compose, the automatic
  `compose.override.yaml` does this without a custom switch.
- **Install deterministically from a lockfile.** Copy the manifest and
  lockfile, and install, *before* copying source, so source edits do not
  invalidate the dependency layer. Use a build cache mount for the package
  cache.
- **Use multi-stage images:** a development stage, and a lean runtime stage
  without build tooling.
- **Prefer a glibc base (Debian-slim style) over musl (Alpine).** Compiled
  extensions and prebuilt binary wheels can break on musl, sometimes
  silently. The GPU base image is left to research.
- **Pin third-party images to an exact version tag**, never `latest`.
  Digest pinning is more reproducible but needs upkeep a small team may
  not want.
- **Check that a tool's feature exists in the installed version** before
  designing around it.

## Ephemeral Machines and Results

- **Irreplaceable outputs leave the machine before it is destroyed:**
  checkpoints, logs, configs, and evaluation outputs. Rented instances are
  disposable. Data that can be re-downloaded, such as public datasets, does
  not need backing up.
- **An untested backup is not a backup.** Verify the copy, e.g. with an
  integrity check, and do at least one real test restore. restic, with an
  S3-compatible store, is one candidate tool. Its storage cost must be
  weighed against the budget.
- **Multi-stage pipelines run as chained stages**, one job per stage, e.g.
  download, preprocess, precompute features, train, evaluate. Each stage
  has its own retries.
- **Transient failures** (timeouts, a preempted instance) are retried with
  backoff. **Permanent failures** (a corrupt input) are recorded as
  `failed` with a reason, never retried forever. An optional stage failing
  does not discard earlier results.
- **Keep status in the project's own records**, written at each stage,
  rather than depending on a scheduler's or library's internal state.

## Sources

- [Docker Docs — managing secrets in Compose](https://docs.docker.com/compose/how-tos/use-secrets/),
  [Docker Docs — environment variable best practices](https://docs.docker.com/compose/how-tos/environment-variables/best-practices/) —
  how secrets and environment variables reach containers.
- [Simon Willison — rewriting a repo to remove secrets](https://til.simonwillison.net/git/rewrite-repo-remove-secrets) —
  why history rewrites don't undo exposure.
- [NixOS Discourse — committing encrypted secrets](https://discourse.nixos.org/t/sops-nix-safe-enough-to-commit-id-rsa/34354) —
  the risk of public ciphertext.
- [GitHub Docs — GITHUB_TOKEN](https://docs.github.com/en/actions/concepts/security/github_token) —
  CI needs no stored repository secrets.
- [Docker Docs — multi-stage builds](https://docs.docker.com/build/building/multi-stage/) —
  development and runtime stages.
- [TestDriven.io — faster CI builds with Docker cache](https://testdriven.io/blog/faster-ci-builds-with-docker-cache/) —
  layer ordering and cache mounts.
- [OneUptime — Alpine vs Debian-slim](https://oneuptime.com/blog/post/2026-02-08-how-to-choose-between-alpine-and-debian-slim-base-images/view) —
  musl versus glibc for native dependencies.
- [Chainguard — image digests](https://edu.chainguard.dev/chainguard/chainguard-images/how-to-use/container-image-digests/) —
  tag versus digest pinning.
- [restic — working with repositories](https://restic.readthedocs.io/en/latest/045_working_with_repos.html),
  [pistack.xyz — backup integrity verification](https://www.pistack.xyz/posts/2026-05-11-backup-integrity-verification-restic-borg-borgmatic/) —
  verifying and test-restoring backups.
- [agledger.ai — pg-boss production lessons](https://agledger.ai/blog/pg-boss-production-lessons/) —
  wrapping a job library's internal state behind your own status records.
