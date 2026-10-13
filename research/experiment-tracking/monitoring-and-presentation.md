# Monitoring and Presentation

Researched: 2026-10-11. Decided: 2026-10-11.

How running jobs are watched, how their cost is known, and how results are
shown in the Colab notebook. Builds on
[run-records-and-caching.md](./run-records-and-caching.md), whose records
are the source of truth.

## Decision

- **No tracking service is required.**
  - Project-owned records, plus pandas tables and matplotlib plots in the
    notebook, are the source of truth.
  - W&B's academic tier (free for students; 200 GB) may optionally mirror
    live training curves. No record or result may depend on it.
- **Two layers of failure alerts, one destination.** The destination is
  ntfy.sh, which is free, needs no account, and takes a plain HTTP POST.
  The topic is random and kept secret in Modal and Colab secrets, because
  "the topic is essentially a password".
  - **Inside the job:** an exception handler marks the record `failed` and
    posts an alert.
  - **Outside the job:** a timed-out container cannot report its own
    death. So the notebook's poller, or a scheduled Modal function, flags
    any `running` record past its deadline.
- **Cost is recorded as an estimate inside each job:** container wall time
  × Modal's published per-second rates for GPU, CPU and memory. Modal's
  billing API is limited to Team and Enterprise plans. The estimates are
  reconciled monthly against the Usage & Billing dashboard.
- **A workspace spend limit is the hard backstop.** Set it in Modal's
  budget settings to cap out-of-pocket spend, about $20 above the $30
  monthly credits, within the $50 ceiling. When it is reached, Modal stops
  workloads that would incur further charges.
  **The user set the limit on 2026-10-11.**
- **Videos:**
  - Rollouts are stored as H.264 (yuv420p) MP4 at low resolution, so they
    play in browsers.
  - The notebook embeds a few curated clips per task (one success and one
    failure) with `IPython.display.Video(..., embed=True)`, not all 270.
  - The notebook is saved with output cells omitted, to stay small.

## Considered Options

- **MLflow:** free hosting only via a Databricks trial; self-hosting is a
  burden.
- **Aim:** last stable release in May 2025; self-hosted.
- **TensorBoard:** works in Colab, but logs would need syncing from the
  Volume.
- **W&B as the source of truth:** convenient, but it puts the record
  inside a tool's state. Kept optional.

## Reasoning

- A two-person, short project needs tables, plots and videos, not a
  tracking server. Keeping records in project-owned files means nothing
  breaks if a free tier changes; W&B's academic storage changed twice in
  2026.
- The two-layer alert design follows from a measured fact: a timeout kills
  the container, so the job cannot report it. The outside check covers the
  case the inside handler cannot (AGENTS.md, "Make silent failures loud";
  the experiment-tracking candidates).
- The spend limit enforces the $50 ceiling at the provider. Code-level
  estimates cannot do that.

## Sources

- [W&B / CoreWeave pricing](https://coreweave.com/forge-pricing),
  [W&B academic plan for students](https://docs.wandb.ai/models/support/academic_plan_student),
  [W&B storage changes (third-party)](https://pricingsaas.com/companies/wandb/diffs/2026W21),
  [`wandb.Video`](https://docs.coreweave.com/ref/python/data-types/video/) —
  tiers, eligibility, storage, video logging.
- [ntfy publishing](https://docs.ntfy.sh/publish/),
  [ntfy pricing](https://ntfy.sh/#pricing) — free use, topic secrecy, and
  message limits (250 per day).
- [Modal timeouts](https://modal.com/docs/guide/timeouts),
  [Modal billing reports](https://modal.com/docs/guide/billing),
  [Modal budgets](https://modal.com/docs/guide/budgets),
  [Modal pricing](https://modal.com/pricing) — the caller sees
  `FunctionTimeoutError`; billing API by plan; the spend limit; per-second
  rates.
- [MLflow Databricks trial](https://mlflow.org/docs/latest/genai/getting-started/databricks-trial/),
  [Aim on PyPI](https://pypi.org/project/aim/),
  [TensorBoard in notebooks](https://www.tensorflow.org/tensorboard/tensorboard_in_notebooks) —
  alternatives.
- [IPython `Video`](https://ipython.readthedocs.io/en/stable/api/generated/IPython.display.html),
  [Colab video playback (fast.ai forum)](https://forums.fast.ai/t/playing-video-in-colab/62034),
  [Colab FAQ](https://research.google.com/colaboratory/faq.html) —
  embedding, codec pitfalls, omitting outputs on save.
