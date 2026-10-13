# Budget Plan

Researched: 2026-10-09. Decided: 2026-10-11.

How compute is paid for over the **whole project**. $50 is a hard ceiling
for total spend (DESIGN.md, "Compute"), not an allocation. The target is to
spend as little as possible, ideally single-digit dollars, by doing
everything that fits on free compute. All costs below are **estimates**.
They are replaced by measured costs as runs happen (AGENTS.md, "Record
what each run actually cost").

## Free Compute First

| Source | What it offers | Caveats |
|---|---|---|
| Kaggle notebooks | ~30 GPU-hours per week (T4 or P100, 16 GB), sessions up to 12 h, Linux runtime | Quota is not published and floats; check account settings. Outputs must be saved before the session ends |
| Colab free tier | T4, sessions up to 12 h | Usage limits fluctuate; may be downgraded to CPU at busy times; 90-minute idle timeout |

Each of the two team members has their own account on each, which roughly
doubles the free hours.

Team members' own machines are also free compute, for the simulator and
possibly the small models (see
[../simulation/simulator-stack.md](../simulation/simulator-stack.md)). Free
notebook GPUs are not used as remote model servers for a local simulator,
because Colab's free tier forbids distributed workers and unrelated web
services.

## Phases, Free Where Possible

| Phase | Plan | Expected paid cost |
|---|---|---|
| Smoke test | Install MineStudio (Java 8 and Xvfb via apt) in a free notebook. Time steps and resets; run the VPT checkpoint on two benchmark configs | $0. ~$1 on a spot VM only if free runtimes cannot run the simulator |
| Feasibility gate | Cache V-JEPA 2 and DINOv2 features for ~5–10 h of clips, train two small policies, run 2 tasks × 30 trials, all on free GPUs | $0 |
| Data | Fetch only the needed event windows; cache features in free sessions; keep features (not video) in free storage | $0 |
| Training | Small policies on cached features, on free T4/P100 sessions with checkpointing | $0 |
| Evaluation | 300–500-step episodes, about 110k steps and 270 resets per model. Full passes run on a Modal container (L4, 8 cores, 32 GB, about $1.45/h): 4 reused simulators in parallel, measured at 5.5 s per reset and 107 steps/s combined, so roughly 30–40 min per pass (estimate). The laptop would need about 7 h per pass | ~$0.75–1.00 per model pass; ~$8–12 for about 10 models plus reruns, within Modal's $30/month included credits |
| Reasoning model | Qwen3.5-4B (default) fits a free 16 GB GPU. Qwen3.5-9B runs on Kaggle's free dual T4 or quantised on one GPU. Qwen3.6-35B-A3B (A100 80GB) only as an optional comparison | $0; ~$2–5 only if the Qwen3.6 comparison is run |
| **Expected total** | | **~$10–20** of usage, against a $50 ceiling. Most of it is covered by Modal's $30/month included credits, so out-of-pocket spend should be near $0 |

## Paid GPU Provider

**Google Cloud GPUs are unavailable (checked 2026-10-09).**
- Both of the user's projects (`mc-gnn` and the older `cs224n-487802`)
  have a global "GPUs (all regions)" quota of 0.
- An increase request for `mc-gnn` was refused immediately, citing too
  little billing-account history.
- Regional L4 and T4 quotas are 1, but the global 0 overrides them.
- `mc-gnn` also has a global CPU quota of 12 vCPUs.
- Google Cloud therefore remains usable, with course credits, only for
  CPU-only jobs of up to 12 vCPUs.

**Paid GPU work moves to RunPod (proposed).** A Community Cloud RTX 3090
pod gives 24 GB of GPU memory, 16 vCPU and 125 GB of RAM for $0.22/h:
- more CPU and memory for simulator instances than `g2-standard-16`;
- less than half the price;
- no quota approval;
- the job runs as a Docker container with root, so Java 8 and Xvfb
  install as they did in the smoke-test image.

It is paid from personal money, not course credits, and counts against
the same $50 ceiling.

**To verify on first use:**
- whether RunPod has a built-in run-time limit, equivalent to Google
  Cloud's `--max-run-duration`; otherwise an in-container `timeout` that
  stops the pod;
- the minimum deposit;
- community-host reliability.

**Revised 2026-10-11: Modal is now the preferred provider; RunPod is the
fallback.**
- Reports of RunPod reliability problems were found: status-page incidents
  in 2026, and users reporting GPUs in error states and unavailable
  machines.
- Modal's free plan gives $30 of compute a month (the user has since
  upgraded the plan), with L4 at about $0.80/h. It is driven by API, so
  jobs launch from the laptop or the notebook, and each function's
  timeout is a built-in hard stop.
- The open question, whether Modal's sandboxed runtime runs Java with Xvfb
  and OpenGL, was answered **yes** by a CPU-only smoke test on 2026-10-11
  (see
  [../simulation/simulator-stack.md](../simulation/simulator-stack.md),
  "Measurements").
- A GPU container passed on 2026-10-11 (L4; VPT inference 11–13 ms per
  step). Modal requires a payment method on file for GPU functions, and
  one has been added; usage draws on the included credits first.
- Measured caveat: a fresh simulator per episode costs ~70 s of reset,
  more than the episode itself. The ~30–45 min evaluation-pass estimate
  assumes simulators are reused across episodes and run in parallel.
  Both are still to be confirmed.

No deposit has been made on RunPod.

## Paid Prices, for When Free Is Not Enough

These come from a third-party price index; verify at launch time.

| Machine | GPU | Spot $/h (min–avg) |
|---|---|---|
| `c2d-highcpu-8` | none (8 vCPU, 16 GB) | 0.03–0.10 |
| `c2d-highcpu-16` | none (16 vCPU, 32 GB) | 0.06–0.20 |
| `g2-standard-8` | 1× L4 24 GB (8 vCPU, 32 GB) | 0.39–0.56 |
| `g2-standard-16` | 1× L4 24 GB (16 vCPU, 64 GB) | 0.53–0.76 |
| `g2-standard-32` | 1× L4 24 GB (32 vCPU, 128 GB) | 0.80–1.15 |
| `a2-ultragpu-1g` | 1× A100 80 GB | 1.97–2.72 |

H200 and B200 come only as 8-GPU machines (around $85/h on demand for
H200), so they are not used.

## Rules

- **Free compute first.** A paid launch must say why free compute is not
  enough, as well as what it costs (AGENTS.md, "Ask before every paid
  launch").
- **Free sessions end without warning.** Checkpoint training, and write
  every cached feature and result to persistent storage as it is produced.
  That is also what makes "never pay twice" work.
- **Shrink scope before spending.** If something does not fit for free, the
  first options are fewer variants or a smaller encoder. Paying is decided
  with the user.

## Sources

- [Free cloud GPUs in 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits),
  [GMI Cloud — free GPU options](https://www.gmicloud.ai/en/blog/best-free-gpu-cloud-options-for-ai-startups-and-researchers),
  [Hivenet — Colab GPU limits](https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations) —
  Kaggle and Colab free-tier quotas and session limits (third-party;
  Kaggle's quota is unpublished).
- [RunPod pricing](https://www.runpod.io/gpu-cloud/pricing) — per-pod
  GPU, vCPU, RAM and Community/Secure Cloud prices (RTX 3090: 16 vCPU,
  125 GB, $0.22/h Community).
- [usagepricing.com — Modal](https://usagepricing.com/blueprint/modal),
  [budgetforge — Modal pricing](https://www.budgetforge.dev/tools/modal-pricing-2026) —
  $30/month free plan credits; L4 at about $0.80/h.
- [Compute Engine resource quotas](https://docs.cloud.google.com/compute/resource-usage) —
  global versus regional GPU quotas.
- [gcloud-compute.com](https://gcloud-compute.com/a3-highgpu-1g.html)
  (`g2-standard-8`, `g2-standard-32`, `a2-ultragpu-1g` pages) — spot price
  ranges.
- [GCP accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized) —
  H200 and B200 sold as 8-GPU machines.
- [JARVIS-VLA rollout scripts](https://github.com/CraftJarvis/JarvisVLA/tree/main/scripts/evaluate) —
  episode caps used for the evaluation estimate.
