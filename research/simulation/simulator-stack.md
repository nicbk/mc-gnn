# Simulator Stack

Researched: 2026-10-09. Decided: 2026-10-11.

Which Minecraft simulator runs evaluation rollouts, where it runs, and how
gameplay video is produced for the Colab notebook and the blog (DESIGN.md,
"Experiment Workflow"). Constrained by
[../benchmarks/task-suite.md](../benchmarks/task-suite.md).

## Decision

- **MineStudio (CraftJarvis, MIT) on the MineRL 1.0 engine (Minecraft
  1.16.5).** It provides several things in one toolkit:
  - VPT's original keyboard/mouse action space;
  - the VPT, STEVE-1, GROOT and ROCKET checkpoints;
  - the VPT contractor data already converted to its format;
  - task configs;
  - an MP4 video recorder;
  - a prebuilt engine downloaded from Hugging Face, which avoids MineRL's
    fragile Gradle build.
- **Version chosen by the smoke test, then pinned.** The candidates are the
  stable PyPI release (1.1.6 as of 2026-10-09, Python 3.10) and the v2
  alpha (v2.0.0 branch at a pinned commit, Python 3.10–3.12). v2 adds BC/PPO training, a
  verified-exact VPT replay and the new video recorder, but it is alpha
  with Chinese-language documentation.
- **Rollouts, including the remaining smoke tests, run on rented cloud
  machines** (user decision, 2026-10-09). These are Modal containers
  (preferred since 2026-10-11, after the smoke test passed there) or
  RunPod GPU pods as the fallback, because Google Cloud GPU quota was
  refused. CPU-only Google Cloud spot VMs remain an option where no GPU
  is needed (see
  [../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)). A VM costs cents to under a
  dollar per pass (see
  [../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)),
  and unlike a laptop it does not depend on staying in one place.
  - Every machine gets a hard limit. On Google Cloud that is
    `--max-run-duration` with `--instance-termination-action=DELETE`.
    On Modal it is the function timeout. On RunPod, the equivalent is to
    be verified on first use.
  - The team's own machines and free notebooks remain optional extras.
  - Use one setup script, installing MineStudio, OpenJDK 8, Xvfb and
    FFmpeg, that runs on any Linux runtime. A Docker image built from it is
    used for VMs.
  - The engine is downloaded at runtime. It is never baked into a
    published image.
  - The presentation notebook displays cached results and MP4s. It reruns
    nothing unless parameters change.
- **Team members' own machines are a free host for the simulator,** if the
  smoke test shows MineStudio runs on them.
  - **Linux machines with older NVIDIA GPUs** (e.g. GTX 970, 4 GB) match
    MineStudio's validated platform. They can run one or two instances
    with CPU or GPU rendering, which makes them the first choice for
    evaluation rollouts. Running the *models* on those GPUs is not assumed:
    their 4 GB of memory, and current PyTorch support for that GPU
    generation, must be checked.
  - **The Apple M1 Pro (16 GB)** is outside the validated platforms. It
    would run under x86 emulation in Docker, or natively with an x86
    Java 8 under Rosetta.

  Two set-ups:
  - **All local:** the simulator, the frozen encoder and the policy on the
    machine's GPU, with a 4-bit Qwen3.5-4B. Free, but limited to about two
    simulator instances by 16 GB of memory, so evaluation runs for hours.
  - **Simulator local, models on a paid GPU VM:** the simulator sends
    observations to a model server, as JARVIS-VLA's own evaluator does
    with its vLLM server. Free Colab and Kaggle GPUs are **not** used as
    that server: Colab's free tier forbids "distributed computing workers",
    web services unrelated to interactive notebook use, and remote proxies.
- **Video:** record a fixed subset of evaluation episodes per model as MP4,
  stored beside the run's results so the notebook can embed them.
- **Fallbacks, in order:**
  1. MineRL 1.0.2 directly: the same engine and data, but a fragile
     install.
  2. Craftium: fast, installs from pip, no X server, no EULA question, but
     no demonstration data.
- **Minecraft EULA, conservatively.** Each team member owns a Java Edition
  licence. Use is non-commercial, and the engine jar is never
  redistributed. Gameplay video is shared under Minecraft's usage
  guidelines. This is not legal advice. Raise any doubt with course staff.

## Smoke Test (Go/No-Go by About 2026-10-17)

Each item is meant to run free; a spot VM (about $1) is the fallback:

1. Run the setup script locally first, which is free: on the M1 Pro in
   x86 Docker or natively under Rosetta, and on any Linux machine a team
   member has. Then try a free Kaggle or Colab session. Use a spot VM only
   if all of these fail.
2. Run the simulator with a speed-test callback. Time 1,000 steps and one
   reset.
3. Run 1, 2, 4 and 8 instances on one VM. Log steps per second, memory and
   CPU.
4. Run 50 reset/step cycles under a watchdog, to measure how often a known
   reset hang occurs (MineStudio issue #23).
5. Run the VPT checkpoint on two of the benchmark's released task configs
   (e.g. `mine/mine_stone` and `kill/kill_zombie`) for a few seeds. Confirm
   the initial inventory, the reward event, the step cap, and the video
   recording all behave as the configs specify.
6. Confirm the game waits for the agent: insert an artificial delay into
   the policy, and check that the recorded episode is identical in game
   ticks.
7. Try the Craftium wheel in Colab (ChopTree, 1,000 steps, sync mode), so
   the fallback is known to work.

Results go into an experiment report and decide the version pin and the
go/no-go.

## Measurements

### 2026-10-09: Apple M1 Pro, x86 Docker Under Rosetta (Items 1–2)

**Setup:**
- Ubuntu 22.04 (amd64), Python 3.10, OpenJDK 8, Xvfb with Mesa software
  rendering.
- **MineStudio 1.1.6 from PyPI**, newer than the 1.1.4 the research found.
- PyTorch 2.8.0 CPU.
- Docker VM with 10 CPUs and 8 GB of memory; one simulator instance.

**Results:**
- **Engine:** downloaded in 20 s (444 MB, `mcprec-6.13.jar`).
- **First reset:** 76 s, including game launch and world generation.
- **Steps:** 1,000 random `env` actions ran at **18.3 steps/s**, with
  224×224 observations.
- **Second reset:** 26 s.
- **Rendering verified from saved frames:** the world, hand, hotbar and
  health bar, and the inventory screen with its crafting grid (opened by
  the random actions).
- **The `info` fields used for scoring are present:** `craft_item`,
  `mine_block`, `kill_entity`, `inventory`, `is_gui_open`, `mobs`,
  `voxels`, and others.

**Defects found:**
- MineStudio 1.1.6 imports `psutil` without declaring it as a dependency.
  It must be installed explicitly.
- When the Python process fails under `xvfb-run`, the wrapper does not
  exit. Runs therefore need an outer `timeout` and unbuffered output, or
  a crash looks like a hang.

**Harmless log noise:** a missing narrator library, Realms authorisation
failing (offline), a missing OptiFine texture, and no audio device.

**VPT inference, same container, CPU, 8 threads, 128×128 input:**
- `foundation_model_1x` (71M parameters): 46 ms per step.
- `rl_from_early_game_2x` (248.5M): 120 ms per step.

Only the foundation model exists at 1x; the task-tuned checkpoints are 2x
or 3x.

**Implication:**
- The M1 Pro can host the simulator for free, at about a third to a half
  of the reported native Linux speed.
- With the 2x policy, one step costs about 175 ms (simulator plus policy).
  A 300–500-step benchmark episode then takes about 1–1.5 min plus a
  ~25 s reset. That is fine for smoke tests.
- A full evaluation pass (9 tasks × 30 trials) would take about 7 h on
  one instance. The project's own models need a GPU for the frozen
  encoder anyway. Full passes therefore belong on a GPU VM (see
  [../compute-infrastructure/budget-plan.md](../compute-infrastructure/budget-plan.md)).

Items 3–7 are still to run.

### 2026-10-11: Modal, CPU-Only Container (Items 1–2)

**Setup:** the same timing script and packages in a Modal image (Ubuntu
22.04 with Python 3.10, OpenJDK 8, Xvfb, Mesa, MineStudio 1.1.6 plus
`psutil`, PyTorch CPU). The container had 4 physical cores and 16 GB, no
GPU, and a 30-minute function timeout as the hard stop.

**Results:**
- **Image build:** about 5 min the first time (cached after that).
- **First reset:** 77 s.
- **Steps:** **24.3 steps/s**, faster than the emulated laptop's 18.3.
- **Second reset:** 23 s.
- **Rendering verified** from saved frames: the world view, and the
  inventory screen with its crafting grid.
- **Exit:** return code 0. The app stopped by itself, with no containers
  left running.

**Implication:**
- Java, Xvfb and software OpenGL work inside Modal's sandboxed runtime,
  which was the open question about using Modal.
- Modal can host the simulator. A GPU-container run (encoder and policy
  next to the simulator) is the next check.

### 2026-10-11: Modal L4 GPU Container, VPT on Benchmark Configs (Items 5–6)

**Setup:**
- Modal L4 container with 4 cores and 16 GB; image as above, with the CUDA
  build of PyTorch.
- Agent: VPT `rl_from_early_game_2x`, 128×128 input, on the GPU.
- Tasks: JARVIS-VLA's `mine_stone` (500-step cap) and `kill_zombie`
  (300-step cap). Settings were reproduced from the released configs with
  MineStudio callbacks (biome, starting inventory, summoned mob, night
  command, reward event). Three episodes each, recorded to MP4.

**Results:**
- **Policy speed:** VPT inference takes **11–13 ms per step on the L4**,
  against 120 ms on the emulated laptop CPU.
- **Episode speed:** the whole loop (simulator plus policy) runs at
  **13–20 steps/s** per instance.
- **Reset cost:** creating a fresh simulator per episode, as JARVIS-VLA's
  evaluator does, costs **67–73 s per episode**. That is more than the
  episode itself (15–27 s), so reset time dominates evaluation cost.
- **Task setup verified from video:** in-game chat confirms the starting
  inventory ("Replaced a slot … with [Stone Pickaxe]" / "[Diamond
  Sword]"), "Set the time to 13000" and "Summoned new Zombie". The zombie
  is visible on screen.
- **Success:** 0 of 6 episodes. The checkpoint has no task conditioning,
  so it does what it was trained to do: it chops trees. This is expected,
  and it is not the reference VPT-BC protocol.
- **The game waits for the agent (item 6, confirmed).** The same seed
  and scripted walk, with and without a 0.3 s delay before every step,
  ended at an identical position.
- **Exit:** return code 0; the app stopped and no containers were left
  running.

**Defects found:** MineStudio 1.1.6's `CommandsCallback` with an empty
command list re-wraps an already wrapped observation (`KeyError: 'pov'`).
It must only be added when a task has commands. JARVIS-VLA's evaluator
adds it unconditionally, so its released configs would hit this bug under
1.1.6.

**Still open (addressed below):** a positive control for success
detection, reusing one simulator across episodes, parallel instances, and
the reset-hang rate.

### 2026-10-11: Modal CPU Container (8 Cores, 32 GB), Follow-Up Checks

**Success detection: positive control passed (3 of 3).** Spawning on open
ground, looking down and attacking fired the `mine_block` reward at steps
18–22 in every trial.
- **The game's statistics accumulate across resets of the same
  simulator.** In the third trial `mine_block` read `{'grass_block': 2,
  'sand': 1}`, carrying counts from earlier trials.
- MineStudio's `RewardsCallback` still fired correctly, so it judges by
  change. Any success check this project writes must likewise use the
  change within an episode, never the absolute count.

**Reusing one simulator across episodes** (10 resets, `kill_zombie`
setup):
- The first reset, which launches the game, took 69 s. **Every later reset
  took 5.3–5.9 s**, against ~70 s for a fresh simulator per episode.
- The starting inventory (diamond sword in slot 0) was re-applied on
  every reset.
- **Whether the zombie and night are re-applied on reuse is unverified:**
  the `mobs` info field read `[]` even on the fresh first reset, where the
  earlier GPU run's video showed the zombie spawning. So that field does
  not report summoned mobs, and a recorded reuse episode is needed to
  confirm it.
- No reset hung in the 10 attempted (plus 3 in the positive control).

**Parallel instances (random actions, 600 steps each):**
- One instance: 28.9 steps/s.
- **Four instances at once: 107 steps/s combined** (3.7×), with each
  instance at 24–32 steps/s.
- Launching four games at once slowed each first reset to about 101 s.

**Implication for evaluation cost:**
- With simulators reused and four in parallel, an evaluation pass (270
  episodes of about 300–500 steps) takes roughly 30–40 min (estimate).
- On a Modal container with an L4, 8 cores and 32 GB, at about $1.45/h
  (L4 $0.80/h, CPU about $0.38/h, memory about $0.26/h, from Modal's
  per-second rates), that is about **$0.75–1.00 per model pass**.

**Defect found 2026-10-11 (Docker dry run of the evaluation, two simulators
starting at once):** each Minecraft launch starts a MineStudio thread
(`malmo.py`, `log_to_file`) that drains the game's stdout into
`<MALMO_MINECRAFT_OUTPUT_LOGDIR or .>/logs/`. It creates that directory
without `exist_ok`, so with parallel launches one thread can die with
`FileExistsError`. MineStudio's own comment says the subprocess blocks if its
output is not drained, so that game would hang once its pipe fills. This is
a plausible cause of reported reset hangs. `mcgnn.stages.evaluate` sets the
variable and creates `logs/` before spawning any worker.

**Remaining before evaluation code relies on it:** a recorded reuse
episode showing the zombie and night re-applied; and the GUI tasks
(crafting and smelting), which JARVIS-VLA opens with helper scripts not
yet reproduced.

## Reasoning

- MineStudio is the only actively developed Minecraft Java stack that
  matches the chosen interface, data and reference agents.
- The benchmark's own evaluator runs on it. JARVIS-VLA's `evaluate.py`
  drives MineStudio's `MinecraftSim` with its callbacks, so the released
  task configs need no translation.
- **Speed is not the main risk:**
  - Reported simulator speed is roughly 20–60 steps per second per
    instance.
  - A 1,200-step episode is therefore about a minute.
  - 100 evaluation episodes are a few instance-hours.
- **Install fragility is the main risk:** JDK 8, Xvfb, and the alpha v2
  branch. Hence a smoke test before the proposal commits to it.
- Running rollouts on VMs and only displaying results in Colab fits the
  decided workflow. It also avoids Colab's Python 3.12 runtime clashing
  with older dependency pins.

## Sources

- [MineStudio repository](https://github.com/CraftJarvis/MineStudio),
  [v2.0.0 branch](https://github.com/CraftJarvis/MineStudio/tree/v2.0.0),
  [installation](https://github.com/CraftJarvis/MineStudio/blob/v2.0.0/docs/getting-started/installation.md),
  [rollout guide](https://github.com/CraftJarvis/MineStudio/blob/v2.0.0/docs/guides/rollout.md),
  [GPU validation](https://github.com/CraftJarvis/MineStudio/blob/v2.0.0/docs/architecture/gpu-validation.md),
  [Dockerfile](https://github.com/CraftJarvis/MineStudio/blob/v2.0.0/assets/Dockerfile),
  [issues](https://github.com/CraftJarvis/MineStudio/issues) — versions,
  engine, Docker, video recorder, speed figures, and open bugs.
- [JARVIS-VLA evaluator](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/evaluate.py) —
  benchmark evaluation runs on MineStudio's `MinecraftSim`.
- [SimulatorEngine on Hugging Face](https://huggingface.co/CraftJarvis/SimulatorEngine) —
  the prebuilt engine.
- [MineRL repository](https://github.com/minerllabs/minerl),
  [MineRL versions](https://minerl.readthedocs.io/en/v1.0.0/notes/versions.html) —
  fallback status, version pins, and Minecraft 1.16.5.
- [minecraft-simulator-benchmark](https://github.com/yhs0602/minecraft-simulator-benchmark) —
  measured MineRL throughput.
- [Craftium repository](https://github.com/mikelma/craftium),
  [paper](https://arxiv.org/html/2407.03969) — fallback.
- [Minecraft EULA](https://www.minecraft.net/en-us/eula),
  [usage guidelines](https://www.minecraft.net/en-us/usage-guidelines),
  [MineRL issue #797](https://github.com/minerllabs/minerl/issues/797) —
  licensing considerations.
- [Colab runtime FAQ](https://research.google.com/colaboratory/runtime-version-faq.html) —
  Colab's Python version.
- [GCE — limit VM run time](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime) —
  `--max-run-duration` and `--instance-termination-action` (STOP or
  DELETE), which work with Spot VMs.
- [Colab FAQ](https://research.google.com/colaboratory/faq.html) —
  activities disallowed on free runtimes.
- [MineStudio v2 installation](https://github.com/CraftJarvis/MineStudio/blob/v2.0.0/docs/getting-started/installation.md) —
  validated only on Linux; other operating systems still to be verified.
- [AppleGamingWiki — Minecraft](https://applegamingwiki.com/wiki/Minecraft),
  [M1 old-Minecraft natives](https://github.com/ankleBowl/m1-multimc-hack-1.8) —
  running older Minecraft Java on Apple Silicon (Rosetta, or native
  libraries matched to the JDK's architecture).
