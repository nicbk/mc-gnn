# Observation and Action Space

Researched: 2026-10-09. Decided: 2026-10-11.

The contract between an agent and the world. DESIGN.md asks for human-like
input and output: video frames in, keyboard and mouse out. The same
contract must serve the training data
([../datasets/training-data.md](../datasets/training-data.md)), the
simulator ([../simulation/simulator-stack.md](../simulation/simulator-stack.md)),
and the reference agents.

## Decision

- **Canonical action format: the MineRL 1.0 / VPT environment action
  dictionary.**
  - Binary keys:
    - movement (`forward`, `back`, `left`, `right`, `jump`, `sneak`,
      `sprint`);
    - `attack` and `use`;
    - `drop`, `inventory`, `ESC`, `pickItem`, `swapHands`;
    - `hotbar.1`–`hotbar.9`.
  - Plus a `camera` delta in degrees.

  The data, MineStudio, VPT, STEVE-1, GROOT and ROCKET all use it.
- **Policy output: VPT's hierarchical discretisation, held fixed across all
  compared models.** It has two heads:
  - **8,641 button classes**, built from mutually exclusive key groups.
  - **A 121-way camera head**: 11×11 mu-law bins over ±10°, finer near
    zero. Camera loss counts only when the camera is active.

  The GNN and non-GNN variants differ only in what feeds this head, so the
  head can never be the reason one wins.
- **Observation:**
  - Frames are rendered at 640×360 and 20 Hz.
  - Each model resizes to its own input size with the same interpolation
    (`INTER_LINEAR`) in training and evaluation: 128×128 for VPT, and the
    frozen encoder's native size otherwise.
  - Non-pixel signals (inventory, statistics, position) are available in
    the environment's info but are **not** given to the policy. They are
    used for scoring and for building structured inputs only where a
    model's design states it, and every compared model then gets the same
    inputs.
- **Null actions:** filter runs of three or more consecutive no-op frames
  from the training data. Do not drop all no-ops. Both the VPT paper's
  finding and its released loader's behaviour are noted, so the choice is
  explicit.
- **Wrapper:** one environment wrapper exposing a typed observation/action
  spec, used identically for training-data decoding, live rollouts, and
  evaluation.
- **If a language model ever emits actions directly**, it uses reserved
  action tokens, decoded back into this same dictionary, as JARVIS-VLA does.
  Until a design needs that, the language model provides goals or
  subgoals, not actions.
- **The simulator is synchronous.** The game advances only when the agent
  steps (client and server in lockstep), so slow inference never breaks an
  episode. Video recorded per tick still plays back at 20 fps. This is
  confirmed in the smoke test
  ([../simulation/simulator-stack.md](../simulation/simulator-stack.md)).
- **Open, owed to [../model-architecture/index.md](../model-architecture/index.md):**
  the policy's decision rate. The constraint is total compute (the number
  of forward passes through the frozen models), not real time. Deciding
  at, say, 5 Hz with each action repeated for four ticks cuts that by 4×.
  The 20 Hz training actions would then be aggregated to match.
- **The benchmark's own camera quantisation is not adopted.** JARVIS-VLA's
  configs set a 21-bin camera quantisation for its language-model action
  tokens. This project's policies keep the VPT head above, and the
  environment receives the decoded action dictionary either way.

## Reasoning

- **Every likely data source, simulator and reference agent shares this
  dictionary**, and the other schemes (LLM action tokens, OpenHA's text and
  motion actions) are deterministic re-encodings of it. Choosing it costs
  no conversion and loses no comparability.
- Fixing the action head is a direct application of AGENTS.md, "Change
  one thing per comparison".
- Withholding privileged state by default keeps the comparison about
  routing and structure, not about who saw extra information.

## Sources

- [Video-Pre-Training repository](https://github.com/openai/Video-Pre-Training)
  (`agent.py`, `lib/actions.py`, `lib/action_mapping.py`, `data_loader.py`) —
  the action dictionary, camera quantisation, hierarchical head, 128×128
  resizing, and null-action handling.
- [VPT paper](https://arxiv.org/abs/2206.11795), Appendices C and E — the
  render settings, 20 Hz with client and server in lockstep, and the
  null-action filtering result.
- [MineRL environments](https://minerl.readthedocs.io/en/v1.0/environments/index.html) —
  the synchronous environment design.
- [JARVIS-VLA craft config](https://github.com/CraftJarvis/JarvisVLA/blob/main/jarvisvla/evaluate/config/craft/base.yaml) —
  the benchmark's camera quantisation settings.
- [MineStudio simulator docs](https://craftjarvis.github.io/MineStudio/simulator/general-information.html) —
  the "env" and "agent" action spaces (`MultiDiscrete([8641])`,
  `MultiDiscrete([121])`), and the info fields.
- [MineRL environments](https://minerl.readthedocs.io/en/latest/environments/index.html) —
  the MineRL 1.0 observation and action space.
- [JARVIS-VLA](https://arxiv.org/abs/2503.16365) — reserved action tokens
  for language models.
- [OpenHA](https://arxiv.org/abs/2509.13347) — the comparison of action
  spaces.
