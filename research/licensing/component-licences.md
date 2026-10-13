# Project and Component Licences

Researched: 2026-10-11. Decided: 2026-10-11.

What the project's own outputs are licensed under, and what the chosen
third-party components permit and require. The user has no licensing
constraints of their own (2026-10-09), so this records obligations rather
than filtering choices.

## Decision

- **The project's code: Apache-2.0.** A root `LICENSE` file holds it, and
  `pyproject.toml` declares it. It is as permissive as MIT and adds a
  patent grant.
- **Written content and figures in the repository: CC BY 4.0,** stated
  once in the README. Course or university policy on the report and blog
  post takes precedence where it applies.
- **Third-party components:** licences checked at the source on
  2026-10-11.

  | Component | Role | Licence | Obligation |
  |---|---|---|---|
  | MineStudio | Simulator toolkit | MIT | Keep its notice |
  | OpenAI Video-Pre-Training (code and contractor data) | Action format, data origin | MIT (repository); no separate data licence found | Cite VPT; keep the notice |
  | VPT checkpoints via `CraftJarvis/MineStudio_VPT.*` | Reference agents | No licence tag on the mirror; the original weights come from OpenAI's MIT repository | Cite VPT |
  | GameWAM `vpt_event` | Training clips | Apache-2.0 | Cite GameWAM |
  | V-JEPA 2 code and ViT-L weights | Frozen perception | MIT | Cite V-JEPA 2 |
  | DINOv2 base | Comparison encoder | Apache-2.0 | Cite DINOv2 |
  | Qwen3.5 (4B, 9B) | Frozen reasoning | Apache-2.0 | Cite Qwen3.5 |
  | PyTorch Geometric | GNN layers | MIT | Keep its notice |
  | JARVIS-VLA configs and reference numbers | Benchmark protocol | Repository has no licence | Settings and numbers are reproduced as facts with citation; its files are not copied into the repository |
  | MineStudio simulator engine (`CraftJarvis/SimulatorEngine`) | Minecraft client build | No licence tag | Downloaded at run time, never redistributed |
  | Minecraft (Mojang/Microsoft) | The game | EULA | Non-commercial use; each team member owns Java Edition; the engine is never published; gameplay video is shared under Minecraft's usage guidelines |

- **Re-check on every addition.** Any new dependency, checkpoint or
  dataset gets a row here, checked at its source, before it is relied on.
- **The blog post credits** every model and dataset above as citations.
  None of the licences found mandates a particular wording.

## Reasoning

- **Apache-2.0 and CC BY 4.0 were the candidate defaults.** Nothing found
  conflicts with them: every redistributed component is MIT or
  Apache-2.0.
- **Only two components have unclear terms:** the simulator engine build,
  and Minecraft itself. Neither is redistributed: the engine is fetched at
  run time, which keeps the project's own outputs clear of both.

## Sources

- Hugging Face metadata, checked 2026-10-11:
  [GameWAM dataset](https://huggingface.co/datasets/Yunncheng/gamewam-minecraft),
  [vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256),
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B),
  [DINOv2 base](https://huggingface.co/facebook/dinov2-base),
  [SimulatorEngine](https://huggingface.co/CraftJarvis/SimulatorEngine),
  [MineStudio VPT mirror](https://huggingface.co/CraftJarvis/MineStudio_VPT.rl_from_early_game_2x).
- GitHub licence metadata, checked 2026-10-11:
  [MineStudio](https://github.com/CraftJarvis/MineStudio),
  [Video-Pre-Training](https://github.com/openai/Video-Pre-Training),
  [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric),
  [vjepa2](https://github.com/facebookresearch/vjepa2),
  [JarvisVLA](https://github.com/CraftJarvis/JarvisVLA).
- [Minecraft EULA](https://www.minecraft.net/en-us/eula),
  [Minecraft usage guidelines](https://www.minecraft.net/en-us/usage-guidelines) —
  game terms and sharing gameplay video.
