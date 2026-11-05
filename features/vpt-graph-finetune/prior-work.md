# Prior Work on Conditioning or Fine-Tuning VPT (Researched 2026-11-04)

What published work did with VPT and its successors, with each number's
protocol. The agent's research of primary sources (arXiv HTML pages, released
configs, repositories), 2026-11-04. Parent: [index.md](./index.md).

## Headline

- **No published result uses a frozen VPT with about 15 hours of
  demonstrations.** STEVE-1's smallest data point is about 20M frames (about
  280 h at 20 fps, the agent's conversion), and STEVE-1 trains every
  parameter. The closest "frozen VPT plus a small trained part" works:
  - DECKARD's VPT-a: Houlsby adapters, about 9.5M parameters (about 2%) on a
    frozen bc-house-3x, trained with RL (PPO), not from demonstrations;
  - PGT: tunes only the goal latent of a frozen STEVE-1 or GROOT;
  - BASALT 2022's team voggite: a light policy over precomputed VPT embeddings.
- So there is no reference number at this project's data size: the prior
  approaches must be re-run here, on the same data, as the user decided.

## VPT (arXiv 2206.11795; github.com/openai/Video-Pre-Training)

- **Input** 640×360 resized to 128×128 (App. C.1). **Image encoder:** IMPALA
  ResNet. **Memory:** "Transformer-XL-style" relative attention over keys and
  values from earlier chunks of the same video, causally masked (App. E.1).
- **Released `.model` configs** (read with pickletools): 4 transformer layers,
  `clipped_causal` masking, `attention_memory_size: 256`, `timesteps: 128`.
  **Context: 128 frames, 6.4 s at 20 Hz**: `lib/masked_attention.py` sets
  `maxlen = memory_size - timesteps` (256 − 128), and Jucys et al. 2024
  (arXiv 2407.12161) state the same (an agent's earlier "about 12.8 s",
  read from the memory size alone, was wrong, 2026-11-05);
  hidden size 1024 / 2048 / 3072 for 1x / 2x / 3x. 2x is 248M parameters
  (STEVE-1 §4.4, JARVIS-VLA Table 1). App. E.1's stated sizes match none of
  the released configs (unexplained).
- **It crafts through the GUI at 128×128**, dragging items with the mouse; a
  cursor is drawn while a GUI is open (App. C.1, C.2).

| Model | Result | Protocol |
|---|---|---|
| foundation, zero-shot | 0.19 crafting tables per 60 min (contractors 5.44) | §4.2; survival world, 60-min episodes, 2,500 episodes |
| early-game BC (about 3,000 h, pseudo-labelled) | 2.5× crafting tables, 5.5× crafting overall vs zero-shot | §4.3, Fig. 5 |
| contractor_house BC (about 420 h) | 213× crafting tables, 59× crafting; "wooden and stone tools emerge" | §4.3 |
| RL from early-game | iron pickaxe >80%, diamonds ~20%, diamond pickaxe 2.5% (humans 57 / 15 / 12%) | §4.4; 10-min episodes, fresh survival world, about 1.3M episodes |

Per-item rates for the crafting table and wooden and stone tools are only in
plots (Fig. 5, 7).

## STEVE-1 (arXiv 2306.00937)

- **The goal enters** as an affine map of a MineCLIP embedding added to each
  frame's ResNet output, before the Transformer-XL (§3.1). Every parameter is
  trained (`steve1/training/train.py` freezes nothing), from
  `rl-from-foundation-2x` (§4.5: the best start).
- **Data:** 54M frames (39M contractor frames, 15M VPT rollouts), trained for
  160M frames on 4 A40s, about $60 (App. E.3). Goals by packed hindsight
  relabelling, at most 200 steps ahead.
- **Evaluation:** 11 tasks (no hunting or killing), 3,000 steps, 10 trials on
  different seeds (App. F.2). 75× dirt, 4.9× wood, 22× seeds, 4.3× travel vs
  unconditional VPT. Data scaling: seeds and travel flat beyond 20M frames;
  logs and dirt flat until about 60M (Fig. 4).

## ROCKET-1 (arXiv 2410.17856), ROCKET-2 (arXiv 2503.02505), GROOT (arXiv 2310.08235)

- **ROCKET-1 is not built on VPT**: an EfficientNet-B0 at 224×224 with the
  segmentation mask as a fourth input channel (first conv zero-initialised),
  the interaction type added after fusion, a 4-block TransformerXL over 128
  frames. Trained on the contractor data (1.6B frames), masks relabelled
  backward with SAM-2 from the interaction.
- **Its benchmark** (12 interaction tasks, 32 trials each, Table 2; episode
  length and seeds not stated):

| Method | Average | Hunt sheep | Mine emerald |
|---|---|---|---|
| VPT-bc | 0.07 | 0.13 | 0.00 |
| STEVE-1 | 0.19 | 0.00 | 0.00 |
| GROOT-1 | 0.09 | 0.09 | 0.00 |
| ROCKET-1, Molmo points | 0.82 | 0.91 | 0.78 |
| ROCKET-1, human prompts | 0.95 | 0.94 | 0.91 |

- **ROCKET-2:** a frozen DINO ViT-B/16 for the view, a trainable ViT-tiny for
  the goal mask, a spatial transformer and a causal TransformerXL over 128
  frames; 1.6B frames. **GROOT:** a video-goal encoder and a Transformer-XL
  decoder with gated cross-attention, trained from scratch on about 1.6B frames.

## Other

| Work | Setup | Data | Result, protocol |
|---|---|---|---|
| JARVIS-VLA (arXiv 2503.16365) | Qwen2-VL-7B policy | over 7.4M frames, about 100 trajectories per task | crafting average (Table 1): VPT-BC 0.41, VPT-RL 0.55, STEVE-1 0.57, JARVIS-VLA 0.77; ≥30 runs per task, GUI crafting. Whether its VPT baselines were fine-tuned on its data: not stated |
| PGT (arXiv 2412.02125) | frozen GROOT or STEVE-1, only the goal latent tuned | about 100 preference trajectories per iteration | +72.0% / +81.6% relative in distribution; 17 SkillForge tasks, mostly 200 steps; beats LoRA, BitFit, VeRA and full fine-tuning out of distribution |
| MineDreamer (arXiv 2403.12037) | prompt added to VPT's ResNet output (STEVE-1's recipe) | 500k imagined triplets | 7× wood vs VPT; 10 trials, 3,000 frames |
| BASALT 2022 (arXiv 2303.13512) | VPT BC baseline; voggite's head over VPT embeddings | over 600 h, 4 tasks | normalised TrueSkill: voggite 0.06, BC −0.32, humans 2.43 |

## Not verified

- Per-item VPT crafting rates (plots only); VPT RL's spawn and seeds.
- 1x and 3x parameter counts; why App. E.1 differs from the released configs.
- STEVE-1's per-task matrix (an image only).
- ROCKET-1/2: initialisation, training steps, the relabelling window, episode
  length and seeds of the benchmark.
- Whether JARVIS-VLA's VPT baselines were fine-tuned on its data.
