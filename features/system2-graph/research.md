# Research Implemented: System 2 Grounded Graph

- [model-architecture/graph-evidence.md](../../research/model-architecture/graph-evidence.md) —
  ROCKET-1/2, Compose by Focus, Body Transformer; the fair-comparison
  rules (parameter-matched controls, random-edge ablation).
- [model-architecture/pretrained-components.md](../../research/model-architecture/pretrained-components.md) —
  DINOv3 at 512×288 (18×32 tokens); Qwen3.5-4B/9B as the slow system.
- [training/behavioural-cloning-recipe.md](../../research/training/behavioural-cloning-recipe.md) —
  the recipe all arms share.
- [benchmarks/task-suite.md](../../research/benchmarks/task-suite.md) —
  the tasks and the reference ranges for E3.
- Facts checked on 2026-10-12, with sources in the discussion log of
  ../feasibility-gate/status.md:
  - DINOv3 propagates video labels by patch kNN (arXiv 2508.10104,
    App. D.5);
  - Qwen3.5-4B can locate objects (RefCOCO 88.1, ScreenSpot Pro 60.3)
    and needs transformers ≥ 5.2;
  - ROCKET-1 relabels backward from the event frame's centre with SAM-2.
