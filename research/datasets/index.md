# Research: Datasets

Status: decided (2026-10-11).

High-quality, high-quantity Minecraft training data. MineRL and VPT are
named in [DESIGN.md](../../high-level-research/DESIGN.md) as examples.

## Questions To Answer

- Which datasets are still downloadable, from where, and under what
  license?
- How large is each, in what format, and how are actions aligned with
  frames? Does that alignment match the
  [agent interface](../agent-interface/index.md)?
- Which subsets matter for the chosen benchmark tasks, so that only those
  are fetched and stored?
- Where does the data live during training (local disk, cloud volume,
  object storage), and what do storage and transfer cost?
- What preprocessing is needed (e.g. precomputing frozen-encoder features),
  and can it be done once and reused across runs?

## Dependencies

- Shaped by [../benchmarks/index.md](../benchmarks/index.md) (which tasks)
  and [../model-architecture/index.md](../model-architecture/index.md)
  (which features to precompute).

## Topics

- [training-data.md](./training-data.md) — Decided (revised
  2026-10-11). VPT contractor data with event-family labels; GameWAM
  event clips for the gate (about 3.5 GB), and windows cut from raw
  segments to scale up. Measured counts: diamond sword 87 and obsidian
  451 in the whole corpus; the 10.x split alone is unusable.
