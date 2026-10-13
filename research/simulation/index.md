# Research: Simulation

Status: decided (2026-10-11).

How Minecraft clients are run for agent rollouts, online training, and
benchmark evaluation. Throughput and cost per environment step matter as
much as correctness, because experimentation speed is an explicit goal in
[DESIGN.md](../../high-level-research/DESIGN.md).

## Questions To Answer

- Which simulator stacks are maintained and compatible with the chosen
  benchmarks, and which Minecraft and Java versions does each pin?
- How is each run headless (virtual display, offscreen rendering), on the
  laptop and on rented machines?
- What step throughput does one instance reach, and how does it scale with
  parallel instances on one machine (CPU, RAM, and GPU per instance)?
- Is parallelism best done as vectorized subprocess environments, multiple
  machines, or both, and what does each cost?
- What are the licensing and EULA implications of running Minecraft clients
  on rented cloud machines?
- How are evaluation episodes recorded as gameplay video at low cost, for
  embedding in the Colab notebook and the blog post?

## Dependencies

- Constrained by [../benchmarks/index.md](../benchmarks/index.md).
- Costed against [../compute-infrastructure/index.md](../compute-infrastructure/index.md).

## Topics

- [simulator-stack.md](./simulator-stack.md) — Decided.
  MineStudio on the MineRL 1.0 engine (Minecraft 1.16.5), run in Docker on
  Google Cloud VMs, with MP4 recording. The notebook shows cached results.
  The version is chosen by a smoke test by about 2026-10-17.
