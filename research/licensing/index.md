# Research: Licensing

Status: decided (2026-10-11).

What the project may use and what it must say when it publishes. The
project consumes third-party code, model checkpoints, datasets, and the
Minecraft game itself. Its code, report, and figures may be published as
course work.

## Questions To Answer

- What license does the project's own code take, and what license do its
  written content and figures take?
- What do the licenses and terms of the chosen checkpoints, datasets, and
  simulators permit, for research use, redistributing derived weights or
  data, and publishing results?
- What attribution do those sources require in published materials?
- Does running Minecraft clients on rented cloud machines raise any EULA
  issue? (Coordinate with [../simulation/index.md](../simulation/index.md).)

## Candidates

- [candidates.md](./candidates.md) — conventions proposed for adoption,
  with sources. Not yet decided.

## Topics

- [component-licences.md](./component-licences.md) — Decided.
  Code Apache-2.0, content CC BY 4.0; every chosen component checked at
  source (all MIT or Apache-2.0, except the simulator engine and Minecraft,
  which are never redistributed).
