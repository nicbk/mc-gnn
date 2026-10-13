# Candidates: Experiment Tracking

Conventions proposed for this category. They are not decisions. When the
category is researched, each is confirmed, adapted, or dropped, and its
sources are re-checked (see [AGENTS.md](../../AGENTS.md), "Research over
recall").

- **Make silent failures loud.** A run that stalls, diverges, or dies on a
  rented GPU keeps costing money while nobody is looking. Finish, failure,
  and stall events should push an alert to the team rather than wait
  to be found in a log.
- **One shared alert sink.** Every tool that raises alerts sends them to the
  same destination. ntfy.sh is one candidate: open source, topic-based,
  usable without an account, and fed by a plain HTTP POST that any script
  can make.
- **Right-size the tooling.** A two-person team does not need a log
  aggregator or a self-hosted error-tracking stack.
- **State what alerting cannot see.** A process can only report while it is
  alive. If the whole machine dies, nothing fires, so the hard time limit
  on paid jobs (see AGENTS.md, "Spending money is a decision") is the
  backstop.
- **Run status lives in the project's own records**, written as the run
  progresses, not in a tool's internal state (see
  [../compute-infrastructure/candidates.md](../compute-infrastructure/candidates.md)).

## Sources

- [ntfy.sh](https://ntfy.sh/), [ntfy docs — examples](https://docs.ntfy.sh/examples/),
  [binwiederhier/ntfy](https://github.com/binwiederhier/ntfy) — push
  notifications over plain HTTP.
