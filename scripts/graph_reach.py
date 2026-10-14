"""How many rounds of directed message passing System 1's graphs need (E5 arms B and C).

Arms B and C pass messages only along the graph's edges, which run toward the
action node (``mcgnn.qwen_fusion``). After ``k`` rounds the action has heard
from a Qwen node at most ``k`` hops away, and from a patch routed into a node
(Qwen's "vision" links, a lettered slot) only if that node is at most
``k - 1`` hops away: the patch → node edge is one more hop.

Over a random sample of a graph table's ticks, prints the share of nodes, of
whole ticks, of task nodes and of patch routes reached with ``k`` rounds.

    uv run python scripts/graph_reach.py <graph table dir holding graphs.npz>
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

from mcgnn.graphs.tensors import GraphTable

SAMPLE = 20_000
UNREACHED = 99


def hops_to_action(tick: dict) -> list[int]:
    """Per node of one tick (``GraphTable.tick``), its directed hops to the action node."""
    into = collections.defaultdict(list)  # target -> sources
    for source, target, _ in tick["edges"]:
        into[int(target)].append(int(source))
    dist = {int(node): 1 for node, _ in tick["action"]}
    frontier = list(dist)
    while frontier:  # walk edges backwards from the action's in-neighbours
        ahead = []
        for v in frontier:
            for u in into[v]:
                if u not in dist:
                    dist[u] = dist[v] + 1
                    ahead.append(u)
        frontier = ahead
    return [dist.get(i, UNREACHED) for i in range(len(tick["node_text"]))]


def reached(counts: collections.Counter, total: int) -> dict[int, float]:
    """Share of ``total`` reached within each number of rounds 1-5."""
    return {k: round(sum(v for d, v in counts.items() if d <= k) / total, 4) for k in range(1, 6)}


def main() -> None:
    """Sample ticks, measure, print."""
    table = GraphTable.load(Path(sys.argv[1]) / "graphs.npz")
    rng = np.random.default_rng(0)
    rows = rng.choice(len(table.clip_ids), min(SAMPLE, len(table.clip_ids)), replace=False)
    nodes, ticks, task, patches = (collections.Counter() for _ in range(4))
    for t in rows:
        tick = table.tick(int(t))
        dist = hops_to_action(tick)
        nodes.update(dist)
        ticks[max(dist, default=0)] += 1
        tasks = [d for d, typ in zip(dist, tick["node_type"], strict=True)
                 if table.texts[typ] == "task"]  # fmt: skip
        if tasks:
            task[max(tasks)] += 1
        routed = {int(v) for v, _ in tick["vision"]} | {int(v) for v in tick["slot_node"]}
        if routed:
            patches[max(dist[v] for v in routed) + 1] += 1
    print("ticks sampled:", len(rows))
    print("nodes reached with k rounds:", reached(nodes, sum(nodes.values())))
    print("ticks with every node reached:", reached(ticks, sum(ticks.values())))
    print("ticks with the task node reached:", reached(task, sum(task.values())))
    print("ticks with every patch route reached:", reached(patches, sum(patches.values())))


if __name__ == "__main__":
    main()
