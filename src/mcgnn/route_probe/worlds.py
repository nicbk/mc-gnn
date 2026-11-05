"""Synthetic multi-level terrain, and the true graph of moves through it.

A world is a ``W × W`` grid of columns. Each column has one standing surface
(grass, a wall's top, or water), and a **bridge** column has a second one: a
plank deck above the water. So a top-down grid cannot hold every node: a bridge
column has two (the aliasing a graph avoids).

**Moves** (Minecraft-like, between nodes of 4-adjacent columns):

- climb at most 1 block (``dy <= 1``), drop at most 3 (``dy >= -3``);
- cost 1 per step; climbing costs 2; entering water costs 4 (swimming).

So a wall (2+ blocks above its neighbours) blocks, a cliff can be dropped down
but not climbed, and a river is crossed by swimming (slow) or by a bridge (fast).

The generator builds terraces, a river with 1–2 bridges, and walls with gaps,
then picks a start and a target whose best route needs a detour.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

GRASS, WALL, WATER, PLANK = 0, 1, 2, 3
TYPES = ("grass", "wall", "water", "plank")
MAX_CLIMB, MAX_DROP = 1, 3
STEP, CLIMB, SWIM = 1.0, 2.0, 4.0


@dataclass(frozen=True)
class World:
    """One generated world and its true move graph.

    Attributes:
        width: ``W``, columns per side.
        col: ``(N, 2)`` int, each node's column ``(x, z)``.
        y: ``(N,)`` int, each node's standing height (blocks).
        kind: ``(N,)`` int, each node's block type (index into ``TYPES``).
        edges: ``(2, E)`` int, the true moves ``from → to``.
        cost: ``(E,)`` float, each true move's cost.
        start: the start node.
        target: the target node.
        dist: ``(N,)`` float, each node's true cost to the target (``inf``: unreachable).
    """

    width: int
    col: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    edges: np.ndarray
    cost: np.ndarray
    start: int
    target: int
    dist: np.ndarray


def move_cost(y_from: int, y_to: int, kind_to: int) -> float:
    """The true cost of a step between adjacent columns, ``inf`` if impossible."""
    dy = y_to - y_from
    if dy > MAX_CLIMB or dy < -MAX_DROP:
        return float("inf")
    if kind_to == WATER:
        return SWIM
    return CLIMB if dy > 0 else STEP


def neighbour_pairs(col: np.ndarray, width: int) -> np.ndarray:
    """``(2, P)``: every ordered pair of nodes in 4-adjacent columns (the candidate moves)."""
    at: dict[tuple[int, int], list[int]] = {}
    for i, (x, z) in enumerate(col.tolist()):
        at.setdefault((x, z), []).append(i)
    pairs = []
    for (x, z), here in at.items():
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for j in at.get((x + dx, z + dz), []):
                pairs.extend((i, j) for i in here)
    return np.array(pairs, dtype=np.int64).T.reshape(2, -1)


def costs_to(target: int, n: int, edges: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """``(N,)`` cost from every node to ``target`` (Dijkstra on the reversed moves)."""
    into: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), c in zip(edges.T.tolist(), cost.tolist(), strict=True):
        into[b].append((a, c))
    dist = np.full(n, np.inf)
    dist[target] = 0.0
    heap = [(0.0, target)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for u, c in into[v]:
            if d + c < dist[u]:
                dist[u] = d + c
                heapq.heappush(heap, (d + c, u))
    return dist


def _terrain(rng: np.random.Generator, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heights, column types and the bridge mask of a fresh ``w × w`` map."""
    height = np.ones((w, w), dtype=np.int64)
    for _ in range(max(2, w // 4)):  # terraces: raised rectangles make cliffs and ramps
        x0, z0 = rng.integers(0, w, 2)
        sx, sz = rng.integers(2, max(3, w // 2), 2)
        height[x0 : x0 + sx, z0 : z0 + sz] += int(rng.integers(1, 3))
    kind = np.full((w, w), GRASS)
    bridge = np.zeros((w, w), dtype=bool)
    # A river across the map (along x or z), water at height 0, with 1–2 bridges.
    along_x = bool(rng.integers(0, 2))
    river = int(rng.integers(w // 4, 3 * w // 4))
    rows = [river, min(w - 1, river + 1)]
    for r in rows:
        if along_x:
            height[:, r], kind[:, r] = 0, WATER
        else:
            height[r, :], kind[r, :] = 0, WATER
    for _ in range(int(rng.integers(1, 3))):
        b = int(rng.integers(0, w))
        for r in rows:
            if along_x:
                bridge[b, r] = True
            else:
                bridge[r, b] = True
    # Walls with one gap each: 3 blocks above the ground they stand on.
    for _ in range(max(1, w // 6)):
        horizontal = bool(rng.integers(0, 2))
        line = int(rng.integers(1, w - 1))
        gap = int(rng.integers(0, w))
        for t in range(w):
            x, z = (t, line) if horizontal else (line, t)
            if abs(t - gap) <= 0 or kind[x, z] == WATER:
                continue
            height[x, z] += 3
            kind[x, z] = WALL
    return height, kind, bridge


def _nodes(height: np.ndarray, kind: np.ndarray, bridge: np.ndarray) -> tuple[np.ndarray, ...]:
    """Each column's surface node, plus a plank deck over every bridge column."""
    w = height.shape[0]
    col, y, kinds = [], [], []
    for x in range(w):
        for z in range(w):
            col.append((x, z))
            y.append(int(height[x, z]))
            kinds.append(int(kind[x, z]))
    banks = height[kind == GRASS]
    deck = int(np.median(banks)) if banks.size else 1
    for x, z in zip(*np.nonzero(bridge), strict=True):
        col.append((int(x), int(z)))
        y.append(deck)
        kinds.append(PLANK)
    return np.array(col), np.array(y), np.array(kinds)


def generate(rng: np.random.Generator, width: int, tries: int = 200) -> World:
    """A world whose best start-to-target route is a real detour.

    The target is a grass node; the start is a node that reaches it, at least
    ``width / 2`` columns away, whose best route costs at least 1.4 times the
    straight-line step count. Retries the whole map until both hold.
    """
    for _ in range(tries):
        height, kind, bridge = _terrain(rng, width)
        col, y, kinds = _nodes(height, kind, bridge)
        pairs = neighbour_pairs(col, width)
        c = np.array([move_cost(y[a], y[b], kinds[b]) for a, b in pairs.T.tolist()])
        keep = np.isfinite(c)
        edges, cost = pairs[:, keep], c[keep]
        grass = np.flatnonzero(kinds == GRASS)
        target = int(rng.choice(grass))
        dist = costs_to(target, len(y), edges, cost)
        manhattan = np.abs(col - col[target]).sum(1)
        ok = np.isfinite(dist) & (manhattan >= width / 2) & (dist >= 1.4 * manhattan)
        if ok.any():
            start = int(rng.choice(np.flatnonzero(ok)))
            return World(width, col, y, kinds, edges, cost, start, target, dist)
    raise RuntimeError(f"no detour world found in {tries} tries (width {width})")
