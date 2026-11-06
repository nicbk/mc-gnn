"""A decision state's graph (C6): the slot nodes and their typed edges.

Nodes: the ``layout.N_NODES`` slots and the held stack, in layout order.
Edges, directed, each with a type:

| type | edges | |
|---|---|---|
| 0-7 | grid cell → its 8-neighbour at offset ``OFFSETS[type]`` | fixed (C6: "a 2D grid") |
| 8 | grid cell → output | fixed (agent's choice) |
| 9 | slot ↔ slot showing the same item, both ways | from the crops (C6: "equality edge") |

Inventory and hotbar slots have no adjacency edges (user, 2026-11-06: "we can
leave out edges for inventory and hotbar").

**Equality** (``equality``) compares the slots' DINO vectors: two non-empty
crops are the same item when their cosine is at least ``EQUAL_COS``; a crop is
empty when its cosine to the empty-slot vector is at least ``EMPTY_COS``. Both
thresholds are fixed by gate 3 (``scripts/crafting_dino_gate.py``) and stored in
the table (``thresholds.json``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import torch

from mcgnn.crafting.layout import N_NODES, OUTPUT, ROLES

if TYPE_CHECKING:
    from pathlib import Path

OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
TO_OUTPUT, EQUAL = 8, 9
N_EDGE_TYPES = 10
OUTPUT_NODE = int(np.flatnonzero(ROLES == OUTPUT)[0])


def fixed_edges() -> tuple[torch.Tensor, torch.Tensor]:
    """``(2, F)`` int64 (source, target) node ids and ``(F,)`` types of the grid's edges."""
    src, dst, typ = [], [], []
    for cell in range(9):
        r, c = divmod(cell, 3)
        for t, (dr, dc) in enumerate(OFFSETS):
            if 0 <= r + dr < 3 and 0 <= c + dc < 3:
                src.append(cell)
                dst.append(3 * (r + dr) + c + dc)
                typ.append(t)
        src.append(cell)
        dst.append(OUTPUT_NODE)
        typ.append(TO_OUTPUT)
    return torch.tensor([src, dst]), torch.tensor(typ)


class Thresholds:
    """Gate 3's cosine thresholds and the empty-slot vector."""

    def __init__(self, equal_cos: float, empty_cos: float, empty_vector: np.ndarray):
        self.equal_cos, self.empty_cos = equal_cos, empty_cos
        v = torch.as_tensor(empty_vector, dtype=torch.float32)
        self.empty_vector = v / v.norm()

    @classmethod
    def load(cls, table: Path) -> Thresholds:
        t = json.loads((table / "thresholds.json").read_text())
        return cls(t["equal_cos"], t["empty_cos"], np.load(table / "empty_vector.npy"))


def unit(vectors: torch.Tensor) -> torch.Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def empty(vectors: torch.Tensor, th: Thresholds) -> torch.Tensor:
    """``(B, N_NODES)`` bool: which crops show an empty slot. ``vectors``: ``(B, N_NODES, D)``."""
    return unit(vectors) @ th.empty_vector.to(vectors.device) >= th.empty_cos


def equality(vectors: torch.Tensor, th: Thresholds) -> torch.Tensor:
    """``(B, N_NODES, N_NODES)`` bool: same item, both non-empty, not the same node."""
    u = unit(vectors)
    same = u @ u.transpose(1, 2) >= th.equal_cos
    full = ~empty(vectors, th)
    eye = torch.eye(N_NODES, dtype=torch.bool, device=vectors.device)
    return same & full[:, :, None] & full[:, None, :] & ~eye


def batch_edges(
    vectors: torch.Tensor, th: Thresholds
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every graph's edges, flattened over the batch.

    Returns ``(graph (E,), ends (2, E) node ids within the graph, type (E,))``,
    sorted by graph, then the fixed edges in ``fixed_edges`` order, then
    equality edges by (source, target).
    """
    b = len(vectors)
    dev = vectors.device
    f_ends, f_type = (t.to(dev) for t in fixed_edges())
    g_fixed = torch.arange(b, device=dev).repeat_interleave(f_type.numel())
    eq = equality(vectors, th).nonzero()  # (Q, 3): graph, source, target, sorted
    graph = torch.cat([g_fixed, eq[:, 0]])
    ends = torch.cat([f_ends.repeat(1, b), eq[:, 1:].T], 1)
    typ = torch.cat([f_type.repeat(b), torch.full((len(eq),), EQUAL, device=dev)])
    order = torch.sort(graph, stable=True).indices
    return graph[order], ends[:, order], typ[order]
