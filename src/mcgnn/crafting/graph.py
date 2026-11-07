"""A decision state's graph (C6): the slot nodes and their typed edges.

Nodes: the ``layout.N_NODES`` slots and the held stack, in layout order.
Edges, directed, each with a type:

| type | edges | |
|---|---|---|
| 0-7 | grid cell → its 8-neighbour at offset ``OFFSETS[type]`` | fixed (C6: "a 2D grid") |
| 8 | grid cell → output | fixed (agent's choice) |
| 9 | slot ↔ slot showing the same item, both ways | from the crops (C6: "equality edge") |
| 10, 11 | inventory, hotbar or held → every grid cell, and back | ``candidates`` only (C12) |

Inventory and hotbar slots have no adjacency edges (user, 2026-11-06: "we can
leave out edges for inventory and hotbar").

**Equality** (``equality``): two nodes with the same item code (``items``),
neither empty nor an unknown item (``Thresholds``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mcgnn.crafting.layout import HELD, HOTBAR, INVENTORY, N_NODES, OUTPUT, ROLES

if TYPE_CHECKING:
    from pathlib import Path

OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
TO_OUTPUT, EQUAL, CANDIDATE, CANDIDATE_BACK = 8, 9, 10, 11
N_EDGE_TYPES = 12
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
    """What makes two nodes equal, and which nodes are empty or an unknown item.

    Node vectors are item codes' centres (``items``), so two nodes show the same
    item exactly when their vectors are the same: ``equal_cos`` is just below 1.
    Empty slots and ``OTHER`` items (distractors, crafted items) have no equality
    edges: an empty slot is "the same" as every other one, and two unknown items
    need not be the same item.
    """

    EXACT = 0.9999

    def __init__(self, empty_vector: np.ndarray, other_vector: np.ndarray):
        """``empty_vector``/``other_vector`` ``(D,)``.

        the node vectors of the empty and ``OTHER`` codes; cosine thresholds start at ``EXACT``.
        """
        self.equal_cos = self.empty_cos = self.EXACT
        e, o = (torch.as_tensor(v, dtype=torch.float32) for v in (empty_vector, other_vector))
        self.empty_vector, self.other_vector = e / e.norm(), o / o.norm()

    @classmethod
    def load(cls, table: Path) -> Thresholds:
        """The thresholds of the item codes saved in ``table/items.npz``."""
        from mcgnn.crafting.items import Items

        items = Items.load(table / "items.npz")
        return cls(items.centres[items.empty], items.centres[items.other])


def unit(vectors: torch.Tensor) -> torch.Tensor:
    """``vectors`` scaled to unit length along the last axis."""
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def empty(vectors: torch.Tensor, th: Thresholds) -> torch.Tensor:
    """``(B, N_NODES)`` bool: which crops show an empty slot. ``vectors``: ``(B, N_NODES, D)``."""
    return unit(vectors) @ th.empty_vector.to(vectors.device) >= th.empty_cos


def equality(vectors: torch.Tensor, th: Thresholds) -> torch.Tensor:
    """Equality edges, ``(B, N_NODES, N_NODES)`` bool.

    Same item code, neither empty nor ``OTHER``, not the same node.
    """
    u = unit(vectors)
    same = u @ u.transpose(1, 2) >= th.equal_cos
    other = u @ th.other_vector.to(vectors.device) >= th.EXACT
    full = ~empty(vectors, th) & ~other
    eye = torch.eye(N_NODES, dtype=torch.bool, device=vectors.device)
    return same & full[:, :, None] & full[:, None, :] & ~eye


def candidate_edges() -> tuple[torch.Tensor, torch.Tensor]:
    """``(2, C)`` and ``(C,)``: C12's candidate edges, every possible source ↔ every grid cell.

    The sources are the inventory and hotbar slots and the held stack. The user asked for
    edges "from every inventory and hotbar slot to every grid cell"; they also go back (type
    ``CANDIDATE_BACK``) so a source learns what the grid needs, and the held stack has them
    too (agent's choices, 2026-11-07).
    """
    sources = np.flatnonzero(np.isin(ROLES, (INVENTORY, HOTBAR, HELD)))
    src, dst, typ = [], [], []
    for s in sources:
        for cell in range(9):
            src += [int(s), cell]
            dst += [cell, int(s)]
            typ += [CANDIDATE, CANDIDATE_BACK]
    return torch.tensor([src, dst]), torch.tensor(typ)


def batch_edges(
    vectors: torch.Tensor, th: Thresholds, candidates: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every graph's edges, flattened over the batch.

    Returns ``(graph (E,), ends (2, E) node ids within the graph, type (E,))``,
    sorted by graph, then the fixed edges in ``fixed_edges`` order (with ``candidates``,
    followed by ``candidate_edges``), then equality edges by (source, target).
    """
    b = len(vectors)
    dev = vectors.device
    f_ends, f_type = fixed_edges()
    if candidates:
        c_ends, c_type = candidate_edges()
        f_ends, f_type = torch.cat([f_ends, c_ends], 1), torch.cat([f_type, c_type])
    f_ends, f_type = f_ends.to(dev), f_type.to(dev)
    g_fixed = torch.arange(b, device=dev).repeat_interleave(f_type.numel())
    eq = equality(vectors, th).nonzero()  # (Q, 3): graph, source, target, sorted
    graph = torch.cat([g_fixed, eq[:, 0]])
    ends = torch.cat([f_ends.repeat(1, b), eq[:, 1:].T], 1)
    typ = torch.cat([f_type.repeat(b), torch.full((len(eq),), EQUAL, device=dev)])
    order = torch.sort(graph, stable=True).indices
    return graph[order], ends[:, order], typ[order]
