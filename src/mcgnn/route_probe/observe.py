"""What the agent perceives of a world: noisy node features and candidate moves.

The planner never sees the true move graph. It sees:

- **every node**, with a perceived block type (wrong with probability
  ``flip``), a perceived height (true height plus Gaussian noise of
  ``height_noise`` blocks), or nothing at all (probability ``unseen``);
- optionally **patches** of correlated error: ``patch_density`` patches per
  100 columns, each a disc of radius ``patch_radius`` columns in which every
  node is seen as one wrong type and every height is off by one shared amount
  (so averaging over neighbours does not undo it);
- **every candidate move**: each ordered pair of nodes in 4-adjacent columns,
  possible or not, with the perceived height difference as its feature;
- **where things are**: each node's column and perceived height relative to the
  target (the agent knows its own position, and where it saw the target).

Labels (training and scoring only): each node's true cost to the target, and
each candidate move's true cost (``inf`` when it is impossible).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from mcgnn.route_probe.worlds import TYPES, World, move_cost, neighbour_pairs

N_TYPES = len(TYPES)
NODE_FEATURES = N_TYPES + 3  # type one-hot, height / 4, unseen flag, target flag
HEIGHT_SCALE = 4.0


@dataclass(frozen=True)
class Noise:
    """How badly the agent perceives a world (``observe``)."""

    flip: float = 0.2
    height_noise: float = 0.6
    unseen: float = 0.1
    patch_density: float = 0.0
    patch_radius: int = 2


def observe(world: World, noise: Noise, rng: np.random.Generator) -> Data:
    """A world as one PyG graph of what the agent perceives (module docstring).

    Returns a ``Data`` with:
        x: ``(N, NODE_FEATURES)`` float, the perceived node features.
        edge_index: ``(2, P)`` long, every candidate move ``from → to``.
        edge_attr: ``(P, 1)`` float, the perceived height difference (/ 4).
        pos: ``(N, 3)`` float, ``(dx, dz, dy)`` from the target, in blocks
            (``dy`` perceived).
        cell: ``(N,)`` long, the node's column as ``x * W + z``.
        width: int, ``W``.
        y: ``(N,)`` float, the true cost to the target (``inf``: unreachable).
        move_cost: ``(P,)`` float, each candidate move's true cost (``inf``: impossible).
        start_index, target_index: ``(1,)`` long, the start and target nodes
            (named ``*_index`` so PyG offsets them when graphs are batched).
    """
    n = len(world.y)
    kind = world.kind.copy()
    flip = rng.random(n) < noise.flip
    kind[flip] = rng.integers(0, N_TYPES, int(flip.sum()))
    y_seen = world.y + rng.normal(0.0, noise.height_noise, n)
    # No draw at all without patches, so the default worlds keep their random stream.
    n_patches = 0
    if noise.patch_density:
        n_patches = int(rng.poisson(noise.patch_density * world.width**2 / 100))
    for _ in range(n_patches):
        centre = rng.integers(0, world.width, 2)
        inside = np.abs(world.col - centre).max(1) <= noise.patch_radius
        inside[world.target] = False
        kind[inside] = int(rng.integers(0, N_TYPES))
        y_seen[inside] += rng.normal(0.0, 1.5)
    unseen = rng.random(n) < noise.unseen
    unseen[world.target] = False  # the target was seen: that is how it is known
    x = np.zeros((n, NODE_FEATURES), dtype=np.float32)
    x[np.arange(n), kind] = 1.0
    x[:, N_TYPES] = y_seen / HEIGHT_SCALE
    x[unseen, : N_TYPES + 1] = 0.0
    x[unseen, N_TYPES + 1] = 1.0
    x[world.target, N_TYPES + 2] = 1.0

    pairs = neighbour_pairs(world.col, world.width)
    a, b = pairs
    dy_seen = np.where(unseen[a] | unseen[b], 0.0, y_seen[b] - y_seen[a])
    true = np.array([move_cost(world.y[i], world.y[j], world.kind[j]) for i, j in pairs.T.tolist()])
    dy_target = (y_seen - y_seen[world.target])[:, None]
    rel = np.concatenate([world.col - world.col[world.target], dy_target], 1)
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(pairs),
        edge_attr=torch.from_numpy((dy_seen / HEIGHT_SCALE).astype(np.float32))[:, None],
        pos=torch.from_numpy(rel.astype(np.float32)),
        cell=torch.from_numpy(world.col[:, 0] * world.width + world.col[:, 1]),
        width=world.width,
        y=torch.from_numpy(world.dist.astype(np.float32)),
        move_cost=torch.from_numpy(true.astype(np.float32)),
        start_index=torch.tensor([world.start]),
        target_index=torch.tensor([world.target]),
    )
