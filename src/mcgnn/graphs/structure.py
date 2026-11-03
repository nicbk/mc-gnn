"""A step's graph as tokens, and experiment 5's structural encodings of it (the proposal's runs).

The proposal's graph arms (``mcgnn.fabrics``) read a step's graph as a set of
tokens (user, 2026-11-03), in this order:

    0: the action, 1: the screen (the patches), 2 … 1 + n: Qwen's n nodes,
    then one token per edge: Qwen's edges, the screen's edges to nodes, the slot
    links, and the edges into the action, each group in the table's order.

Every edge is a token of its own, carrying its word. Experiments 2–3a are
given no more than the tokens. Experiment 5 is also told how they are
connected (user, 2026-11-03), through the encodings here, all computed on the
**token graph**: the graph with each edge split by its token, so each edge
token is joined to its source and to its target (``incidence``).

- **Random-walk return probabilities** (Dwivedi et al., ICLR 2022, eq. 10):
  PyTorch Geometric's ``AddRandomWalkPE`` on the undirected token graph, the
  exact probability that a walk choosing uniformly among neighbours is back
  where it started. The token graph is bipartite (vertex, edge token, vertex,
  …), so a walk can only return at even steps: steps 2, 4, …, 32 are kept
  (``RW_STEPS`` values).
- **Laplacian eigenvectors**: the ``LAP_K`` eigenvectors of the symmetric
  normalised Laplacian (PyTorch Geometric's ``get_laplacian``) with the
  smallest non-zero eigenvalues, and those eigenvalues, as PyG's
  ``AddLaplacianEigenvectorPE`` computes them for small graphs (``eigh``; it
  needs scipy for the rest, which the images do not carry). A graph with fewer
  eigenvectors is padded with zeros, eigenvalue included (a real one is > 0).
  Their signs are arbitrary: the fabric flips them at random in training.
- **Shortest-path distance** between every pair of tokens on the undirected
  token graph, in ``N_DISTANCE`` buckets: 0 … ``MAX_DISTANCE``, longer, and
  unreachable (Graphormer, Ying et al., NeurIPS 2021).
- **Direction**, for a node and an edge token it is incident to:
  ``DIRECTIONS`` names the five cases (none, and the four of source/target
  seen from either side).
- **The edge tokens on the shortest path** between every pair (up to
  ``PATH_EDGES``, -1 padded): the fabric's Graphormer path encoding averages
  their words.

Only arrays: ``mcgnn.graphs.tensors.build`` stores them per tick with the
table (``structure=True``), so training and evaluation read the same ones.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch

ACTION, SCREEN = 0, 1  # the two tokens every step has
FIRST_NODE = 2  # Qwen's first node's token
RW_STEPS = 16  # return probabilities at steps 2, 4, …, 2 * RW_STEPS
LAP_K = 8  # Laplacian eigenvectors (and their eigenvalues)
ENCODING_DIM = RW_STEPS + 2 * LAP_K  # per token: return probabilities, eigenvectors, eigenvalues
MAX_DISTANCE = 8  # token-graph hops (4 of the original graph's)
N_DISTANCE = MAX_DISTANCE + 3  # 0 … MAX_DISTANCE, longer, unreachable
FARTHER, UNREACHABLE = MAX_DISTANCE + 1, MAX_DISTANCE + 2
PATH_EDGES = 4  # edge tokens kept per shortest path
DIRECTIONS = ("none", "source to its edge", "edge to its target", "edge to its source",
              "target to its edge")  # fmt: skip
EDGE_GROUPS = ("links", "screen", "slot", "action")  # the edge tokens' groups, in order

Int = npt.NDArray[np.int64]


def incidence(
    n_nodes: int, edges: Int, vision: Int, slot_nodes: Int, action: Int
) -> tuple[Int, Int]:
    """Each edge token's (source, target) token, in token order; and its group (``EDGE_GROUPS``).

    ``edges`` ``(E, ≥2)``: Qwen's edges (local node indices first); ``vision``
    ``(V, ≥1)``: nodes the screen shows; ``slot_nodes`` ``(S,)``: nodes with a
    slot link; ``action`` ``(A, ≥1)``: nodes with an edge into the action.
    Returns ``(K, 2)`` int64 and ``(K,)`` int64, ``K = E + V + S + A``.
    """
    node = lambda i: FIRST_NODE + np.asarray(i, dtype=np.int64)  # noqa: E731
    pairs = [
        np.stack([node(edges[:, 0]), node(edges[:, 1])], 1) if len(edges) else np.zeros((0, 2)),
        np.stack([np.full(len(vision), SCREEN), node(vision[:, 0])], 1)
        if len(vision) else np.zeros((0, 2)),
        np.stack([np.full(len(slot_nodes), SCREEN), node(slot_nodes)], 1)
        if len(slot_nodes) else np.zeros((0, 2)),
        np.stack([node(action[:, 0]), np.full(len(action), ACTION)], 1)
        if len(action) else np.zeros((0, 2)),
    ]  # fmt: skip
    groups = np.concatenate([np.full(len(p), g) for g, p in enumerate(pairs)])
    return np.concatenate(pairs).astype(np.int64).reshape(-1, 2), groups.astype(np.int64)


@dataclass
class Encodings:
    """One step's structural encodings; ``T`` tokens (``2 + n_nodes + K``)."""

    node: npt.NDArray[np.float32]  # (T, ENCODING_DIM): return probabilities, eigvecs, eigvals
    distance: npt.NDArray[np.int8]  # (T, T) bucket (0 … N_DISTANCE - 1)
    direction: npt.NDArray[np.int8]  # (T, T) index into DIRECTIONS
    path: npt.NDArray[np.int16]  # (T, T, PATH_EDGES) edge tokens on the path (-1: none)


def encode(n_nodes: int, pairs: Int) -> Encodings:
    """The encodings of a step with ``n_nodes`` Qwen nodes and edge tokens ``pairs``."""
    n_tokens = FIRST_NODE + n_nodes + len(pairs)
    first_edge = FIRST_NODE + n_nodes
    neighbours: list[list[int]] = [[] for _ in range(n_tokens)]
    direction = np.zeros((n_tokens, n_tokens), dtype=np.int8)
    for k, (source, target) in enumerate(pairs.tolist()):
        e = first_edge + k
        for a, b in ((source, e), (e, target)):
            neighbours[a].append(b)
            neighbours[b].append(a)
        direction[source, e], direction[e, target] = 1, 2
        direction[e, source], direction[target, e] = 3, 4
    distance, path = _paths(neighbours, first_edge)
    with _one_torch_thread():
        node = np.concatenate([_return_probabilities(neighbours), _laplacian(neighbours)], 1)
    return Encodings(node=node, distance=distance, direction=direction, path=path)


@contextmanager
def _one_torch_thread() -> Iterator[None]:
    """Torch on one CPU thread for the duration, then as before.

    A tick's matrices are at most about 100 × 100, so more threads only
    contend: measured on 4 cores, ``AddRandomWalkPE`` took 61 ms a tick with 4
    threads and 0.5 ms with 1, which over a table's 66,653 ticks is the
    difference between a build past ``e5_graphs``' hard stop and about 5 minutes.
    """
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _undirected_edges(neighbours: list[list[int]]) -> torch.Tensor:
    import torch  # lazily: the graph package also runs in Qwen's image, which needs none of this

    pairs = [(a, b) for a, near in enumerate(neighbours) for b in near]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()  # (2, 2K')


def _return_probabilities(neighbours: list[list[int]]) -> npt.NDArray[np.float32]:
    """``(T, RW_STEPS)``: PyG's ``AddRandomWalkPE`` at the even steps 2 … 2 * RW_STEPS."""
    from torch_geometric.data import Data
    from torch_geometric.transforms import AddRandomWalkPE

    data = Data(edge_index=_undirected_edges(neighbours), num_nodes=len(neighbours))
    walks = AddRandomWalkPE(walk_length=2 * RW_STEPS)(data).random_walk_pe  # (T, 2 RW_STEPS)
    return walks[:, 1::2].numpy().astype(np.float32)  # steps 2, 4, …: the only returns possible


def _laplacian(neighbours: list[list[int]]) -> npt.NDArray[np.float32]:
    """``(T, 2 LAP_K)``: eigenvectors of the smallest non-zero eigenvalues, then the values."""
    from torch_geometric.utils import get_laplacian, to_dense_adj

    n = len(neighbours)
    index, weight = get_laplacian(_undirected_edges(neighbours), normalization="sym", num_nodes=n)
    laplacian = to_dense_adj(index, edge_attr=weight, max_num_nodes=n)[0].double().numpy()
    values, vectors = np.linalg.eigh(laplacian)  # ascending
    keep = values > 1e-6  # the non-trivial ones (one zero eigenvalue per component)
    values, vectors = values[keep][:LAP_K], vectors[:, keep][:, :LAP_K]
    out = np.zeros((n, 2 * LAP_K), dtype=np.float32)
    out[:, : vectors.shape[1]] = vectors
    out[:, LAP_K : LAP_K + len(values)] = values  # the same eigenvalues on every token
    return out


def _paths(neighbours: list[list[int]], first_edge: int) -> tuple[np.ndarray, np.ndarray]:
    """Breadth-first search from every token: distance buckets and each path's edge tokens."""
    n = len(neighbours)
    distance = np.full((n, n), UNREACHABLE, dtype=np.int8)
    path = np.full((n, n, PATH_EDGES), -1, dtype=np.int16)
    for start in range(n):
        parent = {start: -1}
        hops = {start: 0}
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b in neighbours[a]:
                if b not in hops:
                    hops[b], parent[b] = hops[a] + 1, a
                    queue.append(b)
        for end, h in hops.items():
            distance[start, end] = h if h <= MAX_DISTANCE else FARTHER
            on_path, at = [], parent[end]
            while at not in (-1, start):  # the vertices strictly between, from the end back
                if at >= first_edge:
                    on_path.append(at)
                at = parent[at]
            if end >= first_edge and end != start:
                on_path.insert(0, end)
            if start >= first_edge and end != start:
                on_path.append(start)
            on_path.reverse()  # from start to end
            path[start, end, : min(len(on_path), PATH_EDGES)] = on_path[:PATH_EDGES]
    return distance, path
