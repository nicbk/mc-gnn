"""A batch of steps' graphs as tokens, in the order ``graphs.structure`` numbers them.

Per step (graph ``g``), the tokens are, by local position:

    0: the action, 1: the screen (if the fabric has one), then Qwen's nodes in
    the table's order, then one token per edge: Qwen's edges, the screen's edges
    to nodes, the slot links, the edges into the action.

Every token's starting vector is built by ``GraphTokens`` (``mcgnn.fabrics.graph``);
this module only places them. ``place`` returns one flat batch sorted by graph,
then local position, which is the layout PyTorch Geometric's layers and
``to_dense_batch`` take, and the order the encodings are stored in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mcgnn.qwen_fusion import QwenGraph


@dataclass
class Placed:
    """One batch's tokens, flat, sorted by (graph, local position). ``N`` tokens in all."""

    x: torch.Tensor  # (N, d) the tokens' starting vectors
    batch: torch.Tensor  # (N,) int64 each token's graph
    local: torch.Tensor  # (N,) int64 each token's position within its graph
    edge_ends: torch.Tensor  # (2, K) int64 flat (source, target) token of every edge token
    edge_token: torch.Tensor  # (K,) int64 flat index of every edge token
    count: torch.Tensor  # (G,) int64 tokens per graph
    first: torch.Tensor  # (G,) int64 flat index of each graph's token 0 (its action)


def node_positions(graph: QwenGraph, n_graphs: int, first_node: int) -> torch.Tensor:
    """``(Q,)`` each Qwen node's local position: ``first_node`` + its rank in its graph."""
    return first_node + _rank(graph.graph, n_graphs)


def place(
    fixed: list[torch.Tensor],
    nodes: torch.Tensor,
    node_graph: torch.Tensor,
    edges: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    n_graphs: int,
) -> Placed:
    """Sort a batch's tokens into the flat layout (module docstring).

    Args:
        fixed: each ``(G, d)``, one token per graph at local positions 0, 1, …
            (the action, then the screen if any).
        nodes: ``(Q, d)`` Qwen's nodes (or a document's tokens), in table
            order.
        node_graph: ``(Q,)`` their graphs.
        edges: one ``(vectors (k, d), graph (k,), source (k,), target (k,))``
            per edge group, in ``graphs.structure.EDGE_GROUPS`` order, each in
            table order; ``source`` and ``target`` are local positions.
        n_graphs: ``G``.
    """
    dev = nodes.device
    n_fixed = len(fixed)
    node_local = n_fixed + _rank(node_graph, n_graphs)
    n_nodes = torch.bincount(node_graph, minlength=n_graphs)
    edge_vec = torch.cat([e[0] for e in edges]) if edges else nodes.new_zeros(0, nodes.shape[1])
    edge_graph = torch.cat([e[1] for e in edges]) if edges else node_graph.new_zeros(0)
    ends = torch.stack([torch.cat([e[2] for e in edges]), torch.cat([e[3] for e in edges])]) if (
        edges
    ) else node_graph.new_zeros(2, 0)  # fmt: skip
    # Edge tokens follow the nodes, in group order then table order (a stable sort keeps it).
    edge_local = n_fixed + n_nodes[edge_graph] + _rank(edge_graph, n_graphs)
    graphs = torch.arange(n_graphs, device=dev)
    x = torch.cat([*fixed, nodes, edge_vec])
    batch = torch.cat([*([graphs] * n_fixed), node_graph, edge_graph])
    local = torch.cat(
        [*(torch.full_like(graphs, i) for i in range(n_fixed)), node_local, edge_local]
    )
    count = n_fixed + n_nodes + torch.bincount(edge_graph, minlength=n_graphs)
    first = torch.cumsum(count, 0) - count
    order = torch.argsort(batch * (int(count.max()) + 1) + local)  # by graph, then position
    # Sorted so, a graph's tokens are contiguous and in local order: flat = first + local.
    return Placed(
        x=x[order],
        batch=batch[order],
        local=local[order],
        edge_ends=first[edge_graph] + ends,
        edge_token=first[edge_graph] + edge_local,
        count=count,
        first=first,
    )


def _rank(graph: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """``(n,)`` each item's rank among the items of its graph, in their given order.

    Items of a graph need not be contiguous (edge groups are concatenated), so
    the rank is taken after a stable sort by graph.
    """
    order = torch.sort(graph, stable=True).indices
    counts = torch.bincount(graph, minlength=n_graphs)
    start = torch.cumsum(counts, 0) - counts
    ranks = torch.empty_like(graph)
    ranks[order] = torch.arange(len(graph), device=graph.device) - start[graph[order]]
    return ranks
