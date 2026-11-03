"""Experiments 2–5's fabric: GPS rounds over a step's graph tokens, reading the patches.

One module, configured per experiment (``mcgnn.fabrics.build_fabric``):

| Arm | Experiments | Tokens | Structure |
|---|---|---|---|
| ``gps_graph`` | 2, 2a, 3, 3a | action, screen, Qwen's nodes, edge tokens | none |
| ``gps_json`` | 4, 4a | action, the JSON document's tokens (with positions) | none |
| ``gps_structure`` | 5, 5a | as ``gps_graph`` | every encoding (below) |

**Token vectors** (``d`` wide), as the other arms' inputs, from frozen
Qwen3-Embedding vectors (``to_device``):

- the action: the base transformer's output at the CLS position + a learned
  action vector;
- the screen: the mean of the step's patch outputs + a learned screen vector;
- a Qwen node: ``text_proj(its words) + type_proj(its type word) + kind``
  (belief or command);
- an edge token: ``text_proj(its word) + kind`` (edge); a slot link, which
  has no word, a learned slot vector instead of ``text_proj``;
- a JSON token: ``text_proj(its vector over the document)`` + its position.

**Each of ``layers`` rounds**: ``BiasedGPSConv`` over each graph's tokens, then
``PatchReader`` (the tokens read the patches). The output is the action
token's final state, one vector per step.

**Experiment 5's structure** (``gps_structure``; ``graphs.structure``). Nothing else
differs from ``gps_graph`` except the MLP width, which is narrower so the
structure's parameters keep the count matched (``mcgnn.fabrics``: 5,688 against
6,530 at the trained size):

- the local conv in every round: PyG's ``GINEConv`` (Hu et al., ICLR 2020)
  along the token graph, each edge token joined to its source and target in
  both directions, its feature a learned vector per direction;
- per-token encodings: random-walk return probabilities and Laplacian
  eigenvectors with their eigenvalues, concatenated, mapped by an MLP and
  added to each token's vector. The eigenvectors' signs are flipped at random
  per graph in training (their sign is arbitrary);
- a per-head bias on every pair of tokens' attention score, the same in
  every round: by their distance on the token graph, by direction (a node
  and its edge), and by the words of the edge tokens on their shortest path
  (Graphormer's path encoding: a learned weight per hop, averaged over the
  path);
- a per-head bias on each token's reading of the patches, by its distance to
  the screen, and for a slot's object and its slot link, on the patches
  under the slot.

Runs in float32 (``mcgnn.policy``): PyG's scatter operations are not autocast-safe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.fabrics.layer import BiasedGPSConv, PatchReader
from mcgnn.fabrics.tokens import node_positions, place
from mcgnn.graphs.json_document import MAX_TOKENS as MAX_DOCUMENT_TOKENS
from mcgnn.graphs.structure import (
    ACTION,
    DIRECTIONS,
    ENCODING_DIM,
    LAP_K,
    N_DISTANCE,
    PATH_EDGES,
    RW_STEPS,
    SCREEN,
)
from mcgnn.targets.geometry import offset_features
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from mcgnn.fabrics.tokens import Placed
    from mcgnn.qwen_fusion import QwenGraph

KINDS = ("belief", "command", "edge")  # a token's kind embedding
EDGE_KIND = KINDS.index("edge")
MODES = ("graph", "json", "structure")


class GraphFabric(nn.Module):
    """The GPS fabric of experiments 2–5 (module docstring)."""

    def __init__(self, d: int, heads: int, layers: int, width: int, dropout: float, mode: str):
        """``width``: each round's MLP hidden units; ``mode``: one of ``MODES``."""
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode, self.heads = mode, heads
        self.text_proj = nn.Linear(TEXT_DIM, d)
        self.action_type = nn.Parameter(torch.zeros(d))
        self.patch_type = nn.Parameter(torch.zeros(d))
        self.offset_proj = nn.Linear(2, d)
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        if mode == "json":
            self.position = nn.Embedding(MAX_DOCUMENT_TOKENS, d)  # a token's place in its document
        else:
            self.screen_type = nn.Parameter(torch.zeros(d))
            self.type_proj = nn.Linear(TEXT_DIM, d)
            self.kind_embed = nn.Embedding(len(KINDS), d)
            self.slot_word = nn.Parameter(torch.zeros(d))  # a slot link's word (it has none)
        structure = mode == "structure"
        if structure:
            from torch_geometric.nn import GINEConv

            self.encoding_mlp = nn.Sequential(
                nn.Linear(ENCODING_DIM, d), nn.ReLU(), nn.Linear(d, d)
            )
            self.local_direction = nn.Embedding(4, d)  # into / out of an edge token, both ways
            self.distance_bias = nn.Embedding(N_DISTANCE, heads)
            self.direction_bias = nn.Embedding(len(DIRECTIONS), heads)
            self.path_weight = nn.Linear(d, PATH_EDGES * heads, bias=False)  # per hop, per head
            self.screen_bias = nn.Embedding(N_DISTANCE, heads)  # reading the patches
            self.slot_bias = nn.Parameter(torch.zeros(heads))  # a slot's own patches

            def local_conv() -> nn.Module:
                mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
                return GINEConv(mlp, edge_dim=d)

        self.rounds = nn.ModuleList(
            BiasedGPSConv(d, heads, width, dropout, local_conv() if structure else None)
            for _ in range(layers)
        )
        self.readers = nn.ModuleList(PatchReader(d, heads, dropout) for _ in range(layers))

    def forward(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph
    ) -> torch.Tensor:
        """``(G, d)``: each step's action token after the rounds.

        Args:
            patches: ``(G, 576, d)`` the base transformer's patch outputs.
            summary: ``(G, d)`` its output at the CLS position.
            graph: the steps' graphs (``qwen_fusion.QwenGraph``).
        """
        n_graphs = len(summary)
        placed = self._tokens(patches, summary, graph, n_graphs)
        memory = patches + self.offset_proj(self.offsets)[None] + self.patch_type  # (G, 576, d)
        x, self_bias, read_bias, local, edge_attr = placed.x, None, None, None, None
        if self.mode == "structure":
            encodings = self._encodings(graph)
            if not torch.equal(encodings.tok_count, placed.count):
                raise ValueError("the encodings' tokens differ from the graph's (wrong table?)")
            x = x + self.encoding_mlp(self._flip_signs(encodings.node, encodings.node_graph))
            self_bias = self._pair_bias(encodings, placed, n_graphs)
            read_bias = self._read_bias(encodings, placed, graph, n_graphs)
            local, edge_attr = self._local_edges(placed)
        empty = placed.batch.new_zeros(2, 0)
        for gps, reader in zip(self.rounds, self.readers, strict=True):
            kwargs = {"edge_attr": edge_attr} if local is not None else {}
            x = gps(x, local if local is not None else empty, placed.batch, self_bias, **kwargs)
            x = reader(x, placed.batch, memory, read_bias)
        return x[placed.first]  # each graph's token 0, its action

    # ---- tokens ---------------------------------------------------------------------------
    def _tokens(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph, n_graphs: int
    ) -> Placed:
        """Every token's starting vector, placed (``fabrics.tokens``)."""
        action = summary + self.action_type
        if self.mode == "json":  # the document's tokens, each with its position
            rank = node_positions(graph, n_graphs, 0)
            nodes = self.text_proj(graph.text) + self.position(rank)
            return place([action], nodes, graph.graph, [], n_graphs)
        screen = patches.mean(1) + self.screen_type
        nodes = (
            self.text_proj(graph.text) + self.type_proj(graph.type) + self.kind_embed(graph.kind)
        )
        at = node_positions(graph, n_graphs, 2)  # each node's local position
        edge = self.kind_embed.weight[EDGE_KIND]
        fabric = graph.fabric
        assert fabric is not None
        groups = [  # (vectors, graph, source, target), in graphs.structure.EDGE_GROUPS order
            (self.text_proj(graph.qq_type) + edge, graph.graph[graph.qq_index[0]],
             at[graph.qq_index[0]], at[graph.qq_index[1]]),
            (self.text_proj(graph.vision_type) + edge, graph.graph[graph.vision_node],
             torch.full_like(graph.vision_node, SCREEN), at[graph.vision_node]),
            ((self.slot_word + edge).expand(len(fabric.slot_link), -1),
             graph.graph[fabric.slot_link], torch.full_like(fabric.slot_link, SCREEN),
             at[fabric.slot_link]),
            (self.text_proj(graph.qa_type) + edge, graph.qa_index[1], at[graph.qa_index[0]],
             torch.full_like(graph.qa_index[1], ACTION)),
        ]  # fmt: skip
        return place([action, screen], nodes, graph.graph, groups, n_graphs)

    # ---- experiment 5's structure ---------------------------------------------------------
    @staticmethod
    def _encodings(graph: QwenGraph):
        if graph.fabric is None or graph.fabric.encodings is None:
            raise ValueError("experiment 5 reads a table built with structure=True")
        return graph.fabric.encodings

    def _flip_signs(self, node: torch.Tensor, node_graph: torch.Tensor) -> torch.Tensor:
        """In training, each graph's Laplacian eigenvectors with random signs.

        An eigenvector's sign is arbitrary; the return probabilities and the
        eigenvalues are kept as they are. Draws from torch's default generator,
        as dropout does.
        """
        if not self.training:
            return node
        signs = torch.randint(0, 2, (int(node_graph.max()) + 1 if len(node_graph) else 0, LAP_K),
                              device=node.device) * 2.0 - 1.0  # fmt: skip
        vectors = slice(RW_STEPS, RW_STEPS + LAP_K)
        out = node.clone()
        out[:, vectors] = node[:, vectors] * signs[node_graph]
        return out

    def _pair_bias(self, enc, placed: Placed, n_graphs: int) -> torch.Tensor:
        """``(G * heads, T_max, T_max)``: distance + direction + path-encoding bias per head."""
        t_max = int(placed.count.max())
        bias = self.distance_bias(enc.distance) + self.direction_bias(enc.direction)  # (P, h)
        # Path encoding: each edge token's vector, one weight per hop and head, averaged over
        # the edge tokens on the pair's shortest path (Graphormer).
        valid = enc.path >= 0  # (P, PATH_EDGES)
        flat = placed.first[enc.pair_graph][:, None] + enc.path.clamp(min=0)  # flat edge tokens
        # Each token's score for every hop and head, once; then looked up along the paths.
        per_token = self.path_weight(placed.x).view(-1, PATH_EDGES, self.heads)  # (N, hops, h)
        hop = torch.arange(PATH_EDGES, device=flat.device)
        weights = per_token[flat, hop]  # (P, PATH_EDGES, h): the n-th edge token's n-th weight
        counts = valid.sum(1, keepdim=True).clamp(min=1)
        bias = bias + (weights * valid[..., None]).sum(1) / counts
        dense = bias.new_zeros(n_graphs, t_max, t_max, self.heads)
        dense[enc.pair_graph, enc.pair_i, enc.pair_j] = bias
        return dense.permute(0, 3, 1, 2).reshape(n_graphs * self.heads, t_max, t_max)

    def _read_bias(self, enc, placed: Placed, graph: QwenGraph, n_graphs: int) -> torch.Tensor:
        """``(G * heads, T_max, 576)``: each token's bias on the patches.

        By its distance to the screen, plus the slot bias between a slot's
        object (and its slot link) and the patches under the slot.
        """
        t_max, n_patch = int(placed.count.max()), self.offsets.shape[0]
        to_screen = enc.pair_j == SCREEN
        per_token = placed.x.new_zeros(n_graphs, t_max, self.heads)
        per_token[enc.pair_graph[to_screen], enc.pair_i[to_screen]] = self.screen_bias(
            enc.distance[to_screen]
        )
        dense = per_token[:, :, None, :].expand(-1, -1, n_patch, -1).clone()  # (G, T, 576, h)
        fabric = graph.fabric
        assert fabric is not None
        if graph.slot_index.shape[1]:
            # The slot links' tokens: after the graph's nodes and its Qwen and screen edges.
            patch = graph.slot_index[0] % n_patch
            step = graph.slot_index[0] // n_patch
            node = graph.slot_index[1]
            node_local = node_positions(graph, n_graphs, 2)[node]
            link_local = self._slot_link_local(graph, placed, n_graphs)[fabric.slot_patch_link]
            for local in (node_local, link_local):
                dense[step, local, patch] += self.slot_bias
        return dense.permute(0, 3, 1, 2).reshape(n_graphs * self.heads, t_max, n_patch)

    @staticmethod
    def _slot_link_local(graph: QwenGraph, placed: Placed, n_graphs: int) -> torch.Tensor:
        """``(L,)`` each slot link token's local position in its graph."""
        fabric = graph.fabric
        assert fabric is not None
        link_graph = graph.graph[fabric.slot_link]
        nodes = torch.bincount(graph.graph, minlength=n_graphs)
        links_before = torch.bincount(graph.graph[graph.qq_index[0]], minlength=n_graphs)
        links_before = links_before + torch.bincount(graph.graph[graph.vision_node],
                                                     minlength=n_graphs)  # fmt: skip
        order = torch.sort(link_graph, stable=True).indices
        counts = torch.bincount(link_graph, minlength=n_graphs)
        start = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(link_graph)
        rank[order] = (
            torch.arange(len(link_graph), device=link_graph.device) - start[link_graph[order]]
        )
        return 2 + nodes[link_graph] + links_before[link_graph] + rank

    def _local_edges(self, placed: Placed) -> tuple[torch.Tensor, torch.Tensor]:
        """The token graph's edges for GINEConv, both ways, and their direction vectors."""
        source, target = placed.edge_ends
        e = placed.edge_token
        index = torch.cat([torch.stack([source, e]), torch.stack([e, target]),
                           torch.stack([e, source]), torch.stack([target, e])], 1)  # fmt: skip
        kinds = torch.arange(4, device=e.device).repeat_interleave(len(e))
        return index, self.local_direction(kinds)
