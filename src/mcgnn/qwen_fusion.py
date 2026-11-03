"""System 1's reading of Qwen's graph: E5's arms and the proposal's (features/system2-graph).

Each decision step has one graph (``mcgnn.graphs.batch``): the router's 576
patch outputs, the nodes Qwen wrote (held between its 1 s calls), and one
action node, which starts from the router's summary and whose output is the
step vector the temporal stack reads (as in E1–E4, ``mcgnn.fusion``).

**Node and edge features.** A Qwen node starts as
``text_proj(text) + type_proj(type) + kind`` (belief or command), where
``text`` and ``type`` are the frozen Qwen3-Embedding vectors of its words
(``mcgnn.text_embedding``). An edge's feature is ``edge_proj(type)`` of its
type word ("targets", "shows", "controls", "readout", or one of Qwen's own),
plus ``offset_proj(offset)`` on edges leaving a patch (its position on
screen, as E1–E4). Patch nodes are sources only, never updated.

**Edges** (``graphs.assemble``): patch → action from every patch (always);
patch → node from every patch of the step for each node Qwen linked
"vision" to; patch → node from the patches under a lettered slot; Qwen's
edges among its nodes; node → action (command heads, Qwen's own action
edges, and the readout fallback).

**The arms** (user, 2026-10-13: "over the same nodes"; the rest of the policy
fixed):

- ``qwen_dense`` (A): the same rounds as B with every edge replaced by full
  attention: the action node and every Qwen node attend to all of the
  step's nodes (action, Qwen's nodes, patches), and Qwen's edges are not
  used, so it sees what Qwen wrote but not how Qwen connected it (nor the
  edge-type words, slot links or "vision" routing). The non-GNN baseline.
  Everything else matches B (user, 2026-10-15: "all other variables/
  architecture decisions kept equivalent to arm B other than using fully
  connected transformer"): the rounds, width, heads, the residual,
  LayerNorm and feed-forward of each round, patches as fixed sources, and
  the patches' offset features (on B's patch edges; added to A's patch
  tokens).
- ``qwen_transformer`` (B): a graph transformer (``TransformerConv``) along
  the edges, one convolution per relation, edge features as above.
- ``qwen_gcn`` (C): a graph convolution along the same edges with mean
  aggregation and no attention (``MeanConv``): each node averages
  ``W (h_source + edge)`` over its incoming edges of a relation.

The proposal's experiments (features/proposal-experiments/index.md; user,
2026-11-03) add two arms; everything else is shared as above:

- ``qwen_gat`` (experiment 5): a graph attention network (Veličković et
  al., 2018; PyTorch Geometric's ``GATConv``) along the same edges as B, one
  convolution per relation. The edge features enter the attention scores
  only: unlike B's, a GAT's messages are the source nodes alone.
- ``qwen_json`` (experiment 4): A's plain transformer over the tokens of
  the graph's JSON document (``graphs.json_document``) in place of Qwen's
  nodes. A token starts as ``text_proj(its vector)`` plus a learned
  embedding of its position in the document (A's nodes are a set and need
  none; a document is a sequence). Its vector is Qwen3-Embedding's
  normalised final state at that token over the whole document
  (``to_device``'s ``node_vectors``); a token has no type or kind.

**Parameter counts.** A, the GAT and the JSON arm each widen their
feed-forward layers until their module has as many parameters as B's
(``matched_ffn_width``), as A did in E5 (user, 2026-10-15), so capacity is
not a difference between arms (the proposal: "approximately constant").

Layer count, width and heads are shared (``PolicyConfig.graph_layers``,
``d_model``, ``heads``). These implementation choices are the agent's
(2026-10-14) and await the user's review (e5-spec.md).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import vision_edges
from mcgnn.graphs.json_document import MAX_TOKENS as MAX_DOCUMENT_TOKENS
from mcgnn.targets.geometry import offset_features
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from mcgnn.graphs.batch import GraphBatch

# Every arm that reads a graph table, through the same training and evaluation pipeline.
# ``patch_transformer`` (experiment 1, ``mcgnn.patch_fusion``) reads the ``none`` view's
# table, which has no Qwen node, so its graph is always empty; it is built by
# ``build_fusion``, not by ``QwenGraphFusion``.
PATCH_ARM = "patch_transformer"
QWEN_ARMS = ("qwen_dense", "qwen_transformer", "qwen_gcn", "qwen_gat", "qwen_json", PATCH_ARM)
DENSE_ARMS = ("qwen_dense", "qwen_json")  # full attention, no edges (``_dense``)
# Arms whose feed-forward width is set to give B's parameter count (module docstring).
MATCHED_ARMS = ("qwen_dense", "qwen_gat", "qwen_json", PATCH_ARM)
N_KINDS = 2  # belief, command (graphs.tensors.NODE_KINDS)
RELATIONS = (
    ("patch", "reads", "action"),
    ("patch", "shows", "qwen"),
    ("patch", "slot", "qwen"),
    ("qwen", "links", "qwen"),
    ("qwen", "to", "action"),
)


@dataclass
class QwenGraph:
    """A batch's graphs on the device (``graphs.batch.GraphBatch`` with vectors looked up).

    ``Q`` Qwen nodes, ``G`` graphs (decision steps). Text vectors are
    ``(…, TEXT_DIM)`` float32, from the run's text table.
    """

    text: torch.Tensor  # (Q, TEXT_DIM) node texts
    type: torch.Tensor  # (Q, TEXT_DIM) node type words
    kind: torch.Tensor  # (Q,) int64
    graph: torch.Tensor  # (Q,) int64: each node's graph
    qq_index: torch.Tensor  # (2, E)
    qq_type: torch.Tensor  # (E, TEXT_DIM)
    vision_node: torch.Tensor  # (V,)
    vision_type: torch.Tensor  # (V, TEXT_DIM)
    slot_index: torch.Tensor  # (2, S) patch (global) → node
    qa_index: torch.Tensor  # (2, A) node → action (graph)
    qa_type: torch.Tensor  # (A, TEXT_DIM)

    def graphs(self, first: int, stop: int, patches: int = PATCHES) -> QwenGraph:
        """Graphs ``first … stop - 1`` only, renumbered from 0 (a micro-batch's steps).

        Nodes and edges of other graphs are dropped; every index is shifted so
        graph ``first`` becomes graph 0, as ``collate`` would have numbered it.
        """
        keep = (self.graph >= first) & (self.graph < stop)  # (Q,)
        new_id = torch.cumsum(keep.long(), 0) - 1  # a kept node's new index
        qq = keep[self.qq_index[0]]  # both ends share a graph
        vision = keep[self.vision_node]
        slot = keep[self.slot_index[1]]
        qa = keep[self.qa_index[0]]
        return QwenGraph(
            text=self.text[keep],
            type=self.type[keep],
            kind=self.kind[keep],
            graph=self.graph[keep] - first,
            qq_index=new_id[self.qq_index[:, qq]],
            qq_type=self.qq_type[qq],
            vision_node=new_id[self.vision_node[vision]],
            vision_type=self.vision_type[vision],
            slot_index=torch.stack(
                [self.slot_index[0, slot] - first * patches, new_id[self.slot_index[1, slot]]]
            ),
            qa_index=torch.stack([new_id[self.qa_index[0, qa]], self.qa_index[1, qa] - first]),
            qa_type=self.qa_type[qa],
        )


class MeanConv(nn.Module):
    """Arm C's convolution: ``out[t] = mean over edges s→t of W (x_s + e)``; none: zeros."""

    def __init__(self, d: int):
        """One linear map per relation."""
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """``x``: (source, target) features, or one tensor when both ends are one node type."""
        source, target = x if isinstance(x, tuple) else (x, x)
        messages = self.lin(source[edge_index[0]] + edge_attr)  # (E, d)
        out = torch.zeros_like(target).index_add_(0, edge_index[1], messages)
        count = torch.zeros(len(target), device=target.device).index_add_(
            0, edge_index[1], torch.ones(edge_index.shape[1], device=target.device)
        )
        return out / count.clamp(min=1.0)[:, None]


def _count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def matched_ffn_width(
    d: int, heads: int, layers: int, arm: str = "qwen_dense", used_only: bool = False
) -> int:
    """The feed-forward width that gives ``arm`` arm B's parameter count (within one unit).

    The yardstick is B's module as E5 trained it (36,250,624 parameters at
    ``d`` 512, 8 heads, 4 rounds), whatever ``used_only``: the proposal's arms
    then have as many parameters, all used, as E5's B had in all. Counts
    ``arm``'s module at B's width, then adds the hidden units the difference
    buys (one unit costs ``2 d + 1`` in each of the arm's feed-forwards).
    Built on the meta device (no memory). An arm with more parameters than B
    (none so far) keeps B's width.
    """
    with torch.device("meta"):
        b = _count(QwenGraphFusion(d, heads, layers, "qwen_transformer"))  # E5's B, as trained
        a = _count(build_fusion(d, heads, layers, arm, 2 * d, used_only))
        # What one more hidden unit costs: 2 d + 1 for each feed-forward the arm has.
        per_unit = _count(build_fusion(d, heads, layers, arm, 2 * d + 1, used_only)) - a
    return 2 * d + max(0, round((b - a) / per_unit))


def build_fusion(
    d: int,
    heads: int,
    layers: int,
    arm: str,
    ffn_width: int | None = None,
    used_only: bool = False,
) -> nn.Module:
    """The module of ``arm`` (any of ``QWEN_ARMS``), called as ``module(patches, summary, graph)``.

    ``ffn_width``: as ``QwenGraphFusion``'s; by default a matched arm's width
    comes from ``matched_ffn_width``. ``used_only``: build only the parameters
    the arm's output depends on (``QwenGraphFusion``); experiment 1's
    transformer is always built so.
    """
    if arm != PATCH_ARM:
        return QwenGraphFusion(d, heads, layers, arm, ffn_width, used_only)
    from mcgnn.patch_fusion import PatchTransformer

    width = ffn_width
    if width is None:
        width = matched_ffn_width(d, heads, layers, arm, used_only=True)
    return PatchTransformer(d, heads, layers, width)


class QwenGraphFusion(nn.Module):
    """One step vector per graph from the router's outputs and Qwen's graph."""

    def __init__(
        self,
        d: int,
        heads: int,
        layers: int,
        arm: str,
        ffn_width: int | None = None,
        used_only: bool = False,
    ):
        """Build the node and edge encoders and ``layers`` rounds of the arm's mixing.

        ``ffn_width``: the feed-forward hidden width; by default ``2 d``, and for
        the ``MATCHED_ARMS`` the width that matches B's parameter count
        (``matched_ffn_width``).

        ``used_only`` (the proposal's runs, ``PolicyConfig.used_parameters_only``):
        build only parameters the action's output depends on. E5's modules (False,
        so their checkpoints still load) had two kinds it never read:

        - the edge features (``edge_proj``, ``slot_edge``, ``reads_edge``) in the
          dense arms, which read no edge;
        - the last round's update of Qwen's nodes: its convolutions into the
          nodes, and the nodes' LayerNorm and feed-forward. The action reads
          the nodes only in the rounds before (no round follows the last), so
          with ``used_only`` the last round updates the action node alone.
        """
        super().__init__()
        if arm not in QWEN_ARMS or arm == PATCH_ARM:
            raise ValueError(f"arm must be one of {QWEN_ARMS} but {PATCH_ARM}, got {arm!r}")
        self.arm = arm
        self.used_only = used_only
        # The node types each round updates: in the last, only the action with ``used_only``.
        self.updated = [
            ("action",) if used_only and i == layers - 1 else ("qwen", "action")
            for i in range(layers)
        ]
        self.text_proj = nn.Linear(TEXT_DIM, d)
        if arm != "qwen_json":  # a JSON token has no type or kind, only its vector and place
            self.type_proj = nn.Linear(TEXT_DIM, d)
            self.kind_embed = nn.Embedding(N_KINDS, d)
        self.offset_proj = nn.Linear(2, d)
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        if arm not in DENSE_ARMS or not used_only:
            # Edge features, read only by the arms that pass messages along edges (B, C and
            # the GAT); E5's dense arms created them unread (``used_only``, above).
            self.edge_proj = nn.Linear(TEXT_DIM, d)
            self.slot_edge = nn.Parameter(torch.zeros(d))  # a slot link's type (no word)
            self.reads_edge = nn.Parameter(torch.zeros(d))  # the patch → action skip's type
        if arm in DENSE_ARMS:
            # Each round: the action and Qwen's nodes attend to all nodes (B's convolution,
            # with every node a neighbour); then the same residual, norm and FFN as B.
            self.attns = nn.ModuleList(
                nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)
            )
            self.patch_type = nn.Parameter(torch.zeros(d))
            self.action_type = nn.Parameter(torch.zeros(d))
            if arm == "qwen_json":  # a token's place in its document (module docstring)
                self.position = nn.Embedding(MAX_DOCUMENT_TOKENS, d)
        else:
            from torch_geometric.nn import GATConv, HeteroConv, TransformerConv

            warnings.filterwarnings("ignore", message="There exist node types")

            def conv() -> nn.Module:
                if arm == "qwen_transformer":
                    return TransformerConv((d, d), d // heads, heads=heads, edge_dim=d)
                if arm == "qwen_gat":
                    # No self-loops: a relation joins two node types (patch to Qwen node,
                    # Qwen node to action), where a self-loop has no meaning; each round's
                    # residual keeps a node's own state, as in B.
                    return GATConv(
                        (d, d), d // heads, heads=heads, edge_dim=d, add_self_loops=False
                    )
                return MeanConv(d)

            # Each round convolves the relations into the node types it updates.
            self.convs = nn.ModuleList(
                HeteroConv({r: conv() for r in RELATIONS if r[2] in types}, aggr="sum")
                for types in self.updated
            )
        self.norms = nn.ModuleList(
            nn.ModuleDict({t: nn.LayerNorm(d) for t in types}) for types in self.updated
        )
        # Arm A's feed-forward layers are widened so the module has as many parameters as
        # B's (user, 2026-10-15): B's extra parameters are its per-edge-kind attention, which a
        # plain transformer does not have; matching capacity this way keeps A free of any
        # edge distinction while removing parameter count as a difference between them. The
        # GAT and JSON arms are matched to B the same way (module docstring).
        if ffn_width is not None:
            hidden = ffn_width
        elif arm in MATCHED_ARMS:
            hidden = matched_ffn_width(d, heads, layers, arm, used_only)
        else:
            hidden = 2 * d
        self.ffns = nn.ModuleList(
            nn.ModuleDict(
                {
                    t: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d)
                    )
                    for t in types
                }
            )
            for types in self.updated
        )

    def node_init(self, graph: QwenGraph) -> torch.Tensor:
        """``(Q, d)`` Qwen nodes' starting features (a JSON token's: its vector alone)."""
        if self.arm == "qwen_json":  # its position is added in ``_dense``
            return self.text_proj(graph.text)
        return self.text_proj(graph.text) + self.type_proj(graph.type) + self.kind_embed(graph.kind)

    def forward(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph
    ) -> torch.Tensor:
        """``(G, d)`` the action nodes' outputs.

        Args:
            patches: ``(G, 576, d)`` the router's patch outputs.
            summary: ``(G, d)`` the router's summary (the action node's start).
            graph: the batch's Qwen graphs (``QwenGraph``), ``G`` of them.
        """
        if self.arm in DENSE_ARMS:
            return self._dense(patches, summary, graph)
        g, n_patch, d = patches.shape
        x = {
            "patch": patches.reshape(g * n_patch, d),
            "qwen": self.node_init(graph),
            "action": summary,
        }
        edges, attrs = self._edges(g, n_patch, graph)
        for conv, norms, ffns, types in zip(
            self.convs, self.norms, self.ffns, self.updated, strict=True
        ):
            out = conv(x, edges, edge_attr_dict=attrs)
            for t in types:
                if t in out:
                    h = norms[t](x[t] + out[t])
                    x[t] = h + ffns[t](h)
        return x["action"]

    def _edges(
        self, g: int, n_patch: int, graph: QwenGraph
    ) -> tuple[dict[tuple[str, str, str], torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
        """Every relation's edge index and features for ``g`` graphs."""
        dev = self.offsets.device
        patch_ids = torch.arange(g * n_patch, device=dev)
        shows, which = vision_edges(graph.vision_node, graph.graph, n_patch)
        edges = {
            ("patch", "reads", "action"): torch.stack([patch_ids, patch_ids // n_patch]),
            ("patch", "shows", "qwen"): shows,
            ("patch", "slot", "qwen"): graph.slot_index,
            ("qwen", "links", "qwen"): graph.qq_index,
            ("qwen", "to", "action"): graph.qa_index,
        }
        offset = self.offset_proj(self.offsets)  # (576, d)
        attrs = {
            ("patch", "reads", "action"): offset.repeat(g, 1) + self.reads_edge,
            # A patch's offset is by its position within its step (global id mod 576).
            ("patch", "shows", "qwen"): offset[shows[0] % n_patch]
            + self.edge_proj(graph.vision_type)[which],
            ("patch", "slot", "qwen"): offset[graph.slot_index[0] % n_patch] + self.slot_edge,
            ("qwen", "links", "qwen"): self.edge_proj(graph.qq_type),
            ("qwen", "to", "action"): self.edge_proj(graph.qa_type),
        }
        return edges, attrs

    def _dense(
        self, patches: torch.Tensor, summary: torch.Tensor, graph: QwenGraph
    ) -> torch.Tensor:
        """Arm A: B's rounds with full attention in place of the edges; the action's output.

        Queries: the action node and the step's Qwen nodes (padded per graph);
        keys and values: those and the 576 patches, which stay fixed (sources
        only, as in B) and carry the same offset features as B's patch edges.
        The JSON arm runs the same rounds, its nodes being a document's tokens
        in order, each with its position's embedding added.
        """
        g, n_patch, d = patches.shape
        nodes = self.node_init(graph)  # (Q, d)
        counts = torch.bincount(graph.graph, minlength=g)  # (G,)
        width = int(counts.max()) if len(nodes) else 0
        # Each node's slot in its graph's padded row: its rank among its graph's nodes.
        first = torch.cumsum(counts, 0) - counts  # (G,)
        rank = torch.arange(len(nodes), device=nodes.device) - first[graph.graph]
        if self.arm == "qwen_json":  # rank is the token's position (< MAX_DOCUMENT_TOKENS)
            nodes = nodes + self.position(rank)
        qwen = nodes.new_zeros(g, width, d)
        qwen[graph.graph, rank] = nodes
        pad = torch.arange(width, device=nodes.device)[None, :] >= counts[:, None]  # (G, width)
        fixed = patches + self.offset_proj(self.offsets)[None] + self.patch_type  # (G, 576, d)
        x = {"action": (summary + self.action_type)[:, None], "qwen": qwen}  # (G, 1, d), (G, W, d)
        mask = torch.cat([pad.new_zeros(g, 1), pad, pad.new_zeros(g, n_patch)], dim=1)
        for attn, norms, ffns, types in zip(
            self.attns, self.norms, self.ffns, self.updated, strict=True
        ):
            nodes_now = torch.cat([x["action"], x["qwen"]], dim=1)  # (G, 1 + W, d)
            keys = torch.cat([nodes_now, fixed], dim=1)  # (G, 1 + W + 576, d)
            # The nodes a round updates ask the queries: in a last round of ``used_only``,
            # the action alone (the rounds' outputs for Qwen's nodes would go unread).
            queries = nodes_now if "qwen" in types else x["action"]
            out, _ = attn(queries, keys, keys, key_padding_mask=mask, need_weights=False)
            parts = {"action": out[:, :1], "qwen": out[:, 1:]}
            for t in types:
                h = norms[t](x[t] + parts[t])
                x[t] = h + ffns[t](h)
        return x["action"][:, 0]


def to_device(
    batch: GraphBatch, texts: torch.Tensor, node_vectors: torch.Tensor | None = None
) -> QwenGraph:
    """A collated batch on ``texts``' device, with every text index replaced by its vector.

    ``texts``: ``(N_texts, TEXT_DIM)`` the run's text table (``GraphTable.texts``
    embedded), already on the training device.

    ``node_vectors``: the JSON views only (``graphs.json_document``):
    ``(N_nodes, TEXT_DIM)`` one vector per node row of the table, because a
    token's vector depends on its whole document, not on its string. Each
    node's text vector is then its row's (gathered where ``node_vectors``
    is, e.g. the CPU, then moved to ``texts``' device), and its type vector
    is zeros (the JSON arm reads none).
    """
    dev = texts.device

    def ids(values: Any) -> torch.Tensor:
        return torch.from_numpy(values).to(dev)

    if node_vectors is None:
        text = texts[ids(batch.qwen_text)].float()
        node_type = texts[ids(batch.qwen_type)].float()
    else:
        rows = torch.from_numpy(batch.qwen_row).to(node_vectors.device)
        text = node_vectors[rows].to(dev).float()
        node_type = torch.zeros_like(text)
    return QwenGraph(
        text=text,
        type=node_type,
        kind=ids(batch.qwen_kind),
        graph=ids(batch.qwen_graph),
        qq_index=ids(batch.qq_index),
        qq_type=texts[ids(batch.qq_type)].float(),
        vision_node=ids(batch.vision_node),
        vision_type=texts[ids(batch.vision_type)].float(),
        slot_index=ids(batch.slot_index),
        qa_index=ids(batch.qa_index),
        qa_type=texts[ids(batch.qa_type)].float(),
    )
