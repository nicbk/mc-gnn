"""System 1's reading of Qwen's graph: the three arms of E5 (features/system2-graph).

The proposal's arms are in ``mcgnn.fabrics`` (``build_fusion`` builds either);
this module keeps E5's exactly as they were trained, so their checkpoints load.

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

from mcgnn.fabrics.inputs import FabricInputs
from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import vision_edges
from mcgnn.targets.geometry import offset_features
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from mcgnn.graphs.batch import GraphBatch

# E5's arms, built by ``QwenGraphFusion`` below exactly as E5 trained them.
E5_ARMS = ("qwen_dense", "qwen_transformer", "qwen_gcn")
# The proposal's arms (features/proposal-experiments/index.md), built on PyTorch Geometric's
# GPSConv by ``mcgnn.fabrics`` (``build_fusion``). Every arm in ``QWEN_ARMS`` reads a graph
# table through the same training and evaluation pipeline (the patch arm an empty one).
FABRIC_ARMS = (
    "gps_patches", "gps_graph", "gps_json", "gps_structure", "tconv_temporal", "gps_dual",
)  # fmt: skip
# Arms with no base transformer in front (experiment 6): the policy hands them the projected
# patches and CLS and the window's length (``mcgnn.policy``).
NO_ROUTER_ARMS = ("tconv_temporal", "gps_dual")
# Arms that read each step's task sentence (``QwenGraph.task_text``): experiment 6's backup
# task node, for a step whose graph has no task node. Training and evaluation both attach it.
TASK_TEXT_ARMS = ("tconv_temporal",)
QWEN_ARMS = E5_ARMS + FABRIC_ARMS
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
    # The proposal's fabrics only (``mcgnn.fabrics.inputs``); E5's arms do not read it.
    fabric: FabricInputs | None = None
    # Experiment 6 only (``fabrics.temporal``): each node's text and type-word indices
    # (``GraphTable.texts``; the same string has the same index across a batch's steps), and
    # whether its type word is "task"; per graph, the task sentence's vector (or None).
    text_id: torch.Tensor | None = None  # (Q,) int64
    type_id: torch.Tensor | None = None  # (Q,) int64
    is_task: torch.Tensor | None = None  # (Q,) bool
    task_text: torch.Tensor | None = None  # (G, TEXT_DIM)

    def graphs(self, first: int, stop: int, patches: int = PATCHES) -> QwenGraph:
        """Graphs ``first … stop - 1`` only, renumbered from 0 (a micro-batch's steps).

        Nodes and edges of other graphs are dropped; every index is shifted so
        graph ``first`` becomes graph 0, as ``collate`` would have numbered it.
        """
        ids = torch.arange(first, stop, device=self.graph.device)
        return self.select(ids, patches, contiguous=(first, stop))

    def select(
        self, ids: torch.Tensor, patches: int = PATCHES, contiguous: tuple[int, int] | None = None
    ) -> QwenGraph:
        """Graphs ``ids`` only (``(K,)`` int64, distinct), renumbered: ``ids[k]`` becomes ``k``.

        Nodes keep their relative order. ``contiguous``: ``(first, stop)`` when
        ``ids`` is that range, which experiment 5's per-graph encodings need
        (they are sliced by range); other selections refuse a table with them.
        """
        dev = self.graph.device
        ends = [ids, self.graph, self.qa_index[1], self.slot_index[0] // patches]
        n_graphs = 1 + max((int(t.max()) for t in ends if t.numel()), default=-1)
        new_graph = torch.full((max(n_graphs, 1),), -1, dtype=torch.long, device=dev)
        new_graph[ids] = torch.arange(len(ids), device=dev)
        keep = new_graph[self.graph] >= 0  # (Q,)
        new_id = torch.cumsum(keep.long(), 0) - 1  # a kept node's new index
        qq = keep[self.qq_index[0]]  # both ends share a graph
        vision = keep[self.vision_node]
        slot = keep[self.slot_index[1]]
        qa = keep[self.qa_index[0]]
        slot_patch = self.slot_index[0, slot]
        fabric = None
        if self.fabric is not None:
            if self.fabric.encodings is not None and contiguous is None:
                raise ValueError("graphs with encodings can only be sliced by a range")
            first, stop = contiguous if contiguous is not None else (0, 0)
            fabric = self.fabric.graphs(first, stop, keep, new_id, slot)

        def nodes(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t[keep]

        return QwenGraph(
            text=self.text[keep],
            type=self.type[keep],
            kind=self.kind[keep],
            graph=new_graph[self.graph[keep]],
            qq_index=new_id[self.qq_index[:, qq]],
            qq_type=self.qq_type[qq],
            vision_node=new_id[self.vision_node[vision]],
            vision_type=self.vision_type[vision],
            slot_index=torch.stack(
                [
                    new_graph[slot_patch // patches] * patches + slot_patch % patches,
                    new_id[self.slot_index[1, slot]],
                ]
            ),
            qa_index=torch.stack([new_id[self.qa_index[0, qa]], new_graph[self.qa_index[1, qa]]]),
            qa_type=self.qa_type[qa],
            fabric=fabric,
            text_id=nodes(self.text_id),
            type_id=nodes(self.type_id),
            is_task=nodes(self.is_task),
            task_text=None if self.task_text is None else self.task_text[ids],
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


def matched_ffn_width(d: int, heads: int, layers: int) -> int:
    """Arm A's feed-forward width that gives it arm B's parameter count (within one unit).

    Counts B's module and A's module at B's width, then adds the hidden units
    the difference buys: each unit of the 2 node types' feed-forwards in each
    round costs ``2 d + 1`` parameters. Built on the meta device (no memory).
    """
    with torch.device("meta"):
        b = _count(QwenGraphFusion(d, heads, layers, "qwen_transformer"))
        a = _count(QwenGraphFusion(d, heads, layers, "qwen_dense", ffn_width=2 * d))
    per_unit = 2 * layers * (2 * d + 1)
    return 2 * d + max(0, round((b - a) / per_unit))


def build_fusion(
    d: int, heads: int, layers: int, arm: str, dropout: float = 0.0, extra: int = 0
) -> nn.Module:
    """The module of ``arm`` (any of ``QWEN_ARMS``), called ``module(patches, summary, graph)``.

    E5's arms are ``QwenGraphFusion`` (no dropout, as trained); the proposal's
    are ``mcgnn.fabrics`` modules, with the base transformer's ``dropout``. An arm
    in ``NO_ROUTER_ARMS`` is called ``module(patches, cls, graph, steps)`` and is
    given the absent base transformer's parameter count as ``extra``.
    """
    if arm in E5_ARMS:
        return QwenGraphFusion(d, heads, layers, arm)
    from mcgnn.fabrics import build_fabric

    return build_fabric(d, heads, layers, arm, dropout, extra)


class QwenGraphFusion(nn.Module):
    """One step vector per graph from the router's outputs and Qwen's graph."""

    def __init__(self, d: int, heads: int, layers: int, arm: str, ffn_width: int | None = None):
        """Build the node and edge encoders and ``layers`` rounds of the arm's mixing.

        ``ffn_width``: the feed-forward hidden width; by default ``2 d``, and for
        arm A the width that matches B's parameter count (``matched_ffn_width``).
        """
        super().__init__()
        if arm not in E5_ARMS:
            raise ValueError(f"arm must be one of {E5_ARMS}, got {arm!r}")
        self.arm = arm
        self.text_proj = nn.Linear(TEXT_DIM, d)
        self.type_proj = nn.Linear(TEXT_DIM, d)
        self.kind_embed = nn.Embedding(N_KINDS, d)
        self.edge_proj = nn.Linear(TEXT_DIM, d)
        self.offset_proj = nn.Linear(2, d)
        self.slot_edge = nn.Parameter(torch.zeros(d))  # a slot link's type (no word)
        self.reads_edge = nn.Parameter(torch.zeros(d))  # the patch → action skip's type
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        if arm == "qwen_dense":
            # Each round: the action and Qwen's nodes attend to all nodes (B's convolution,
            # with every node a neighbour); then the same residual, norm and FFN as B.
            self.attns = nn.ModuleList(
                nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)
            )
            self.patch_type = nn.Parameter(torch.zeros(d))
            self.action_type = nn.Parameter(torch.zeros(d))
        else:
            from torch_geometric.nn import HeteroConv, TransformerConv

            warnings.filterwarnings("ignore", message="There exist node types")

            def conv() -> nn.Module:
                if arm == "qwen_transformer":
                    return TransformerConv((d, d), d // heads, heads=heads, edge_dim=d)
                return MeanConv(d)

            self.convs = nn.ModuleList(
                HeteroConv({r: conv() for r in RELATIONS}, aggr="sum") for _ in range(layers)
            )
        self.norms = nn.ModuleList(
            nn.ModuleDict({t: nn.LayerNorm(d) for t in ("qwen", "action")}) for _ in range(layers)
        )
        # Arm A's feed-forward layers are widened so the module has as many parameters as
        # B's (user, 2026-10-15): B's extra parameters are its per-edge-kind attention, which a
        # plain transformer does not have; matching capacity this way keeps A free of any
        # edge distinction while removing parameter count as a difference between them.
        if ffn_width is not None:
            hidden = ffn_width
        elif arm == "qwen_dense":
            hidden = matched_ffn_width(d, heads, layers)
        else:
            hidden = 2 * d
        self.ffns = nn.ModuleList(
            nn.ModuleDict(
                {
                    t: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d)
                    )
                    for t in ("qwen", "action")
                }
            )
            for _ in range(layers)
        )

    def node_init(self, graph: QwenGraph) -> torch.Tensor:
        """``(Q, d)`` Qwen nodes' starting features."""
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
        if self.arm == "qwen_dense":
            return self._dense(patches, summary, graph)
        g, n_patch, d = patches.shape
        x = {
            "patch": patches.reshape(g * n_patch, d),
            "qwen": self.node_init(graph),
            "action": summary,
        }
        edges, attrs = self._edges(g, n_patch, graph)
        for conv, norms, ffns in zip(self.convs, self.norms, self.ffns, strict=True):
            out = conv(x, edges, edge_attr_dict=attrs)
            for t in ("qwen", "action"):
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
        """
        g, n_patch, d = patches.shape
        nodes = self.node_init(graph)  # (Q, d)
        counts = torch.bincount(graph.graph, minlength=g)  # (G,)
        width = int(counts.max()) if len(nodes) else 0
        # Each node's slot in its graph's padded row: its rank among its graph's nodes.
        first = torch.cumsum(counts, 0) - counts  # (G,)
        rank = torch.arange(len(nodes), device=nodes.device) - first[graph.graph]
        qwen = nodes.new_zeros(g, width, d)
        qwen[graph.graph, rank] = nodes
        pad = torch.arange(width, device=nodes.device)[None, :] >= counts[:, None]  # (G, width)
        fixed = patches + self.offset_proj(self.offsets)[None] + self.patch_type  # (G, 576, d)
        x = {"action": (summary + self.action_type)[:, None], "qwen": qwen}  # (G, 1, d), (G, W, d)
        mask = torch.cat([pad.new_zeros(g, 1), pad, pad.new_zeros(g, n_patch)], dim=1)
        for attn, norms, ffns in zip(self.attns, self.norms, self.ffns, strict=True):
            queries = torch.cat([x["action"], x["qwen"]], dim=1)  # (G, 1 + W, d)
            keys = torch.cat([queries, fixed], dim=1)  # (G, 1 + W + 576, d)
            out, _ = attn(queries, keys, keys, key_padding_mask=mask, need_weights=False)
            for t, part in (("action", out[:, :1]), ("qwen", out[:, 1:])):
                h = norms[t](x[t] + part)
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
        fabric=FabricInputs.from_batch(batch, dev),
        text_id=ids(batch.qwen_text),
        type_id=ids(batch.qwen_type),
        is_task=None if batch.qwen_is_task is None else ids(batch.qwen_is_task),
        task_text=None if batch.task_text is None else ids(batch.task_text).float(),
    )
