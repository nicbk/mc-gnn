"""Experiment 6's fabric: Qwen's graphs over time, the only route from vision to the action.

A graph transformer along Qwen's edges, with vision routed only through the
graph and each graph linked to the previous one.

The design is in features/proposal-experiments/index.md, "Experiment 6".

**What it reads.** There is no base transformer in front of it (``mcgnn.policy``,
``NO_ROUTER_ARMS``): each step's 576 projected DINOv3 patches and its projected
CLS token are the graph's **sources**, never updated. The action node starts
from a learned vector, so nothing about the screen reaches the action except
through the graph.

**One step's graph** (one per decision step; Qwen's graph is held for 5 steps).
Each relation, its ends, and its edge feature (added to the key and the value):

- ``shows``: every patch and the CLS → each node Qwen linked "vision" to;
  the patch's screen offset (the CLS: a learned vector) + the edge word.
- ``slot``: the patches under a lettered slot → the slot's object; screen
  offset + a learned vector.
- ``fallback``: each patch with no path to the action → the graph's task
  node(s); screen offset (the CLS: learned) + a learned vector.
- ``links``: Qwen's edges among its nodes; the edge word.
- ``to``: command heads, Qwen's "informs" edges and the readout fallback → the
  action (``graphs.assemble``), and the backup task node → the action; the edge
  word (the backup's: a learned vector).
- ``then``: the previous graph's final state of the same node → the node, and
  the previous graph's final action → the action; a learned vector each.

- **A patch has a path to the action** when Qwen linked "vision" to some node
  (every node reaches the action, by the readout fallback) or when it lies under
  a slot; otherwise it feeds the task node. The CLS follows "vision" only.
- **The backup task node** (only in a graph with no task node, i.e. a step
  whose Qwen answer was invalid): ``text_proj(task sentence) + a learned
  vector``, linked to the action; the unrouted patches feed it.
- **The same node** in two graphs: the same kind, type word and text
  (``QwenGraph.text_id``, ``type_id``). A node links to every match.

**Recurrent over the window (option B, user 2026-11-03).** Step ``t`` links to
step ``t - LAG`` (Qwen's previous graph) and reads that step's *final* states,
already computed: so the steps run in groups ``t // LAG`` in order, each group's
4 rounds after the previous group's. The past arrives in one hop and carries its
own past, so 4 rounds reach the action from three graphs back. A step with fewer
than ``LAG`` steps before it in the window has no past graph.

**Each round** (as E5's arm B, ``qwen_fusion.QwenGraphFusion``): one
``TransformerConv`` per relation (8 heads, ``root_weight`` on), summed per node
type (``HeteroConv``); then for Qwen's nodes and the action ``LayerNorm(x + out)``
and a feed-forward with its own residual. Dropout (the policy's) on the conv's
output and the feed-forward's.

Runs in float32 (``mcgnn.policy``): PyG's scatter softmax is not autocast-safe.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.graphs.batch import vision_edges
from mcgnn.targets.geometry import offset_features
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from mcgnn.qwen_fusion import QwenGraph

LAG = 5  # decision steps between Qwen's graphs (its 1 s period at 5 Hz)
N_KINDS = 2  # belief, command (graphs.tensors.NODE_KINDS)
RELATIONS = (
    ("source", "shows", "qwen"),
    ("source", "slot", "qwen"),
    ("source", "fallback", "qwen"),
    ("qwen", "links", "qwen"),
    ("qwen", "to", "action"),
    ("past_qwen", "then", "qwen"),
    ("past_action", "then", "action"),
)
UPDATED = ("qwen", "action")  # the node types each round updates; the rest are sources


class TemporalGraphFabric(nn.Module):
    """Experiment 6's fabric (module docstring). ``width``: each feed-forward's hidden units."""

    def __init__(self, d: int, heads: int, layers: int, width: int, dropout: float):
        """Build the encoders and ``layers`` rounds."""
        super().__init__()
        from torch_geometric.nn import HeteroConv, TransformerConv

        warnings.filterwarnings("ignore", message="There exist node types")
        self.text_proj = nn.Linear(TEXT_DIM, d)
        self.type_proj = nn.Linear(TEXT_DIM, d)
        self.kind_embed = nn.Embedding(N_KINDS, d)
        self.edge_proj = nn.Linear(TEXT_DIM, d)
        self.offset_proj = nn.Linear(2, d)
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)
        # Learned vectors, where no word or offset applies. Drawn small rather than zero (as the
        # policy's learned positions): a zero input gives the weights it meets no gradient.
        self.action_start = nn.Parameter(torch.zeros(d))  # every action node's starting state
        self.cls_edge = nn.Parameter(torch.zeros(d))  # the CLS's edges, in place of an offset
        self.slot_edge = nn.Parameter(torch.zeros(d))
        self.fallback_edge = nn.Parameter(torch.zeros(d))
        self.backup_node = nn.Parameter(torch.zeros(d))  # marks the backup task node
        self.backup_edge = nn.Parameter(torch.zeros(d))  # backup task node → action
        self.then_edge = nn.Parameter(torch.zeros(d))  # previous node → node
        self.then_action_edge = nn.Parameter(torch.zeros(d))  # previous action → action
        for vector in (
            self.action_start,
            self.cls_edge,
            self.slot_edge,
            self.fallback_edge,
            self.backup_node,
            self.backup_edge,
            self.then_edge,
            self.then_action_edge,
        ):
            nn.init.normal_(vector, std=0.02)  # fmt: skip

        def conv() -> nn.Module:
            return TransformerConv((d, d), d // heads, heads=heads, edge_dim=d)

        self.convs = nn.ModuleList(
            HeteroConv({r: conv() for r in RELATIONS}, aggr="sum") for _ in range(layers)
        )
        self.norms = nn.ModuleList(
            nn.ModuleDict({t: nn.LayerNorm(d) for t in UPDATED}) for _ in range(layers)
        )
        self.ffns = nn.ModuleList(
            nn.ModuleDict(
                {
                    t: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, width), nn.GELU(), nn.Linear(width, d)
                    )
                    for t in UPDATED
                }
            )
            for _ in range(layers)
        )
        self.drop = nn.Dropout(dropout)

    # ---- the whole window ------------------------------------------------------------------
    def forward(
        self, patches: torch.Tensor, cls: torch.Tensor, graph: QwenGraph, steps: int
    ) -> torch.Tensor:
        """``(G, d)``: each step's action node after its rounds.

        Args:
            patches: ``(G, 576, d)`` the projected DINOv3 patches (with positions).
            cls: ``(G, d)`` the projected CLS token.
            graph: the steps' graphs, in (window, step) order (``qwen_fusion.to_device``),
                with ``text_id``, ``type_id`` and ``is_task``; and ``task_text`` if any
                step needs the backup task node.
            steps: ``S``, steps per window (``G = B * S``).
        """
        n_graphs = len(patches)
        if n_graphs % steps:
            raise ValueError(f"{n_graphs} graphs are not whole windows of {steps} steps")
        if graph.text_id is None or graph.type_id is None or graph.is_task is None:
            raise ValueError("experiment 6 needs node text and type indices (to_device)")
        dev = patches.device
        group = torch.arange(n_graphs, device=dev) % steps // LAG  # (G,)
        node_group = group[graph.graph]  # (Q,)
        pairs = temporal_pairs(graph, steps)  # (2, P) global: previous node → node
        has_task = torch.zeros(n_graphs, dtype=torch.bool, device=dev)
        has_task[graph.graph[graph.is_task]] = True
        local_graph = torch.full((n_graphs,), -1, dtype=torch.long, device=dev)
        local_node = torch.full((len(graph.graph),), -1, dtype=torch.long, device=dev)
        outputs, order = [], []
        prev_qwen = prev_action = None
        for k in range(math.ceil(steps / LAG)):
            ids = torch.nonzero(group == k).flatten()
            nodes = torch.nonzero(node_group == k).flatten()  # in order, as ``select`` keeps
            local_graph[ids] = torch.arange(len(ids), device=dev)
            local_node[nodes] = torch.arange(len(nodes), device=dev)
            # The previous group's final states feeding this group (none for the first).
            past = {}
            if prev_qwen is not None and prev_action is not None:
                here = pairs[:, node_group[pairs[1]] == k]
                past["qwen"] = (prev_qwen[local_node[here[0]]], local_node[here[1]])
                with_past = ids[ids % steps >= LAG]
                past["action"] = (prev_action[local_graph[with_past - LAG]],
                                  local_graph[with_past])  # fmt: skip
            x_qwen, x_action = self._group(
                patches[ids], cls[ids], graph.select(ids), ~has_task[ids], past
            )
            prev_qwen, prev_action = x_qwen[: len(nodes)], x_action
            outputs.append(x_action)
            order.append(ids)
        return torch.cat(outputs)[torch.argsort(torch.cat(order))]

    # ---- one group of steps ----------------------------------------------------------------
    def _group(
        self,
        patches: torch.Tensor,
        cls: torch.Tensor,
        graph: QwenGraph,
        backup: torch.Tensor,
        past: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(Q_k + backups, d)`` Qwen nodes' and ``(G_k, d)`` action nodes' final states.

        ``backup``: ``(G_k,)`` the steps whose graph has no task node; ``past``:
        ``{"qwen" | "action": (previous final states (P, d), the node each feeds (P,))}``.
        """
        g, n_patch, d = patches.shape
        dev = patches.device
        n_qwen = len(graph.graph)
        backup_graph = torch.nonzero(backup).flatten()  # (K,) each backup node's graph
        nodes = (
            self.text_proj(graph.text) + self.type_proj(graph.type) + self.kind_embed(graph.kind)
        )
        if len(backup_graph):
            if graph.task_text is None:
                raise ValueError("a step without a task node needs its task sentence (task_text)")
            backups = self.text_proj(graph.task_text[backup_graph]) + self.backup_node
            nodes = torch.cat([nodes, backups])
        backup_ids = n_qwen + torch.arange(len(backup_graph), device=dev)
        x = {
            "source": torch.cat([patches.reshape(g * n_patch, d), cls]),  # CLS of step l: g*576+l
            "qwen": nodes,
            "action": self.action_start.expand(g, d),
        }
        edges, attrs = self._edges(graph, g, n_patch, backup_graph, backup_ids)
        # Every relation runs in every group, empty where it has no edges: each relation's
        # convolution adds its own root term, so a varying set would change the scale.
        for kind, vector in (("qwen", self.then_edge), ("action", self.then_action_edge)):
            states, target = past.get(kind, (nodes.new_zeros(0, d), backup_graph[:0]))
            x[f"past_{kind}"] = states
            rel = (f"past_{kind}", "then", kind)
            edges[rel] = torch.stack([torch.arange(len(target), device=dev), target])
            attrs[rel] = vector.expand(len(target), d)
        for conv, norms, ffns in zip(self.convs, self.norms, self.ffns, strict=True):
            out = conv(x, edges, edge_attr_dict=attrs)
            for t in UPDATED:
                if t in out:
                    h = norms[t](x[t] + self.drop(out[t]))
                    x[t] = h + self.drop(ffns[t](h))
        return x["qwen"], x["action"]

    def _edges(
        self,
        graph: QwenGraph,
        g: int,
        n_patch: int,
        backup_graph: torch.Tensor,
        backup_ids: torch.Tensor,
    ) -> tuple[dict, dict]:
        """Every relation's edges and features for one group (module docstring's table)."""
        dev = graph.graph.device
        offset = self.offset_proj(self.offsets)  # (576, d)
        cls_of = g * n_patch + torch.arange(g, device=dev)  # each step's CLS source
        d = offset.shape[1]
        edges = {r: torch.zeros(2, 0, dtype=torch.long, device=dev) for r in RELATIONS[:5]}
        attrs = {r: offset.new_zeros(0, d) for r in RELATIONS[:5]}

        def add(rel, src, dst, attr):
            edges[rel] = torch.cat([edges[rel], torch.stack([src, dst])], 1)
            attrs[rel] = torch.cat([attrs[rel], attr])

        # Qwen's vision links: every patch and the CLS of the node's step → the node.
        shows, which = vision_edges(graph.vision_node, graph.graph, n_patch)
        word = self.edge_proj(graph.vision_type)  # (V, d)
        add(
            ("source", "shows", "qwen"),
            shows[0],
            shows[1],
            offset[shows[0] % n_patch] + word[which],
        )
        add(("source", "shows", "qwen"), cls_of[graph.graph[graph.vision_node]], graph.vision_node,
            self.cls_edge + word)  # fmt: skip
        # Slots: the patches under a lettered slot → its object.
        slot = graph.slot_index
        add(
            ("source", "slot", "qwen"), slot[0], slot[1], offset[slot[0] % n_patch] + self.slot_edge
        )
        # The fallback: a step with no vision link sends its patches not under a slot, and its
        # CLS, to its task nodes (Qwen's, or the backup).
        has_vision = torch.zeros(g, dtype=torch.bool, device=dev)
        has_vision[graph.graph[graph.vision_node]] = True
        task_nodes = torch.cat([torch.nonzero(graph.is_task).flatten(), backup_ids])
        task_graph = torch.cat([graph.graph[graph.is_task], backup_graph])
        routed = ~has_vision[task_graph]
        task_nodes, task_graph = task_nodes[routed], task_graph[routed]
        if len(task_nodes):
            free = torch.ones(g, n_patch, dtype=torch.bool, device=dev)  # no path yet
            free.view(-1)[slot[0]] = False
            pair, patch = torch.nonzero(free[task_graph], as_tuple=True)
            add(("source", "fallback", "qwen"), task_graph[pair] * n_patch + patch,
                task_nodes[pair], offset[patch] + self.fallback_edge)  # fmt: skip
            add(("source", "fallback", "qwen"), cls_of[task_graph], task_nodes,
                (self.cls_edge + self.fallback_edge).expand(len(task_nodes), -1))  # fmt: skip
        # Qwen's own edges, and the edges into the action.
        add(("qwen", "links", "qwen"), graph.qq_index[0], graph.qq_index[1],
            self.edge_proj(graph.qq_type))  # fmt: skip
        add(("qwen", "to", "action"), graph.qa_index[0], graph.qa_index[1],
            self.edge_proj(graph.qa_type))  # fmt: skip
        if len(backup_ids):
            add(("qwen", "to", "action"), backup_ids, backup_graph,
                self.backup_edge.expand(len(backup_ids), -1))  # fmt: skip
        return edges, attrs


def temporal_pairs(graph: QwenGraph, steps: int, lag: int = LAG) -> torch.Tensor:
    """``(2, P)`` global node pairs (node in step ``t - lag``, the same node in step ``t``).

    Steps are in (window, step) order, ``steps`` per window; a pair never crosses
    windows. "The same node": equal kind, type index and text index. Every match
    is paired (a label repeated within a graph links to each repeat).
    """
    assert graph.text_id is not None
    assert graph.type_id is not None
    dev = graph.graph.device
    if len(graph.graph) == 0:
        return torch.zeros(2, 0, dtype=torch.long, device=dev)
    words = int(torch.maximum(graph.text_id.max(), graph.type_id.max())) + 1
    key = (graph.kind * words + graph.type_id) * words + graph.text_id  # (Q,) one per label
    span = N_KINDS * words * words  # keys are below this
    step = graph.graph % steps
    source = torch.nonzero(step + lag < steps).flatten()  # a node that has a next graph
    target = torch.nonzero(step >= lag).flatten()  # a node that has a previous graph
    # The previous graph's node, labelled with the graph it feeds: equal codes pair up.
    source_code = (graph.graph[source] + lag) * span + key[source]
    target_code = graph.graph[target] * span + key[target]
    sorted_codes, rank = torch.sort(source_code)
    lo = torch.searchsorted(sorted_codes, target_code, right=False)
    hi = torch.searchsorted(sorted_codes, target_code, right=True)
    count = hi - lo  # matches of each target node
    total = int(count.sum())
    starts = torch.repeat_interleave(lo, count)
    within = torch.arange(total, device=dev) - torch.repeat_interleave(
        torch.cumsum(count, 0) - count, count
    )
    return torch.stack([source[rank[starts + within]], torch.repeat_interleave(target, count)])
