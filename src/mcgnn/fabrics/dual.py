"""Experiment 7's fabric: a vision subsystem and a graph subsystem, their action nodes summed.

The design is in features/proposal-experiments/index.md, "Experiment 7" (user,
2026-11-04). The policy has no base transformer for this arm
(``qwen_fusion.NO_ROUTER_ARMS``), so both subsystems read the projected DINOv3
tokens directly.

**Vision subsystem** (``vision``): experiment 1's fabric
(``fabrics.patches.PatchFabric``) over the step's CLS and 576 patches: the
vision action token starts from the CLS plus a learned vector, the patches carry
their screen offsets, and 4 GPS rounds of global attention update all 577
tokens. Its MLP width is ``VISION_WIDTH`` (the base transformer's 2,048), not
the matched width, so its cost stays near experiment 1's.

**Graph subsystem**: GPS rounds over one step's graph tokens, in
``fabrics.tokens``' order: the graph action, the screen (Qwen's "vision" node),
Qwen's belief nodes (the ``beliefs`` view: no command), then one token per edge.

- **Starting vectors**, in d - 16 channels: the action and the
  screen are learned vectors (neither carries the screen's content); a belief
  node is ``text_proj(text) + type_proj(type word) + kind``; an edge token
  ``text_proj(its word) + kind(edge)``, a slot link a learned vector instead of
  its word.
- **RWSE in its own channels**: each token's 16 random-walk return
  probabilities (``graphs.structure``, on the token graph) are concatenated
  after its feature, not added, so they cannot blur the text embeddings:
  ``[feature (d - 16) ; RWSE (16)]``. Nothing else of experiment 5's structure:
  no Laplacian, no attention biases, no local conv.
- **Vision enters as the graph says**: at the start of each round, a node Qwen linked
  "vision" to reads the vision subsystem's final tokens (its CLS-started action
  and the 576 patches) by cross-attention (``PatchReader``); a slot's object reads
  the patches under its slot. No other token reads them: the graph action, the
  screen and the edge tokens see vision only through those nodes. Reading comes
  before each round's attention (agent's choice): read after it, the last round's
  reading could never reach the graph action, which reads no vision itself.
- **Output**: the graph action's final state.

**The step vector** is the vision action plus the graph action, unweighted.
Runs in float32 (``mcgnn.policy``), as every fabric.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mcgnn.fabrics.layer import BiasedGPSConv, PatchReader
from mcgnn.fabrics.patches import PatchFabric
from mcgnn.fabrics.tokens import node_positions, place
from mcgnn.graphs.structure import RW_STEPS, SCREEN
from mcgnn.text_embedding import DIM as TEXT_DIM

if TYPE_CHECKING:
    from mcgnn.fabrics.tokens import Placed
    from mcgnn.qwen_fusion import QwenGraph

VISION_WIDTH = 2048  # the vision subsystem's MLP width: the base transformer's (user, 2026-11-04)
KINDS = ("belief", "command", "edge")  # a token's kind, as fabrics.graph's
EDGE_KIND = KINDS.index("edge")


class DualFabric(nn.Module):
    """Experiment 7's fabric (module docstring). ``width``: the graph subsystem's MLP width."""

    def __init__(self, d: int, heads: int, layers: int, width: int, dropout: float):
        """Build both subsystems; the matched width goes to the graph subsystem."""
        super().__init__()
        self.vision = PatchFabric(d, heads, layers, VISION_WIDTH, dropout)
        feature = d - RW_STEPS  # the token's own channels; RWSE fills the rest
        self.text_proj = nn.Linear(TEXT_DIM, feature)
        self.type_proj = nn.Linear(TEXT_DIM, feature)
        self.kind_embed = nn.Embedding(len(KINDS), feature)
        self.action_start = nn.Parameter(torch.zeros(feature))
        self.screen_start = nn.Parameter(torch.zeros(feature))
        self.slot_word = nn.Parameter(torch.zeros(feature))  # a slot link's word (it has none)
        for vector in (self.action_start, self.screen_start, self.slot_word):
            nn.init.normal_(vector, std=0.02)  # a zero input gives its weights no gradient
        self.rounds = nn.ModuleList(BiasedGPSConv(d, heads, width, dropout) for _ in range(layers))
        self.readers = nn.ModuleList(PatchReader(d, heads, dropout) for _ in range(layers))
        self.heads = heads

    def forward(
        self, patches: torch.Tensor, cls: torch.Tensor, graph: QwenGraph, steps: int = 1
    ) -> torch.Tensor:
        """``(G, d)``: each step's vision action plus its graph action.

        Args:
            patches: ``(G, 576, d)`` the projected DINOv3 patches (with positions).
            cls: ``(G, d)`` the projected CLS token.
            graph: the steps' graphs (``qwen_fusion.to_device``), from a table with
                the structural encodings.
            steps: accepted so every no-router arm is called alike; not read.
        """
        vision = self.vision.tokens(patches, cls)  # (G, 577, d): the vision action, the patches
        placed = self._tokens(graph, len(patches))
        encodings = graph.fabric.encodings if graph.fabric is not None else None
        if encodings is None:
            raise ValueError("experiment 7 reads a table built with structure=True (RWSE)")
        if not torch.equal(encodings.tok_count, placed.count):
            raise ValueError("the encodings' tokens differ from the graph's (wrong table?)")
        rwse = encodings.node[:, :RW_STEPS].to(placed.x.dtype)  # (N, 16), placed order
        x = torch.cat([placed.x, rwse], 1)  # (N, d): [feature ; RWSE]
        bias, reads = self._reading(graph, placed, vision.shape[1])
        empty = placed.batch.new_zeros(2, 0)
        for gps, reader in zip(self.rounds, self.readers, strict=True):
            read = reader(x, placed.batch, vision, bias)
            x = torch.where(reads[:, None], read, x)  # only the linked nodes read vision
            x = gps(x, empty, placed.batch)
        return vision[:, 0] + x[placed.first]

    # ---- the graph's tokens ----------------------------------------------------------------
    def _tokens(self, graph: QwenGraph, n_graphs: int) -> Placed:
        """Every graph token's starting feature (d - 16 wide), placed (``fabrics.tokens``)."""
        dev = graph.graph.device
        fixed = [self.action_start.expand(n_graphs, -1), self.screen_start.expand(n_graphs, -1)]
        nodes = (
            self.text_proj(graph.text) + self.type_proj(graph.type) + self.kind_embed(graph.kind)
        )
        at = node_positions(graph, n_graphs, 2)  # each node's local position
        edge = self.kind_embed.weight[EDGE_KIND]
        fabric = graph.fabric
        assert fabric is not None
        screen = torch.tensor(SCREEN, device=dev)
        groups = [  # (vectors, graph, source, target), in graphs.structure.EDGE_GROUPS order
            (self.text_proj(graph.qq_type) + edge, graph.graph[graph.qq_index[0]],
             at[graph.qq_index[0]], at[graph.qq_index[1]]),
            (self.text_proj(graph.vision_type) + edge, graph.graph[graph.vision_node],
             screen.expand(len(graph.vision_node)), at[graph.vision_node]),
            ((self.slot_word + edge).expand(len(fabric.slot_link), -1),
             graph.graph[fabric.slot_link], screen.expand(len(fabric.slot_link)),
             at[fabric.slot_link]),
            (self.text_proj(graph.qa_type) + edge, graph.qa_index[1], at[graph.qa_index[0]],
             torch.zeros_like(graph.qa_index[1])),
        ]  # fmt: skip
        return place(fixed, nodes, graph.graph, groups, n_graphs)

    # ---- which tokens read vision ----------------------------------------------------------
    def _reading(
        self, graph: QwenGraph, placed: Placed, n_memory: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(G * heads, T_max, 577)`` attention bias and ``(N,)`` which tokens read at all.

        A node Qwen linked "vision" to may read every vision token; a slot's object
        the patches under its slot (memory row ``1 + patch``: row 0 is the vision
        action, which started from the CLS). Every other (token, memory) pair is
        ``-inf``. A token that may read nothing gets a zero row (a softmax needs a
        finite entry) and keeps its state (``reads`` False).
        """
        n_graphs, t_max = len(placed.count), int(placed.count.max())
        allowed = torch.zeros(n_graphs, t_max, n_memory, dtype=torch.bool, device=placed.x.device)
        local = node_positions(graph, n_graphs, 2)  # each Qwen node's local position
        linked = graph.vision_node
        allowed[graph.graph[linked], local[linked]] = True
        if graph.slot_index.shape[1]:
            patch = graph.slot_index[0] % (n_memory - 1)
            step = graph.slot_index[0] // (n_memory - 1)
            allowed[step, local[graph.slot_index[1]], 1 + patch] = True
        any_read = allowed.any(-1)  # (G, T_max)
        bias = torch.zeros(allowed.shape, device=allowed.device)
        bias = bias.masked_fill(~allowed & any_read[..., None], float("-inf"))
        reads = any_read[placed.batch, placed.local]  # (N,) per flat token
        bias = bias[:, None].expand(-1, self.heads, -1, -1).reshape(n_graphs * self.heads, t_max,
                                                                     n_memory)  # fmt: skip
        return bias, reads
