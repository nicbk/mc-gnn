"""How grounded targets enter the policy: the arms of features/system2-graph E1.

Every arm except ``none`` adds the same heterogeneous graph after the dense
router, one graph per decision step (built with PyTorch Geometric):

    nodes   patch (576, the router's outputs) · task · target (K) · action
    edges   patch ─reads→ action        (all patches; edge attr = offset from centre)
            task ─to→ action, target ─drives→ action, task ─to→ target
            target ─next→ target        (slot k → k + 1: the order of menu clicks)
            patch ─grounds→ target      (THE ARM-SPECIFIC PART, below)
            instr ─instructs→ action    (E4-min only: one text node per step)

With ``instructions`` (E4-min, features/system2-graph/e4-design.md), each
step also has a text node: System 2's instruction (``mcgnn.instructions``),
whose features are the phrase's frozen text embedding through a learned
projection; index 0 ("no instruction") has a learned vector instead.

The action node starts from the router's summary (the old step vector) and
its output replaces it, so ``b0`` is the old policy plus graph pooling.
The arms differ only in how a target's mask (which patches it covers)
reaches the model. Each target's kind, slot, visibility, bearing, age and
screen position always enter as its node features.

- ``b0``: no target information at all (kinds and scalars zeroed): the
  control.
- ``feature``: the mask as a learned per-patch embedding added to the
  router's input tokens (ROCKET-style); no grounding edges.
- ``graph``: grounding edges from exactly the patches the target covers.
- ``graph_full``: grounding edges from every patch, with the mask given to
  the target node as a feature: the same information over a complete
  bipartite graph (the "fully connected" control).
- ``graph_random``: grounding edges from a random set of as many patches:
  tests whether the specific edges matter.
- ``none``: no graph module (the original architecture; old checkpoints).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
from torch import nn

from mcgnn.targets.geometry import offset_features
from mcgnn.targets.tracker import N_KINDS

FUSIONS = ("none", "b0", "feature", "graph", "graph_full", "graph_random")
GRAPH_ARMS = ("b0", "feature", "graph", "graph_full", "graph_random")
N_SCALARS = 7  # visible, has_bearing, bearing (2), age, screen (2)
BEARING_SCALE = 30.0  # degrees → about unit range
AGE_SCALE = 25.0  # steps (5 s)


@dataclass
class Targets:
    """A batch of targets on the device, one row per (window, step, slot).

    ``kind`` ``(B, S, K)`` int64; ``mask`` ``(B, S, K, 576)`` bool;
    ``visible``/``has_bearing`` ``(B, S, K)`` bool; ``bearing`` ``(B, S, K, 2)``
    degrees; ``age`` ``(B, S, K)`` float steps; ``screen`` ``(B, S, K, 2)`` in [-1, 1].
    """

    kind: torch.Tensor
    mask: torch.Tensor
    visible: torch.Tensor
    has_bearing: torch.Tensor
    bearing: torch.Tensor
    age: torch.Tensor
    screen: torch.Tensor

    def scalars(self) -> torch.Tensor:
        """``(B, S, K, 7)`` the target's numeric features, zero where not applicable."""
        bearing = torch.where(self.has_bearing[..., None], self.bearing / BEARING_SCALE, 0.0)
        return torch.cat(
            [
                self.visible[..., None].float(),
                self.has_bearing[..., None].float(),
                bearing.clamp(-3, 3),
                (self.age / AGE_SCALE).clamp(0, 1)[..., None],
                torch.where(self.visible[..., None], self.screen, 0.0),
            ],
            dim=-1,
        )

    def blank(self) -> Targets:
        """The same shapes with no information (the ``b0`` control)."""
        z = torch.zeros_like
        return Targets(
            z(self.kind), z(self.mask), z(self.visible), z(self.has_bearing),
            z(self.bearing), z(self.age), z(self.screen),
        )  # fmt: skip


def random_masks(mask: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """For each ``(..., 576)`` mask, a random mask with the same number of patches."""
    scores = torch.rand(mask.shape, generator=generator, device=mask.device)
    ranks = scores.argsort(-1).argsort(-1)
    return ranks < mask.sum(-1, keepdim=True)


class GraphFusion(nn.Module):
    """The per-step heterogeneous graph (see the module docstring)."""

    def __init__(
        self,
        d: int,
        heads: int,
        layers: int,
        max_targets: int,
        fusion: str,
        instructions: bool = False,
        instruction_vocab: int = 6,
        instruction_slots: int = 1,
    ):
        """Build ``layers`` rounds of typed message passing (``TransformerConv``)."""
        super().__init__()
        from torch_geometric.nn import HeteroConv, TransformerConv

        if fusion not in GRAPH_ARMS:
            raise ValueError(f"fusion must be one of {GRAPH_ARMS}, got {fusion!r}")
        self.fusion, self.k = fusion, max_targets
        self.kind_embed = nn.Embedding(N_KINDS, d)
        self.slot_embed = nn.Embedding(max_targets, d)
        self.scalar_mlp = nn.Sequential(nn.Linear(N_SCALARS, d), nn.GELU(), nn.Linear(d, d))
        self.task_proj = nn.Linear(d, d)
        # Used by one arm each; built for all so every arm has the same parameters.
        self.mask_embed = nn.Embedding(N_KINDS * max_targets, d)  # feature arm
        self.mask_feature = nn.Linear(576, d)  # graph_full arm
        nn.init.zeros_(self.mask_feature.weight)
        self.instructions = instructions
        if instructions:
            from mcgnn.instructions import load_embeddings

            table, _ = load_embeddings()  # (N_INSTRUCTIONS, 1024), row 0 zeros
            table = table[:instruction_vocab]  # one-slot policies use the camera phrases only
            # Saved with the checkpoint, so evaluation uses the vectors it trained on.
            self.register_buffer("instr_table", torch.from_numpy(table))
            self.instr_proj = nn.Linear(table.shape[1], d)
            self.instr_none = nn.Parameter(torch.zeros(d))
        self.instruction_slots = instruction_slots

        def conv(edge_dim: int | None) -> nn.Module:
            return TransformerConv((d, d), d // heads, heads=heads, edge_dim=edge_dim)

        # Patch and task nodes are sources only (never updated), by design.
        warnings.filterwarnings("ignore", message="There exist node types")

        def relations() -> dict[tuple[str, str, str], nn.Module]:
            rel = {
                ("patch", "grounds", "target"): conv(2),
                ("task", "to", "target"): conv(None),
                ("target", "next", "target"): conv(None),
                ("patch", "reads", "action"): conv(2),
                ("task", "to", "action"): conv(None),
                ("target", "drives", "action"): conv(None),
            }
            if instructions:  # a source only, like patch and task nodes
                rel[("instr", "instructs", "action")] = conv(None)
            return rel

        self.convs = nn.ModuleList(HeteroConv(relations(), aggr="sum") for _ in range(layers))
        self.norms = nn.ModuleList(
            nn.ModuleDict({t: nn.LayerNorm(d) for t in ("target", "action")}) for _ in range(layers)
        )
        self.ffns = nn.ModuleList(
            nn.ModuleDict(
                {
                    t: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
                    )
                    for t in ("target", "action")
                }
            )
            for _ in range(layers)
        )
        self.register_buffer("offsets", torch.from_numpy(offset_features()), persistent=False)

    def instruction_vectors(self, instruction: torch.Tensor) -> torch.Tensor:
        """``(...)`` phrase indices → ``(..., d)``: the projected text, or the none vector."""
        text = self.instr_proj(self.instr_table[instruction])
        return torch.where((instruction == 0)[..., None], self.instr_none, text)

    def patch_embedding(self, targets: Targets) -> torch.Tensor:
        """``(B, S, 576, d)`` what the ``feature`` arm adds to the router's input tokens."""
        slots = torch.arange(self.k, device=targets.kind.device)
        emb = self.mask_embed(targets.kind * self.k + slots)  # (B, S, K, d)
        return torch.einsum("bskp,bskd->bspd", targets.mask.float(), emb)

    def forward(
        self,
        patches: torch.Tensor,
        summary: torch.Tensor,
        task: torch.Tensor,
        targets: Targets,
        generator: torch.Generator | None = None,
        instruction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One step vector per graph.

        Args:
            patches: ``(G, 576, d)`` router outputs, G = windows × steps.
            summary: ``(G, d)`` the router's summary (task position output).
            task: ``(G, d)`` task embedding.
            targets: fields flattened to a leading ``G`` (``(G, K, ...)``).
            generator: random patch sets for ``graph_random``.
            instruction: ``(G,)`` int64 phrase indices; required with ``instructions``.

        Returns:
            ``(G, d)`` the action node's output.
        """
        g, n_patch, d = patches.shape
        k, dev = self.k, patches.device
        t_init = (
            self.kind_embed(targets.kind)
            + self.slot_embed(torch.arange(k, device=dev))
            + self.scalar_mlp(targets.scalars())
        )  # (G, K, d)
        mask = targets.mask
        if self.fusion == "graph_full":
            t_init = t_init + self.mask_feature(mask.float())
        x = {
            "patch": patches.reshape(g * n_patch, d),
            "task": self.task_proj(task),
            "target": t_init.reshape(g * k, d),
            "action": summary,
        }
        edges, attrs = self._edges(g, n_patch, mask, generator)
        if self.instructions:
            if instruction is None:
                raise ValueError("this graph has an instruction node: pass instruction")
            # One text node per slot (camera; with two slots also the action), each to the
            # step's action node. ``instruction``: (G,) or (G, slots).
            per_graph = instruction.reshape(g, -1)  # (G, slots)
            x["instr"] = self.instruction_vectors(per_graph.reshape(-1))  # (G * slots, d)
            nodes = torch.arange(per_graph.numel(), device=dev)
            edges[("instr", "instructs", "action")] = torch.stack(
                [nodes, nodes // per_graph.shape[1]]
            )
        for conv, norms, ffns in zip(self.convs, self.norms, self.ffns, strict=True):
            out = conv(x, edges, edge_attr_dict=attrs)
            for t in ("target", "action"):
                h = norms[t](x[t] + out[t])
                x[t] = h + ffns[t](h)
        return x["action"]

    def _edges(
        self, g: int, n_patch: int, mask: torch.Tensor, generator: torch.Generator | None
    ) -> tuple[dict[tuple[str, str, str], torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
        """Edge indices (and attributes) for ``g`` graphs, built without Python loops."""
        k, dev = self.k, mask.device
        graphs = torch.arange(g, device=dev)
        slots = torch.arange(g * k, device=dev)
        patch_ids = torch.arange(g * n_patch, device=dev)
        if self.fusion == "graph":
            grounding = mask
        elif self.fusion == "graph_full":
            grounding = torch.ones_like(mask)
        elif self.fusion == "graph_random":
            grounding = random_masks(mask, generator)
        else:  # b0 and feature: no grounding edges
            grounding = torch.zeros_like(mask)
        gi, ki, pi = grounding.nonzero(as_tuple=True)
        nxt = slots.view(g, k)[:, :-1].reshape(-1)
        edges = {
            ("patch", "grounds", "target"): torch.stack([gi * n_patch + pi, gi * k + ki]),
            ("task", "to", "target"): torch.stack([slots // k, slots]),
            ("target", "next", "target"): torch.stack([nxt, nxt + 1]),
            ("patch", "reads", "action"): torch.stack([patch_ids, patch_ids // n_patch]),
            ("task", "to", "action"): torch.stack([graphs, graphs]),
            ("target", "drives", "action"): torch.stack([slots, slots // k]),
        }
        attrs = {
            ("patch", "grounds", "target"): self.offsets[pi],
            ("patch", "reads", "action"): self.offsets.repeat(g, 1),
        }
        return edges, attrs
