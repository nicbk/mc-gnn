"""What the proposal's fabrics read beyond E5's ``QwenGraph``: slot links and the encodings.

``qwen_fusion.to_device`` attaches a ``FabricInputs`` to every ``QwenGraph``
(``QwenGraph.fabric``); E5's arms ignore it. ``QwenGraph.graphs`` slices it
for a micro-batch with ``graphs`` below, renumbered as ``collate`` would have.
Shapes are as in ``graphs.batch.GraphBatch``, on the training device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mcgnn.graphs.batch import GraphBatch


@dataclass
class Encodings:
    """Experiment 5's encodings of a batch's graphs, graph by graph (``graphs.structure``)."""

    tok_count: torch.Tensor  # (G,) int64 tokens per graph
    node: torch.Tensor  # (ΣT, ENCODING_DIM) float32
    node_graph: torch.Tensor  # (ΣT,) int64
    pair_graph: torch.Tensor  # (ΣT²,) int64
    pair_i: torch.Tensor  # (ΣT²,) int64 local token
    pair_j: torch.Tensor  # (ΣT²,) int64 local token
    distance: torch.Tensor  # (ΣT²,) int64 bucket
    direction: torch.Tensor  # (ΣT²,) int64
    path: torch.Tensor  # (ΣT², PATH_EDGES) int64 local edge tokens, -1 none

    def graphs(self, first: int, stop: int) -> Encodings:
        """Graphs ``first … stop - 1``, renumbered from 0."""
        tokens = (self.node_graph >= first) & (self.node_graph < stop)
        pairs = (self.pair_graph >= first) & (self.pair_graph < stop)
        return Encodings(
            tok_count=self.tok_count[first:stop],
            node=self.node[tokens],
            node_graph=self.node_graph[tokens] - first,
            pair_graph=self.pair_graph[pairs] - first,
            pair_i=self.pair_i[pairs],
            pair_j=self.pair_j[pairs],
            distance=self.distance[pairs],
            direction=self.direction[pairs],
            path=self.path[pairs],
        )


@dataclass
class FabricInputs:
    """Slot links (every arm's edge tokens) and, for experiment 5, the encodings."""

    slot_link: torch.Tensor  # (L,) int64 the qwen node of each slot link
    slot_patch_link: torch.Tensor  # (S,) int64 the link of each slot_index column
    encodings: Encodings | None

    @classmethod
    def from_batch(cls, batch: GraphBatch, device: torch.device) -> FabricInputs:
        """The batch's arrays on ``device``."""

        def t(values: object, dtype: torch.dtype = torch.long) -> torch.Tensor:
            return torch.as_tensor(values).to(device=device, dtype=dtype)

        encodings = None
        if batch.structure:
            encodings = Encodings(
                tok_count=t(batch.tok_count), node=t(batch.enc_node, torch.float32),
                node_graph=t(batch.enc_graph), pair_graph=t(batch.pair_graph),
                pair_i=t(batch.pair_i), pair_j=t(batch.pair_j), distance=t(batch.enc_distance),
                direction=t(batch.enc_direction), path=t(batch.enc_path),
            )  # fmt: skip
        return cls(t(batch.slot_link), t(batch.slot_patch_link), encodings)

    def graphs(
        self, first: int, stop: int, keep: torch.Tensor, new_id: torch.Tensor,
        slot_kept: torch.Tensor,
    ) -> FabricInputs:  # fmt: skip
        """Graphs ``first … stop - 1``, renumbered from 0 (``QwenGraph.graphs``).

        ``keep`` and ``new_id``: the qwen nodes kept and their new indices;
        ``slot_kept``: the ``slot_index`` columns kept.
        """
        link_kept = keep[self.slot_link]
        new_link = torch.cumsum(link_kept.long(), 0) - 1
        return FabricInputs(
            slot_link=new_id[self.slot_link[link_kept]],
            slot_patch_link=new_link[self.slot_patch_link[slot_kept]],
            encodings=self.encodings.graphs(first, stop) if self.encodings is not None else None,
        )
