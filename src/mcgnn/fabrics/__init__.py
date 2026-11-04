"""The proposal's fabrics: between the base transformer and the action head.

A fabric reads the patches (and Qwen's graph) and gives the action head one
vector per step (features/proposal-experiments/index.md, review-guide.md).

Every fabric is built from PyTorch Geometric's ``GPSConv`` (``fabrics.layer``):

- ``gps_patches`` (experiment 1): ``fabrics.patches.PatchFabric``;
- ``gps_graph`` (2, 2a, 3, 3a), ``gps_json`` (4, 4a), ``gps_structure`` (5, 5a):
  ``fabrics.graph.GraphFabric`` in its three modes.

Experiment 6 (``tconv_temporal``, ``fabrics.temporal.TemporalGraphFabric``) is
PyG's ``TransformerConv`` instead, and replaces the base transformer as well
(``qwen_fusion.NO_ROUTER_ARMS``): it is matched to the base transformer's and B's
counts together (``extra``), so the whole policy matches the other experiments'.
Experiment 7 (``gps_dual``, ``fabrics.dual.DualFabric``) is matched the same way;
its vision subsystem's width is fixed and the matched width is its graph
subsystem's.

**Parameters** (user, 2026-11-03: matched, none wasted): every fabric has as
many as E5's graph transformer B as trained, at the same width, heads and
rounds (``TARGET_PARAMETERS`` at the trained size), within one MLP unit per
round: ``build_fabric`` sets the MLP width that gets there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import nn

# E5's arm B (qwen_transformer) as trained, at d 512, 8 heads and 4 rounds: the count every
# fabric is matched to at that size, as E5's arm A was (user, 2026-10-15).
TARGET_PARAMETERS = 36_250_624
FABRIC_MODES = {"gps_graph": "graph", "gps_json": "json", "gps_structure": "structure"}


def _import_fabrics() -> None:
    """Import the fabric modules, and with them PyG, before any ``torch.device("meta")`` block.

    PyG's import imports ``torch._dynamo``, whose own import runs tensor ops.
    Inside a device context, on the images' torch 2.8.0, those ops reach
    ``torch._dynamo.disable`` before it exists, and the import fails ("partially
    initialized module 'torch._dynamo'"). That stopped every training on
    2026-11-03. Torch 2.14, used locally, does not fail, so a local test cannot
    show it.
    """
    import mcgnn.fabrics.dual
    import mcgnn.fabrics.graph
    import mcgnn.fabrics.patches
    import mcgnn.fabrics.temporal  # noqa: F401


def _module(d: int, heads: int, layers: int, arm: str, width: int, dropout: float) -> nn.Module:
    from mcgnn.fabrics.dual import DualFabric
    from mcgnn.fabrics.graph import GraphFabric
    from mcgnn.fabrics.patches import PatchFabric
    from mcgnn.fabrics.temporal import TemporalGraphFabric

    if arm == "gps_patches":
        return PatchFabric(d, heads, layers, width, dropout)
    if arm == "tconv_temporal":
        return TemporalGraphFabric(d, heads, layers, width, dropout)
    if arm == "gps_dual":
        return DualFabric(d, heads, layers, width, dropout)
    if arm in FABRIC_MODES:
        return GraphFabric(d, heads, layers, width, dropout, FABRIC_MODES[arm])
    raise ValueError(f"no fabric {arm!r}")


def _count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def target_parameters(d: int, heads: int, layers: int) -> int:
    """E5's arm B's parameter count at this size (``TARGET_PARAMETERS`` at the trained one)."""
    from mcgnn.qwen_fusion import QwenGraphFusion

    _import_fabrics()  # outside the meta block (``_import_fabrics``)
    with torch.device("meta"):
        return _count(QwenGraphFusion(d, heads, layers, "qwen_transformer"))


def matched_width(d: int, heads: int, layers: int, arm: str, extra: int = 0) -> int:
    """The MLP width that gives ``arm`` B's count plus ``extra`` (within one unit per round).

    Counts the fabric at two widths on the meta device (no memory): the count
    is linear in the width. ``extra``: parameters the arm takes over from the
    rest of the policy (experiment 6: the base transformer's).
    """
    _import_fabrics()  # outside the meta block (``_import_fabrics``)
    with torch.device("meta"):
        at_1 = _count(_module(d, heads, layers, arm, 1, 0.0))
        at_2 = _count(_module(d, heads, layers, arm, 2, 0.0))
    per_unit = at_2 - at_1
    target = target_parameters(d, heads, layers) + extra
    return max(1, 1 + round((target - at_1) / per_unit))


def build_fabric(
    d: int, heads: int, layers: int, arm: str, dropout: float, extra: int = 0
) -> nn.Module:
    """The fabric of ``arm``, at the matched width (module docstring; ``extra``: there)."""
    return _module(d, heads, layers, arm, matched_width(d, heads, layers, arm, extra), dropout)
