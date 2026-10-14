"""System 1's three arms over Qwen's graph (``mcgnn.qwen_fusion``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.tensors import build
from mcgnn.qwen_fusion import QWEN_ARMS, QwenGraphFusion, to_device
from mcgnn.targets.geometry import offset_features
from mcgnn.text_embedding import DIM

D = 32


def _row(step: int, edge: str = "targets", text: str = "sheep") -> dict:
    return {
        "clip_id": "a", "step": step, "belief_valid": True, "slots": [["A", 230, 339, 20]],
        "belief": {"nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                             {"id": "n2", "type": "object", "text": text, "slot": "A"}],
                   "edges": [{"from": "n1", "to": "n2", "type": edge},
                             {"from": "vision", "to": "n2", "type": "shows"}], "problems": []},
        "written": {"nodes": [{"id": "c1", "type": "command", "text": "attack"}],
                    "edges": [{"from": "n1", "to": "c1", "type": "calls_for"}], "problems": []},
    }  # fmt: skip


def _vector(text: str) -> np.ndarray:
    seed = int.from_bytes(text.encode()[:8].ljust(8, b"_"), "little")
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def _inputs(rows, ticks, seed=0):
    table = build(rows)
    # Each word's vector depends on the word only, as with the real encoder.
    texts = torch.from_numpy(np.stack([_vector(t) for t in table.texts]))
    graph = to_device(collate(table, np.array(ticks)), texts)
    g = len(ticks)
    gen = torch.Generator().manual_seed(seed)
    patches = torch.randn(g, PATCHES, D, generator=gen)
    summary = torch.randn(g, D, generator=gen)
    return patches, summary, graph


def test_the_patch_grid_matches_the_offsets():
    assert len(offset_features()) == PATCHES


@pytest.mark.parametrize("arm", QWEN_ARMS)
def test_every_arm_gives_one_vector_per_step_and_handles_a_step_without_a_graph(arm):
    torch.manual_seed(0)
    model = QwenGraphFusion(D, heads=4, layers=2, arm=arm)
    patches, summary, graph = _inputs([_row(0), _row(5)], [0, -1, 1])
    out = model(patches, summary, graph)
    assert out.shape == (3, D)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert model.text_proj.weight.grad is not None  # Qwen's words reach the action
    assert model.text_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", QWEN_ARMS)
def test_only_the_graph_arms_read_qwen_edge_types(arm):
    """Arm A sees Qwen's nodes but not its edges; B and C read the edge type's words."""
    torch.manual_seed(0)
    model = QwenGraphFusion(D, heads=4, layers=2, arm=arm).eval()
    a = model(*_inputs([_row(0, edge="targets")], [0]))
    b = model(*_inputs([_row(0, edge="needs")], [0]))
    # Texts get their vectors by first appearance; keep the node words identical in both.
    if arm == "qwen_dense":
        assert torch.allclose(a, b, atol=1e-5)
    else:
        assert not torch.allclose(a, b, atol=1e-5)


def test_a_slice_of_graphs_equals_collating_those_steps_alone():
    rows = [_row(0), _row(5, text="pig"), _row(10, edge="needs")]
    _, _, whole = _inputs(rows, [0, 1, -1, 2])
    _, _, alone = _inputs(rows, [-1, 2])
    part = whole.graphs(2, 4)
    for name in vars(alone):
        assert torch.equal(getattr(part, name), getattr(alone, name)), name
