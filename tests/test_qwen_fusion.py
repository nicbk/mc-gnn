"""System 1's three arms over Qwen's graph (``mcgnn.qwen_fusion``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.tensors import build
from mcgnn.qwen_fusion import E5_ARMS, QwenGraphFusion, to_device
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


@pytest.mark.parametrize("arm", E5_ARMS)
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


@pytest.mark.parametrize("arm", E5_ARMS)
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
        if name == "fabric":  # the proposal's inputs: tests/test_fabrics.py
            continue
        mine, theirs = getattr(part, name), getattr(alone, name)
        if theirs is None:  # a field only some arms fill (e.g. task_text)
            assert mine is None, name
            continue
        assert torch.equal(mine, theirs), name
    assert torch.equal(part.fabric.slot_link, alone.fabric.slot_link)
    assert torch.equal(part.fabric.slot_patch_link, alone.fabric.slot_patch_link)


def test_e5_graph_arms_train_with_four_rounds():
    """The user's depth (2026-10-15): B and C pass messages 4 rounds; A keeps 2."""
    pytest.importorskip("modal")
    from mcgnn.modal_e5 import e5_config

    assert e5_config("qwen_transformer").graph_layers == 4
    assert e5_config("qwen_gcn").graph_layers == 4
    assert e5_config("qwen_dense").graph_layers == 4  # A matches B (user, 2026-10-15)


@pytest.mark.parametrize("arm", ["qwen_transformer", "qwen_gcn"])
def test_a_node_four_hops_out_reaches_the_action_with_four_rounds_only(arm):
    """Known answer for the depth (user, 2026-10-15): along n3 → n2 → n1 → n0 → action,
    n3's words change the action only when messages pass 4 rounds."""
    from mcgnn.qwen_fusion import QwenGraph

    def chain(text3: torch.Tensor) -> QwenGraph:
        q = 4
        text = torch.randn(q, DIM, generator=torch.Generator().manual_seed(1))
        text[3] = text3
        word = torch.randn(DIM, generator=torch.Generator().manual_seed(2))
        empty = torch.zeros(0, dtype=torch.long)
        return QwenGraph(
            text=text, type=word.repeat(q, 1), kind=torch.zeros(q, dtype=torch.long),
            graph=torch.zeros(q, dtype=torch.long),
            qq_index=torch.tensor([[3, 2, 1], [2, 1, 0]]), qq_type=word.repeat(3, 1),
            vision_node=empty, vision_type=torch.zeros(0, DIM),
            slot_index=torch.zeros(2, 0, dtype=torch.long),
            qa_index=torch.tensor([[0], [0]]), qa_type=word[None],
        )  # fmt: skip

    patches = torch.randn(1, 576, D, generator=torch.Generator().manual_seed(3))
    summary = torch.randn(1, D, generator=torch.Generator().manual_seed(4))
    a, b = torch.zeros(DIM), torch.ones(DIM)
    for layers, reaches in ((2, False), (4, True)):
        torch.manual_seed(0)
        model = QwenGraphFusion(D, heads=4, layers=layers, arm=arm).eval()
        with torch.no_grad():
            changed = not torch.allclose(
                model(patches, summary, chain(a)), model(patches, summary, chain(b))
            )
        assert changed == reaches, (layers, arm)


def _chain_graph(text3: torch.Tensor, qq_index: torch.Tensor) -> object:
    """Four Qwen nodes, node 0 → action; ``qq_index`` gives Qwen's own edges."""
    from mcgnn.qwen_fusion import QwenGraph

    q = 4
    text = torch.randn(q, DIM, generator=torch.Generator().manual_seed(1))
    text[3] = text3
    word = torch.randn(DIM, generator=torch.Generator().manual_seed(2))
    empty = torch.zeros(0, dtype=torch.long)
    return QwenGraph(
        text=text, type=word.repeat(q, 1), kind=torch.zeros(q, dtype=torch.long),
        graph=torch.zeros(q, dtype=torch.long), qq_index=qq_index,
        qq_type=word.repeat(qq_index.shape[1], 1), vision_node=empty,
        vision_type=torch.zeros(0, DIM), slot_index=torch.zeros(2, 0, dtype=torch.long),
        qa_index=torch.tensor([[0], [0]]), qa_type=word[None],
    )  # fmt: skip


def test_arm_a_differs_from_b_only_in_attending_to_every_node():
    """The baseline's one difference (user, 2026-10-15): A reads every node in one round
    and ignores Qwen's edges; B needs the edges and the depth. Their parameters differ only
    in the attention (A) against the per-relation convolutions (B)."""
    patches = torch.randn(1, 576, D, generator=torch.Generator().manual_seed(3))
    summary = torch.randn(1, D, generator=torch.Generator().manual_seed(4))
    chain = torch.tensor([[3, 2, 1], [2, 1, 0]])
    none = torch.zeros(2, 0, dtype=torch.long)
    a_text, b_text = torch.zeros(DIM), torch.ones(DIM)

    def output(arm, layers, text3, edges):
        torch.manual_seed(0)
        model = QwenGraphFusion(D, heads=4, layers=layers, arm=arm).eval()
        with torch.no_grad():
            return model(patches, summary, _chain_graph(text3, edges))

    # One round: node 3 (4 hops along the edges) reaches A's action, not B's.
    assert not torch.allclose(output("qwen_dense", 1, a_text, chain),
                              output("qwen_dense", 1, b_text, chain))  # fmt: skip
    assert torch.allclose(output("qwen_transformer", 1, a_text, chain),
                          output("qwen_transformer", 1, b_text, chain))  # fmt: skip
    # Qwen's edges change B's output and leave A's unchanged.
    assert torch.allclose(output("qwen_dense", 4, a_text, chain),
                          output("qwen_dense", 4, a_text, none))  # fmt: skip
    assert not torch.allclose(output("qwen_transformer", 4, a_text, chain),
                              output("qwen_transformer", 4, a_text, none))  # fmt: skip
    # Shared parts are the same modules, with the same shapes, in both arms; A's
    # feed-forwards are widened so the two have the same number of parameters, and A has
    # no per-edge-kind modules (user, 2026-10-15).
    a = QwenGraphFusion(D, heads=4, layers=4, arm="qwen_dense")
    b = QwenGraphFusion(D, heads=4, layers=4, arm="qwen_transformer")
    shared = ("text_proj", "type_proj", "kind_embed", "offset_proj", "norms")
    for name in shared:
        sa = [p.shape for p in getattr(a, name).parameters()]
        assert sa == [p.shape for p in getattr(b, name).parameters()], name
    count_a = sum(p.numel() for p in a.parameters())
    count_b = sum(p.numel() for p in b.parameters())
    assert abs(count_a - count_b) / count_b < 0.005
    assert not hasattr(a, "convs")
    assert len(a.attns) == 4


@pytest.mark.parametrize("arm", ["qwen_dense", "qwen_transformer"])
def test_e5s_modules_are_unchanged_so_their_checkpoints_load(arm):
    """E5's arms are built exactly as trained (the proposal's are mcgnn.fabrics): A and B
    have the parameter counts E5 recorded, at d 512, 8 heads, 4 rounds."""
    with torch.device("meta"):
        count = sum(p.numel() for p in QwenGraphFusion(512, 8, 4, arm).parameters())
    assert count == {"qwen_transformer": 36_250_624, "qwen_dense": 36_248_584}[arm]
