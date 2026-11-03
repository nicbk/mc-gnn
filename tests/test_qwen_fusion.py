"""System 1's arms over Qwen's graph (``mcgnn.qwen_fusion``): E5's and the proposal's."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.tensors import build
from mcgnn.qwen_fusion import DENSE_ARMS, QWEN_ARMS, QwenGraphFusion, to_device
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


@pytest.mark.parametrize("arm", ["qwen_dense", "qwen_transformer", "qwen_gcn", "qwen_json"])
def test_only_the_graph_arms_read_qwen_edge_types(arm):
    """Arm A sees Qwen's nodes but not its edges; B and C read the edge type's words.

    The JSON arm reads no edges either: its edges are written into the
    document it reads instead (tests/test_json_document.py). The GAT reads an
    edge's type only when it competes with another edge (the test below).
    """
    torch.manual_seed(0)
    model = QwenGraphFusion(D, heads=4, layers=2, arm=arm).eval()
    a = model(*_inputs([_row(0, edge="targets")], [0]))
    b = model(*_inputs([_row(0, edge="needs")], [0]))
    # Texts get their vectors by first appearance; keep the node words identical in both.
    if arm in DENSE_ARMS:
        assert torch.allclose(a, b, atol=1e-5)
    else:
        assert not torch.allclose(a, b, atol=1e-5)


def test_the_gat_reads_an_edge_type_only_where_edges_compete():
    """Known answer for a GAT (Veličković et al.): edge features enter the attention
    scores only, and the scores are normalised over a node's incoming edges of one
    relation. A node with a single incoming Qwen edge weights it 1 whatever its type;
    with two, changing one edge's type changes their weights and so the output.
    """
    torch.manual_seed(0)
    model = QwenGraphFusion(D, heads=4, layers=1, arm="qwen_gat").eval()
    word = {w: torch.randn(DIM, generator=torch.Generator().manual_seed(i))
            for i, w in enumerate(("targets", "needs", "controls"))}  # fmt: skip

    def graph(types: list[str]) -> object:
        from mcgnn.qwen_fusion import QwenGraph

        q = 3  # nodes 1 (and 2) → node 0 → action
        sources = list(range(1, len(types) + 1))
        empty = torch.zeros(0, dtype=torch.long)
        return QwenGraph(
            text=torch.randn(q, DIM, generator=torch.Generator().manual_seed(7)),
            type=word["targets"].repeat(q, 1), kind=torch.zeros(q, dtype=torch.long),
            graph=torch.zeros(q, dtype=torch.long),
            qq_index=torch.tensor([sources, [0] * len(types)]),
            qq_type=torch.stack([word[t] for t in types]),
            vision_node=empty, vision_type=torch.zeros(0, DIM),
            slot_index=torch.zeros(2, 0, dtype=torch.long),
            qa_index=torch.tensor([[0], [0]]), qa_type=word["controls"][None],
        )  # fmt: skip

    patches = torch.randn(1, 576, D, generator=torch.Generator().manual_seed(3))
    summary = torch.randn(1, D, generator=torch.Generator().manual_seed(4))
    # Read node 0's state after one round (the action's input in the next round).
    states = {}

    def keep(module, inputs, output):
        states["qwen"] = output["qwen"].detach().clone()

    model.convs[0].register_forward_hook(keep)
    with torch.no_grad():
        model(patches, summary, graph(["targets"]))
        alone_a = states["qwen"][0]
        model(patches, summary, graph(["needs"]))
        alone_b = states["qwen"][0]
        model(patches, summary, graph(["targets", "targets"]))
        pair_a = states["qwen"][0]
        model(patches, summary, graph(["targets", "needs"]))
        pair_b = states["qwen"][0]
    assert torch.allclose(alone_a, alone_b, atol=1e-6)
    assert not torch.allclose(pair_a, pair_b, atol=1e-6)


@pytest.mark.parametrize("arm", ["qwen_dense", "qwen_gat", "qwen_json"])
def test_the_matched_arms_have_the_graph_transformers_parameter_count(arm):
    """The proposal: parameters "approximately constant" across arms; each matched arm's
    feed-forwards are widened to B's count, at the trained width, heads and depth."""
    with torch.device("meta"):
        b = sum(p.numel() for p in QwenGraphFusion(512, 8, 4, "qwen_transformer").parameters())
        x = sum(p.numel() for p in QwenGraphFusion(512, 8, 4, arm).parameters())
    assert abs(x - b) / b < 0.001


def test_the_json_arm_reads_token_order_and_arm_a_does_not():
    """A document is a sequence (positions embedded); A's nodes are a set."""
    rows = [_row(0)]
    patches, summary, graph = _inputs(rows, [0])
    order = torch.tensor([2, 0, 1])  # the same three nodes, in another order
    shuffled = type(graph)(**{**vars(graph), "text": graph.text[order],
                              "type": graph.type[order], "kind": graph.kind[order]})  # fmt: skip
    # Node indices in edges are not remapped; neither arm reads edges.
    for arm, order_matters in (("qwen_dense", False), ("qwen_json", True)):
        torch.manual_seed(0)
        model = QwenGraphFusion(D, heads=4, layers=2, arm=arm).eval()
        with torch.no_grad():
            same = torch.allclose(model(patches, summary, graph),
                                  model(patches, summary, shuffled), atol=1e-5)  # fmt: skip
        assert same != order_matters, arm


def test_a_slice_of_graphs_equals_collating_those_steps_alone():
    rows = [_row(0), _row(5, text="pig"), _row(10, edge="needs")]
    _, _, whole = _inputs(rows, [0, 1, -1, 2])
    _, _, alone = _inputs(rows, [-1, 2])
    part = whole.graphs(2, 4)
    for name in vars(alone):
        assert torch.equal(getattr(part, name), getattr(alone, name)), name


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
