"""Experiment 7 (``fabrics.dual``, the ``beliefs`` view): known answers for each decided property.

The design (user, 2026-11-04; features/proposal-experiments/index.md, "Experiment 7"):

- no command reaches the policy, in training or evaluation (the ``beliefs`` view);
- the step vector is the vision action plus the graph action;
- the graph action starts from no vision, and vision reaches the graph only through
  the nodes Qwen linked to it (a slot's object: the patches under its slot);
- each graph token is ``[feature (d - 16) ; RWSE (16)]``, the encodings in their own channels;
- the whole policy matches the other experiments' parameter count; every parameter is used.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.fabrics import _module
from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.structure import RW_STEPS
from mcgnn.graphs.tensors import NODE_KINDS, build
from mcgnn.graphs.views import view
from mcgnn.qwen_fusion import to_device
from mcgnn.text_embedding import DIM

D, HEADS = 32, 4


def _row(step: int = 0, vision: bool = True, slot: bool = False) -> dict:
    """Beliefs task → subgoal → object (+ a location), a belief node Qwen typed "command",
    and a command subgraph the subgoal calls for. ``vision``: Qwen links vision to the
    object; ``slot``: the object is on lettered slot A."""
    on_slot = {"slot": "A"} if slot else {}
    belief = {
        "nodes": [{"id": "n1", "type": "task", "text": "kill sheep"},
                  {"id": "n2", "type": "subgoal", "text": "attack sheep"},
                  {"id": "n3", "type": "object", "text": "sheep", **on_slot},
                  {"id": "n4", "type": "location", "text": "right side"},
                  {"id": "n5", "type": "command", "text": "attack"}],
        "edges": [{"from": "n1", "to": "n2", "type": "has_part"},
                  {"from": "n2", "to": "n3", "type": "targets"},
                  {"from": "n4", "to": "n3", "type": "location_of"},
                  {"from": "n2", "to": "n5", "type": "calls_for"}]
        + ([{"from": "vision", "to": "n3", "type": "shows"}] if vision else []),
        "problems": [],
    }  # fmt: skip
    written = {"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}],
               "edges": [{"from": "n2", "to": "c1", "type": "calls_for"}],
               "problems": []}  # fmt: skip
    slots = [["A", 230, 339, 20]] if slot else []
    return {"clip_id": "a", "step": step, "belief_valid": True, "slots": slots,
            "belief": belief, "written": written}  # fmt: skip


def _inputs(rows, ticks, seed=0):
    table = build(rows, "beliefs", structure=True)
    texts = torch.randn(len(table.texts), DIM, generator=torch.Generator().manual_seed(7))
    graph = to_device(collate(table, np.array(ticks)), texts)
    gen = torch.Generator().manual_seed(seed)
    n = int(np.array(ticks).size)
    return torch.randn(n, PATCHES, D, generator=gen), torch.randn(n, D, generator=gen), graph, table


def _fabric():
    torch.manual_seed(0)
    return _module(D, HEADS, 2, "gps_dual", 16, 0.0).eval()


def _graph_action(fabric, patches, cls, graph):
    """The graph subsystem's output: the step vector minus the vision action."""
    with torch.no_grad():
        return fabric(patches, cls, graph) - fabric.vision.tokens(patches, cls)[:, 0]


def test_the_beliefs_view_drops_every_command_and_keeps_the_beliefs():
    table = build([_row()], "beliefs", structure=True)
    tick = table.tick(0)
    words = [table.texts[i] for i in tick["node_text"]]
    assert words == ["kill sheep", "attack sheep", "sheep", "right side"]  # no "attack", no head
    assert set(tick["node_kind"].tolist()) == {NODE_KINDS.index("belief")}
    assert "turn camera" not in table.texts


def test_the_view_function_itself_returns_no_command_subgraph():
    from mcgnn.graphs.schema import Graph, Node

    beliefs = Graph([Node("n1", "task", "kill sheep"), Node("n5", "direction", "left")],
                    [("n5", "n1", "direction_of")])  # fmt: skip
    kept, commands = view(beliefs, Graph([Node("c1", "command", "walk")], []), "beliefs")
    assert [n.id for n in kept.nodes] == ["n1"]
    assert kept.edges == []
    assert commands.nodes == []
    assert commands.edges == []


def test_the_rwse_values_fill_their_own_channels_after_the_feature():
    fabric = _fabric()
    patches, cls, graph, _ = _inputs([_row()], [[0]])
    seen = {}

    def keep(module, args):  # a pre-hook that returns None leaves the input as it is
        seen.setdefault("x", args[0])

    fabric.readers[0].register_forward_pre_hook(keep)
    with torch.no_grad():
        fabric(patches, cls, graph)
    placed = fabric._tokens(graph, 1)
    x = seen["x"]
    assert x.shape[1] == D
    assert torch.equal(x[:, : D - RW_STEPS], placed.x)  # the feature, unchanged
    assert torch.equal(x[:, D - RW_STEPS :], graph.fabric.encodings.node[:, :RW_STEPS].float())


def test_without_a_vision_link_the_graph_action_sees_no_vision():
    fabric = _fabric()
    patches, cls, graph, _ = _inputs([_row(vision=False)], [[0]])
    base = _graph_action(fabric, patches, cls, graph)
    assert torch.allclose(base, _graph_action(fabric, patches + 1.0, cls + 1.0, graph), atol=1e-6)
    # The vision action does change: the step vector reads vision through it.
    with torch.no_grad():
        assert not torch.allclose(fabric(patches, cls, graph), fabric(patches + 1.0, cls, graph))


def test_a_vision_link_lets_vision_into_the_graph():
    fabric = _fabric()
    patches, cls, graph, _ = _inputs([_row(vision=True)], [[0]])
    base = _graph_action(fabric, patches, cls, graph)
    assert not torch.allclose(base, _graph_action(fabric, patches + 1.0, cls, graph), atol=1e-6)


def test_a_slot_object_reads_only_the_patches_under_its_slot():
    fabric = _fabric()
    patches, cls, graph, _ = _inputs([_row(vision=False, slot=True)], [[0]])
    under = graph.slot_index[0].tolist()
    assert under
    outside = next(p for p in range(PATCHES) if p not in under)
    base = _graph_action(fabric, patches, cls, graph)
    # The vision stack mixes every patch into every vision token, so a change anywhere moves
    # the patches under the slot too; the test is on what the graph may read, so the vision
    # stack's outputs are fixed and only the memory row read is changed.
    tokens = fabric.vision.tokens(patches, cls)
    fabric.vision.tokens = lambda p, c, _t=tokens: _t.clone()
    moved_out, moved_in = tokens.clone(), tokens.clone()
    moved_out[0, 1 + outside] += 1.0
    moved_in[0, 1 + under[0]] += 1.0
    fabric.vision.tokens = lambda p, c, _t=moved_out: _t
    assert torch.allclose(
        base, _graph_action(fabric, patches, cls, graph) - (moved_out - tokens)[:, 0], atol=1e-6
    )
    fabric.vision.tokens = lambda p, c, _t=moved_in: _t
    assert not torch.allclose(base, _graph_action(fabric, patches, cls, graph), atol=1e-6)


def test_the_whole_policy_has_the_other_experiments_count():
    from mcgnn.fabrics.dual import VISION_WIDTH
    from mcgnn.policy import Policy, PolicyConfig

    policy = Policy(PolicyConfig(n_tasks=1, fusion="gps_dual", graph_layers=4, cls_token=True))
    count = sum(p.numel() for p in policy.parameters())
    assert policy.router is None
    assert abs(count - 60_500_038) / 60_500_038 < 0.001  # experiment 2's recorded count
    assert policy.qwen.vision.rounds[0].mlp[0].out_features == VISION_WIDTH == 2048


def test_every_parameter_is_used():
    fabric = _module(D, HEADS, 2, "gps_dual", 16, 0.0).train()
    patches, cls, graph, _ = _inputs([_row(vision=True, slot=True), _row(5)], [[0, 1]])
    out = fabric(patches, cls, graph)
    (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(1))).sum().backward()
    unused = [n for n, p in fabric.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_a_micro_batch_slice_equals_its_steps_alone():
    fabric = _fabric()
    rows = [_row(0), _row(5, vision=False)]
    patches, cls, graph, _ = _inputs(rows, [[0, 1, -1, 1]])
    with torch.no_grad():
        whole = fabric(patches, cls, graph)
        part = fabric(patches[2:], cls[2:], graph.graphs(2, 4))
    assert torch.allclose(whole[2:], part, atol=1e-5)


def test_a_table_without_encodings_is_refused():
    fabric = _fabric()
    table = build([_row()], "beliefs", structure=False)
    graph = to_device(
        collate(table, np.zeros((1, 1), np.int64)), torch.randn(len(table.texts), DIM)
    )
    with pytest.raises(ValueError, match="structure=True"):
        fabric(torch.randn(1, PATCHES, D), torch.randn(1, D), graph)
