"""The proposal's GPS fabrics (``mcgnn.fabrics``): shapes, matched and used parameters, and
what each can see of a graph's structure (known answers)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.fabrics import TARGET_PARAMETERS, build_fabric, matched_width
from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.tensors import build
from mcgnn.qwen_fusion import FABRIC_ARMS, NO_ROUTER_ARMS, to_device
from mcgnn.text_embedding import DIM

D, HEADS = 32, 4


def _vector(text: str) -> np.ndarray:
    seed = int.from_bytes(text.encode()[:8].ljust(8, b"_"), "little")
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def _row(step: int = 0, edges: list[tuple[str, str]] | None = None) -> dict:
    """Two subgoals and two objects; by default attack → sheep and avoid → zombie, a screen
    edge, a slot, and a command the attack calls for."""
    edges = edges if edges is not None else [("n1", "n3"), ("n2", "n4")]
    belief = {
        "nodes": [{"id": "n1", "type": "subgoal", "text": "attack"},
                  {"id": "n2", "type": "subgoal", "text": "avoid"},
                  {"id": "n3", "type": "object", "text": "sheep", "slot": "A"},
                  {"id": "n4", "type": "object", "text": "zombie"}],
        "edges": [{"from": a, "to": b, "type": "targets"} for a, b in edges]
        + [{"from": "vision", "to": "n3", "type": "shows"}],
        "problems": [],
    }  # fmt: skip
    written = {"nodes": [{"id": "c1", "type": "command", "text": "attack"}],
               "edges": [{"from": "n1", "to": "c1", "type": "calls_for"}],
               "problems": []}  # fmt: skip
    return {"clip_id": "a", "step": step, "belief_valid": True, "slots": [["A", 230, 339, 20]],
            "belief": belief, "written": written}  # fmt: skip


def _inputs(rows, ticks, structure=False, seed=0):
    table = build(rows, "full", structure=structure)
    texts = torch.from_numpy(np.stack([_vector(t) for t in table.texts]))
    graph = to_device(collate(table, np.array(ticks)), texts)
    gen = torch.Generator().manual_seed(seed)
    patches = torch.randn(len(ticks), PATCHES, D, generator=gen)
    summary = torch.randn(len(ticks), D, generator=gen)
    return patches, summary, graph


def _fabric(arm: str, width: int = 16):
    from mcgnn.fabrics import _module

    torch.manual_seed(0)
    return _module(D, HEADS, 2, arm, width, 0.0)


@pytest.mark.parametrize("arm", ["gps_patches", "gps_graph", "gps_structure"])
def test_every_fabric_gives_one_vector_per_step_even_without_a_graph(arm):
    fabric = _fabric(arm)
    patches, summary, graph = _inputs([_row(0), _row(5)], [0, -1, 1], structure=True)
    out = fabric(patches, summary, graph)
    assert out.shape == (3, D)
    assert torch.isfinite(out).all()


# Experiment 6 is matched with the base transformer it replaces: tests/test_temporal_fabric.py.
@pytest.mark.parametrize("arm", [a for a in FABRIC_ARMS if a not in NO_ROUTER_ARMS])
def test_every_fabric_has_the_target_count_at_the_trained_size(arm):
    from mcgnn.fabrics import target_parameters

    assert target_parameters(512, 8, 4) == TARGET_PARAMETERS  # E5's B, as recorded
    with torch.device("meta"):
        count = sum(p.numel() for p in build_fabric(512, 8, 4, arm, 0.1).parameters())
    assert abs(count - TARGET_PARAMETERS) / TARGET_PARAMETERS < 0.001
    assert matched_width(512, 8, 4, arm) > 1024  # all wider than B's 1,024


@pytest.mark.parametrize("arm", ["gps_patches", "gps_graph", "gps_structure"])
def test_every_parameter_of_every_fabric_is_used(arm):
    """No parameter blindly wasted (user, 2026-11-03): each gets a gradient."""
    fabric = _fabric(arm).train()
    patches, summary, graph = _inputs([_row(0), _row(5)], [0, 1], structure=True)
    out = fabric(patches, summary, graph)
    # A random projection: a plain sum of a LayerNorm's output has no gradient at all.
    (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(1))).sum().backward()
    unused = [n for n, p in fabric.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_only_experiment_5_can_tell_which_subgoal_targets_which_object():
    """The wiring example (2026-11-03): attack → sheep, avoid → zombie, against the swap.
    The same tokens either way, so the fabric without structure must give the same output;
    experiment 5's, told the connectivity, must not."""
    plain, structured = _fabric("gps_graph").eval(), _fabric("gps_structure").eval()
    a = _inputs([_row(edges=[("n1", "n3"), ("n2", "n4")])], [0], structure=True)
    b = _inputs([_row(edges=[("n1", "n4"), ("n2", "n3")])], [0], structure=True)
    with torch.no_grad():
        assert torch.allclose(plain(*a), plain(*b), atol=1e-5)
        assert not torch.allclose(structured(*a), structured(*b), atol=1e-4)


def test_without_structure_the_order_of_the_nodes_does_not_matter():
    """No positional encoding: a set of tokens (the user's random-order idea is built in)."""
    fabric = _fabric("gps_graph").eval()
    row = _row()
    shuffled = _row()
    shuffled["belief"]["nodes"] = shuffled["belief"]["nodes"][::-1]
    with torch.no_grad():
        assert torch.allclose(fabric(*_inputs([row], [0])), fabric(*_inputs([shuffled], [0])),
                              atol=1e-5)  # fmt: skip


def test_a_micro_batch_slice_equals_collating_its_steps_alone():
    """``QwenGraph.graphs`` slices the fabric inputs (slot links, encodings) consistently."""
    fabric = _fabric("gps_structure").eval()
    rows = [_row(0), _row(5, edges=[("n1", "n4")]), _row(10)]
    patches, summary, whole = _inputs(rows, [0, 1, -1, 2], structure=True)
    with torch.no_grad():
        full = fabric(patches, summary, whole)
        part = fabric(patches[1:3], summary[1:3], whole.graphs(1, 3))
    assert torch.allclose(full[1:3], part, atol=1e-5)


def test_the_eigenvector_signs_are_flipped_in_training_only():
    fabric = _fabric("gps_structure")
    _, _, graph = _inputs([_row()], [0], structure=True)
    enc = graph.fabric.encodings
    fabric.eval()
    assert torch.equal(fabric._flip_signs(enc.node, enc.node_graph), enc.node)
    fabric.train()
    torch.manual_seed(3)
    flipped = fabric._flip_signs(enc.node, enc.node_graph)
    keep = list(range(16)) + list(range(24, 32))  # return probabilities and eigenvalues
    assert torch.equal(flipped[:, keep], enc.node[:, keep])
    assert torch.equal(flipped[:, 16:24].abs(), enc.node[:, 16:24].abs())


def test_experiment_5_refuses_a_table_without_encodings():
    with pytest.raises(ValueError, match="structure=True"):
        _fabric("gps_structure")(*_inputs([_row()], [0], structure=False))


def test_experiment_1_reads_the_patches_and_not_the_graph():
    fabric = _fabric("gps_patches").eval()
    patches, summary, graph = _inputs([_row()], [0])
    _, _, other = _inputs([_row(edges=[])], [0])
    changed = patches.clone()
    changed[0, 7] += 1.0
    with torch.no_grad():
        assert torch.equal(fabric(patches, summary, graph), fabric(patches, summary, other))
        assert not torch.allclose(fabric(patches, summary, graph), fabric(changed, summary, graph))


def test_the_token_graph_encodings_have_known_values():
    """A path a → b with its edge token: distances, directions and the bipartite walk."""
    from mcgnn.graphs import structure as st

    pairs, groups = st.incidence(2, np.array([[0, 1]]), np.zeros((0, 1)), np.zeros(0),
                                 np.zeros((0, 1)))  # fmt: skip
    assert pairs.tolist() == [[2, 3]]
    assert groups.tolist() == [0]
    enc = st.encode(2, pairs)
    a, b, e = 2, 3, 4
    assert (enc.distance[a, b], enc.distance[a, e], enc.distance[a, st.ACTION]) == (
        2, 1, st.UNREACHABLE,
    )  # fmt: skip
    assert (enc.direction[a, e], enc.direction[e, b], enc.direction[e, a],
            enc.direction[b, e]) == (1, 2, 3, 4)  # fmt: skip
    assert enc.path[a, b].tolist() == [e, -1, -1, -1]
    # a – e – b: a walk from a is back at step 2 with probability 1/2 (e has two neighbours).
    assert enc.node[a, 0] == pytest.approx(0.5)
    assert enc.node[e, 0] == pytest.approx(1.0)


def test_a_table_with_encodings_equals_the_plain_one_in_everything_else():
    """Experiment 5's table may differ from experiment 2's by the encodings alone
    (``modal_e5.e5_graphs``, ``texts_from``); the check refuses any other difference."""
    from dataclasses import fields

    from mcgnn.graphs.tensors import STRUCTURE_FIELDS, GraphTable
    from mcgnn.modal_e5 import _check_same_graphs

    defaults = [f.name for f in fields(GraphTable) if f.name in STRUCTURE_FIELDS]
    assert defaults == list(STRUCTURE_FIELDS)  # every field add_structure fills, and no other
    rows = [_row(0), _row(5, edges=[("n1", "n4")])]
    plain, structured = build(rows, "full"), build(rows, "full", structure=True)
    _check_same_graphs(structured, plain, "plain")
    other = build([_row(0), _row(5)], "full")
    with pytest.raises(ValueError, match="differs"):
        _check_same_graphs(structured, other, "other")
