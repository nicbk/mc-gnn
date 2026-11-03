"""Experiment 6's fabric (``mcgnn.fabrics.temporal``): known answers for what reaches the action.

Each test checks one decided property (features/proposal-experiments/index.md,
"Experiment 6") in a way that fails if the property is broken:

- vision reaches the action only through Qwen's graph (no skip, no summary start);
- unrouted patches feed the task node, and a graph with no task node gets the backup;
- step ``t`` reads step ``t - 5``'s final states, so a change at step 0 reaches steps
  5, 10 and 15 and no other step, and never an earlier one;
- "the same node" pairs by kind, type and text, within a window only;
- windows batched together equal each alone; the whole policy's count matches the
  other experiments'; every parameter is used.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mcgnn.fabrics.temporal import LAG, TemporalGraphFabric, temporal_pairs
from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate
from mcgnn.graphs.tensors import build
from mcgnn.qwen_fusion import QwenGraph, to_device
from mcgnn.text_embedding import DIM

D, HEADS, S = 32, 4, 16


def _vector(text: str) -> np.ndarray:
    seed = int.from_bytes(text.encode()[:8].ljust(8, b"_"), "little")
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def _row(
    step: int, vision: bool = True, task: bool = True, obj: str = "sheep", seen: str = "n3",
    twins: bool = False,
) -> dict:  # fmt: skip
    """A task, a subgoal and an object, and an attack command the subgoal calls for.

    ``vision``: Qwen links vision to node ``seen`` (the object by default). ``twins``: a
    second object of the same label, which the task also targets (two edges into it).
    """
    nodes = [{"id": "n2", "type": "subgoal", "text": "attack"},
             {"id": "n3", "type": "object", "text": obj, "slot": "A"}]  # fmt: skip
    edges = [{"from": "n2", "to": "n3", "type": "targets"}]
    if task:
        nodes.append({"id": "n1", "type": "task", "text": "kill sheep"})
        edges.append({"from": "n1", "to": "n2", "type": "has_part"})
    if twins:
        nodes.append({"id": "n4", "type": "object", "text": obj})
        edges += [{"from": "n2", "to": "n4", "type": "targets"},
                  {"from": "n1", "to": "n4", "type": "targets"}]  # fmt: skip
    if vision:
        edges.append({"from": "vision", "to": seen, "type": "shows"})
    written = {"nodes": [{"id": "c1", "type": "command", "text": "attack"}],
               "edges": [{"from": "n2", "to": "c1", "type": "calls_for"}],
               "problems": []}  # fmt: skip
    return {"clip_id": "a", "step": step, "belief_valid": True, "slots": [["A", 230, 339, 20]],
            "belief": {"nodes": nodes, "edges": edges, "problems": []},
            "written": written}  # fmt: skip


def _inputs(rows: list[dict], ticks: np.ndarray, seed: int = 0):
    """``(patches, cls, graph)`` for ``ticks`` ``(B, S)`` of a table of ``rows``."""
    table = build(rows, "full")
    texts = torch.from_numpy(np.stack([_vector(t) for t in table.texts]))
    batch = collate(table, ticks)
    gen = torch.Generator().manual_seed(seed)
    batch.task_text = torch.randn(batch.n_graphs, DIM, generator=gen).numpy()
    graph = to_device(batch, texts)
    patches = torch.randn(batch.n_graphs, PATCHES, D, generator=gen)
    cls = torch.randn(batch.n_graphs, D, generator=gen)
    return patches, cls, graph


def _fabric(layers: int = 4, width: int = 16) -> TemporalGraphFabric:
    torch.manual_seed(0)
    return TemporalGraphFabric(D, HEADS, layers, width, 0.0).eval()


def _window() -> np.ndarray:
    """One window of 16 steps holding Qwen's ticks 0, 5, 10 and 15 (table rows 0-3)."""
    return (np.arange(S) // LAG)[None]


FOUR_GRAPHS = [_row(0), _row(5), _row(10), _row(15)]


def _changed(a: torch.Tensor, b: torch.Tensor) -> list[int]:
    """The steps whose output differs."""
    return [i for i in range(len(a)) if not torch.allclose(a[i], b[i], atol=1e-6)]


def test_one_vector_per_step_with_and_without_a_graph():
    patches, cls, graph = _inputs(FOUR_GRAPHS, np.array([[0, 0, -1, -1, -1, 1, 1, 1]]))
    out = _fabric()(patches, cls, graph, 8)
    assert out.shape == (8, D)
    assert torch.isfinite(out).all()


def test_a_change_at_step_0_reaches_steps_5_10_15_and_no_other():
    """Option B (user, 2026-11-03): step t reads step t - 5's final states, nothing else."""
    fabric = _fabric()
    patches, cls, graph = _inputs(FOUR_GRAPHS, _window())
    with torch.no_grad():
        base = fabric(patches, cls, graph, S)
        moved = patches.clone()
        moved[0] += 1.0
        assert _changed(base, fabric(moved, cls, graph, S)) == [0, 5, 10, 15]
        later = patches.clone()
        later[15] += 1.0  # the last step changes nothing before it
        assert _changed(base, fabric(later, cls, graph, S)) == [15]


def test_vision_has_no_route_to_the_action_but_through_the_graph():
    """No patch → action edge and no summary start: with Qwen's one node cut off from the
    action, neither the patches nor the CLS change the action (a hand-made graph: the
    assembled ones always give every node a path, by the readout fallback)."""
    word = torch.from_numpy(_vector("shows"))

    def graph(to_action: bool) -> QwenGraph:
        qa = torch.tensor([[0], [0]]) if to_action else torch.zeros(2, 0, dtype=torch.long)
        return QwenGraph(
            text=word[None], type=word[None], kind=torch.zeros(1, dtype=torch.long),
            graph=torch.zeros(1, dtype=torch.long), qq_index=torch.zeros(2, 0, dtype=torch.long),
            qq_type=torch.zeros(0, DIM), vision_node=torch.tensor([0]), vision_type=word[None],
            slot_index=torch.zeros(2, 0, dtype=torch.long), qa_index=qa,
            qa_type=word[None][: qa.shape[1]], text_id=torch.tensor([0]),
            type_id=torch.tensor([1]), is_task=torch.tensor([True]), task_text=None,
        )  # fmt: skip

    fabric = _fabric()
    gen = torch.Generator().manual_seed(5)
    patches, cls = torch.randn(1, PATCHES, D, generator=gen), torch.randn(1, D, generator=gen)
    with torch.no_grad():
        for to_action in (False, True):
            g = graph(to_action)
            base = fabric(patches, cls, g, 1)
            new_patches = fabric(patches + 1.0, cls, g, 1)
            new_cls = fabric(patches, cls + 1.0, g, 1)
            reaches = not torch.allclose(base, new_patches)
            assert reaches == to_action
            assert (not torch.allclose(base, new_cls)) == to_action


def test_unrouted_patches_feed_the_task_node_and_slot_patches_their_object():
    """A graph with no vision link (user, 2026-11-03): the patches outside the slot feed the
    task node; the patches under it feed only the slot's object."""
    fabric = _fabric()
    _, _, graph = _inputs([_row(0, vision=False)], np.zeros((1, 1), dtype=np.int64))
    edges, _ = fabric._edges(graph, 1, PATCHES, torch.zeros(0, dtype=torch.long),
                             torch.zeros(0, dtype=torch.long))  # fmt: skip
    slot_patches = set(graph.slot_index[0].tolist())
    task = int(torch.nonzero(graph.is_task))
    fallback = edges[("source", "fallback", "qwen")]
    assert set(fallback[1].tolist()) == {task}
    fed = set(fallback[0].tolist())
    assert PATCHES in fed  # the CLS (source PATCHES of a one-step group)
    assert fed == (set(range(PATCHES)) - slot_patches) | {PATCHES}
    assert edges[("source", "shows", "qwen")].shape[1] == 0
    # With a vision link every patch has a path: no fallback at all.
    _, _, linked = _inputs([_row(0)], np.zeros((1, 1), dtype=np.int64))
    edges, _ = fabric._edges(linked, 1, PATCHES, torch.zeros(0, dtype=torch.long),
                             torch.zeros(0, dtype=torch.long))  # fmt: skip
    assert edges[("source", "fallback", "qwen")].shape[1] == 0


def test_a_step_without_a_task_node_gets_the_backup_and_needs_the_task_sentence():
    fabric = _fabric()
    patches, cls, graph = _inputs([_row(0, task=False)], np.array([[0, -1]]))
    with torch.no_grad():
        base = fabric(patches, cls, graph, 2)
        other = graph.task_text.clone()
        other[1] += 1.0  # the empty step's task sentence
        graph.task_text = other
        assert _changed(base, fabric(patches, cls, graph, 2)) == [1]
        moved = patches.clone()
        moved[1] += 1.0  # the empty step's patches reach its action through the backup
        assert _changed(base, fabric(moved, cls, graph, 2)) == [1]
    graph.task_text = None
    with pytest.raises(ValueError, match="task sentence"):
        fabric(patches, cls, graph, 2)


def test_the_same_node_pairs_by_kind_type_and_text_within_a_window():
    rows = [_row(0), _row(5, obj="zombie")]
    _, _, graph = _inputs(rows, np.array([[0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 0]]))
    pairs = temporal_pairs(graph, 6)
    # Window 0: step 5 (tick 1) pairs with step 0 (tick 0) on every node but the object.
    source, target = pairs
    assert set(graph.graph[target].tolist()) == {5, 11}
    assert set(graph.graph[source].tolist()) == {0, 6}
    for s, t in pairs.T.tolist():
        assert graph.text_id[s] == graph.text_id[t]
        assert graph.type_id[s] == graph.type_id[t]
        assert graph.kind[s] == graph.kind[t]
        assert graph.graph[t] - graph.graph[s] == LAG
    texts = build(rows, "full").texts
    paired = sorted(texts[int(graph.text_id[t])] for t in target[graph.graph[target] == 5])
    assert paired == ["attack", "attack", "kill sheep"]  # subgoal, command, task; no object


def test_windows_batched_together_equal_each_alone():
    fabric = _fabric()
    ticks = np.stack([np.arange(S) // LAG, (np.arange(S) // LAG)[::-1]])
    patches, cls, graph = _inputs(FOUR_GRAPHS, ticks)
    with torch.no_grad():
        both = fabric(patches, cls, graph, S)
        for w in range(2):
            alone = fabric(patches[w * S : (w + 1) * S], cls[w * S : (w + 1) * S],
                           graph.graphs(w * S, (w + 1) * S), S)  # fmt: skip
            assert torch.allclose(both[w * S : (w + 1) * S], alone, atol=1e-5)


def test_a_patch_four_hops_out_reaches_the_action_with_four_rounds_only():
    """The depth within one graph is arm B's (2026-10-15). Qwen links vision to the task:
    patch → task → subgoal → command → action is 4 hops. (The patches under the object's
    slot reach it in 2, by the object's readout edge, so they are held fixed.)"""
    patches, cls, graph = _inputs([_row(0, seen="n1")], np.zeros((1, 1), dtype=np.int64))
    free = torch.ones(PATCHES, dtype=torch.bool)
    free[graph.slot_index[0]] = False
    moved = patches.clone()
    moved[0, free] += 1.0
    for layers, reaches in ((3, False), (4, True)):
        fabric = _fabric(layers)
        with torch.no_grad():
            changed = not torch.allclose(fabric(patches, cls, graph, 1),
                                         fabric(moved, cls, graph, 1))  # fmt: skip
        assert changed == reaches, layers


def test_every_parameter_is_used_but_the_single_past_actions_attention():
    """No parameter wasted (user, 2026-11-03), with one exception that is structural.

    One batch with every relation (vision links, slots, the fallback, the backup, a label
    matched twice in the previous graph) gives every parameter a gradient except the query
    and key of ``past_action → action``: each action has exactly one past action, and a
    softmax over one edge is always 1. (The same holds for ``past_qwen → qwen`` wherever a
    label occurs once.) Raised with the user, 2026-11-03; not changed.
    """
    rows = [_row(0, twins=True), _row(5, vision=False, twins=True), _row(10, twins=True),
            _row(15, twins=True)]  # fmt: skip
    ticks = np.array([[0] * 5 + [1] * 5 + [2, 2, -1, 2, 2] + [3]])
    fabric = TemporalGraphFabric(D, HEADS, 4, 16, 0.0).train()
    patches, cls, graph = _inputs(rows, ticks)
    out = fabric(patches, cls, graph, S)
    (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(1))).sum().backward()
    unused = {n for n, p in fabric.named_parameters() if p.grad is None or not p.grad.any()}
    single = {f"convs.{r}.convs.<past_action___then___action>.lin_{q}.{w}"
              for r in range(4) for q in ("query", "key") for w in ("weight", "bias")}  # fmt: skip
    assert unused == single


def test_the_whole_policy_has_the_other_experiments_count():
    """Parameter-matched (user, 2026-11-03): the base transformer's parameters move into the
    fabric, so the policy matches experiment 2's and 5's within 0.1%."""
    from mcgnn.policy import Policy, PolicyConfig

    def count(arm: str) -> int:
        cfg = PolicyConfig(n_tasks=1, fusion=arm, graph_layers=4, cls_token=True)
        with torch.device("meta"):
            policy = Policy(cfg)
        return sum(p.numel() for p in policy.parameters()), policy

    six, policy = count("tconv_temporal")
    two, _ = count("gps_graph")
    assert policy.router is None
    assert abs(six - two) / two < 0.001
    assert abs(six - 60_500_038) / 60_500_038 < 0.001  # experiment 2's recorded count


def test_the_policy_runs_experiment_6_end_to_end():
    from mcgnn.policy import Policy, PolicyConfig

    cfg = PolicyConfig(n_tasks=1, feature_dim=8, d_model=D, heads=HEADS, temporal_layers=1,
                       fusion="tconv_temporal", graph_layers=2, cls_token=True)  # fmt: skip
    torch.manual_seed(0)
    policy = Policy(cfg).eval()
    _, _, graph = _inputs(FOUR_GRAPHS, _window())
    features = torch.randn(1, S, 1 + PATCHES, 8)
    with torch.no_grad():
        buttons, camera = policy(features, torch.zeros(1, dtype=torch.long), graph=graph)
    assert buttons.shape[:2] == (1, S)
    assert torch.isfinite(buttons).all()
    assert torch.isfinite(camera).all()
