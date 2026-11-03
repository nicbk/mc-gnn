"""Experiment 6's command dropout (``mcgnn.graphs.command_drop``): known answers.

The rule (user, 2026-11-03): a dropped tick loses every command node (heads and their
arguments); each edge from a belief into a dropped command goes to the action instead,
with its own word; nothing else changes, and steps that are not dropped are untouched.
"""

from __future__ import annotations

import numpy as np
import torch

from mcgnn.graphs.batch import collate
from mcgnn.graphs.command_drop import COMMAND, drop_commands, dropped_steps
from mcgnn.graphs.tensors import build


def _row(step: int, shows_command: bool = False) -> dict:
    """Beliefs (task → subgoal → object, a location of the object, vision → the object or,
    with ``shows_command``, only → the command head) and a command: "turn camera" with the
    argument "right", called for by the subgoal and guided by the location."""
    belief = {
        "nodes": [{"id": "n1", "type": "task", "text": "kill sheep"},
                  {"id": "n2", "type": "subgoal", "text": "attack sheep"},
                  {"id": "n3", "type": "object", "text": "sheep"},
                  {"id": "n4", "type": "location", "text": "right side"}],
        "edges": [{"from": "n1", "to": "n2", "type": "has_part"},
                  {"from": "n2", "to": "n3", "type": "targets"},
                  {"from": "n4", "to": "n3", "type": "location_of"}]
        + ([] if shows_command else [{"from": "vision", "to": "n3", "type": "shows"}]),
        "problems": [],
    }  # fmt: skip
    written = {
        "nodes": [{"id": "c1", "type": "command", "text": "turn camera"},
                  {"id": "c2", "type": "direction", "text": "right"}],
        "edges": [{"from": "c2", "to": "c1", "type": "direction_of"},
                  {"from": "n2", "to": "c1", "type": "calls_for"},
                  {"from": "n4", "to": "c1", "type": "guides"}]
        + ([{"from": "vision", "to": "c1", "type": "shows"}] if shows_command else []),
        "problems": [],
    }  # fmt: skip
    return {"clip_id": "a", "step": step, "belief_valid": True, "slots": [], "belief": belief,
            "written": written}  # fmt: skip


def _named(batch, table, g: int) -> dict:
    """Graph ``g`` of ``batch`` in words: its nodes, Qwen's edges and the edges to the action."""
    nodes = np.flatnonzero(batch.qwen_graph == g)
    text = {int(i): table.texts[batch.qwen_text[i]] for i in nodes}
    qq_edges = zip(batch.qq_index.T, batch.qq_type, strict=True)
    qa_edges = zip(batch.qa_index.T, batch.qa_type, strict=True)
    qq = {(text[int(a)], table.texts[w], text[int(b)]) for (a, b), w in qq_edges if a in text}
    qa = {(text[int(a)], table.texts[w]) for (a, act), w in qa_edges if act == g}
    vision = {text[int(v)] for v in batch.vision_node if int(v) in text}
    kinds = {text[int(i)]: int(batch.qwen_kind[i]) for i in nodes}
    return {"nodes": set(text.values()), "qq": qq, "qa": qa, "vision": vision, "kinds": kinds}


def test_a_dropped_tick_loses_its_commands_and_its_beliefs_reach_the_action():
    table = build([_row(0)], "full")
    batch = collate(table, np.zeros((1, 1), dtype=np.int64))
    before = _named(batch, table, 0)
    assert ("turn camera", "controls") in before["qa"]  # the head reaches the action
    after = _named(drop_commands(batch, np.array([True])), table, 0)
    assert after["nodes"] == {"kill sheep", "attack sheep", "sheep", "right side"}
    assert COMMAND not in after["kinds"].values()
    # The subgoal called for the head and the location guided it: both now go to the action,
    # each with its own word; the argument "right" is gone with its head, not redirected.
    assert ("attack sheep", "calls_for") in after["qa"]
    assert ("right side", "guides") in after["qa"]
    assert not any(n == "right" for n, _ in after["qa"])
    assert after["qq"] == {e for e in before["qq"] if "turn camera" not in (e[0], e[2])}
    assert after["vision"] == before["vision"] == {"sheep"}
    # Every other edge to the action is kept (e.g. the object's readout).
    assert {e for e in before["qa"] if e[0] != "turn camera"} <= after["qa"]


def test_steps_not_dropped_are_untouched_and_dropped_steps_drop_alone():
    table = build([_row(0), _row(5)], "full")
    both = collate(table, np.array([[0, 1]]))
    kept = drop_commands(both, np.array([False, False]))
    for name in ("qwen_text", "qq_index", "qa_index", "qa_type", "vision_node", "qwen_is_task"):
        assert np.array_equal(getattr(kept, name), getattr(both, name)), name
    mixed = drop_commands(both, np.array([False, True]))
    assert _named(mixed, table, 0) == _named(both, table, 0)
    alone = drop_commands(collate(table, np.array([[1]])), np.array([True]))
    assert _named(mixed, table, 1)["qa"] == _named(alone, table, 0)["qa"]
    assert _named(mixed, table, 1)["nodes"] == _named(alone, table, 0)["nodes"]


def test_a_vision_link_to_a_dropped_command_goes_with_it_so_the_patches_fall_back():
    """Qwen linked vision only to the head: dropped, the step has no vision link, and the
    patches feed the task node (the fallback, user 2026-11-03)."""
    from mcgnn.fabrics.temporal import TemporalGraphFabric
    from mcgnn.graphs.assemble import PATCHES
    from mcgnn.qwen_fusion import to_device
    from mcgnn.text_embedding import DIM

    table = build([_row(0, shows_command=True)], "full")
    batch = drop_commands(collate(table, np.zeros((1, 1), dtype=np.int64)), np.array([True]))
    assert len(batch.vision_node) == 0
    graph = to_device(batch, torch.randn(len(table.texts), DIM))
    fabric = TemporalGraphFabric(16, 4, 1, 8, 0.0)
    none = torch.zeros(0, dtype=torch.long)
    edges, _ = fabric._edges(graph, 1, PATCHES, none, none)
    fallback = edges[("source", "fallback", "qwen")]
    assert fallback.shape[1] == PATCHES + 1  # every patch and the CLS → the task node
    assert set(fallback[1].tolist()) == {int(torch.nonzero(graph.is_task))}


def test_each_step_takes_its_ticks_draw():
    drop = np.array([[True, False, True], [False, True, False]])
    # Window 0 starts at step 3 (ticks of 5 steps): steps 3, 4 are tick 0, steps 5, 6 tick 1.
    steps = dropped_steps(np.array([3, 0]), 4, 5, drop)
    assert steps.tolist() == [True, True, False, False, False, False, False, False]


def test_the_trainer_gathers_dropped_ticks_without_their_commands(tmp_path):
    """``stages.train._gather`` applies the draws: a window whose ticks are all dropped has no
    command node; with no draws (validation, other arms) the commands are all there."""
    import mcgnn.stages.train as stage
    from mcgnn.graphs.batch import GraphBatch

    table = build([_row(0), _row(5)], "full")

    from types import SimpleNamespace

    data = SimpleNamespace(  # just what _gather reads for the graphs
        graph_table=table, graph_tick=[np.array([0] * 5 + [1] * 5)], clip_shard=np.array([0]),
        clip_start=np.array([0]), graph_task_text=None, cls=None, cls_scales=None,
        targets=None, instruction=None, features=[np.zeros((10, 1, 1), np.int8)],
        scales=[np.zeros((10, 1), np.float16)], buttons=[np.zeros((10, 4), np.int64)],
        camera=[np.zeros((10, 4), np.int64)], camera_deg=[np.zeros((10, 4, 2), np.float32)],
    )  # fmt: skip

    clips, starts = np.array([0]), np.array([0])
    kept = stage._gather(data, clips, starts, 10)["graph"]
    dropped = stage._gather(data, clips, starts, 10, None, None, np.ones((1, 3), bool))["graph"]
    assert isinstance(kept, GraphBatch)
    assert (kept.qwen_kind == COMMAND).sum() == 10 * 2  # head and argument, every step
    assert (dropped.qwen_kind == COMMAND).sum() == 0
