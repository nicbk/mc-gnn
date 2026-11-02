"""System 1's graph arrays (``graphs.tensors``) and batches (``graphs.batch``)."""

from __future__ import annotations

import numpy as np
import pytest

from mcgnn.graphs.assemble import PATCHES
from mcgnn.graphs.batch import collate, vision_edges
from mcgnn.graphs.tensors import GraphTable, build, step_ticks


def _row(clip: str, step: int, valid: bool = True, text: str = "sheep") -> dict:
    belief = {
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": text, "slot": "A"}],
        "edges": [{"from": "n1", "to": "n2", "type": "targets"},
                  {"from": "vision", "to": "n2", "type": "shows"}],
        "problems": [],
    } if valid else {"nodes": [], "edges": [], "problems": ["not one JSON object"]}  # fmt: skip
    written = {
        "nodes": [{"id": "c1", "type": "command", "text": "attack"}],
        "edges": [{"from": "n1", "to": "c1", "type": "calls_for"}] if valid else [],
        "problems": [],
    }
    return {"clip_id": clip, "step": step, "belief": belief, "written": written,
            "belief_valid": valid, "slots": [["A", 230, 339, 20]]}  # fmt: skip


def test_ticks_are_packed_by_clip_and_step_with_shared_texts(tmp_path):
    rows = [_row("b", 0), _row("a", 5, text="pig"), _row("a", 0)]
    table = build(rows)
    assert list(zip(table.clip_ids, table.steps.tolist(), strict=True)) == [
        ("a", 0), ("a", 5), ("b", 0)]  # fmt: skip
    tick = table.tick(1)  # a, step 5
    texts = [table.texts[i] for i in tick["node_text"]]
    assert texts == ["kill", "pig", "attack"]  # beliefs, then commands
    assert tick["node_kind"].tolist() == [0, 0, 1]
    assert [table.texts[i] for i in tick["node_type"]] == ["subgoal", "object", "command"]
    assert tick["edges"][:, :2].tolist() == [[0, 1], [0, 2]]
    assert tick["vision"][:, 0].tolist() == [1]
    assert [table.texts[i] for i in tick["action"][:, 1]] == ["readout", "controls"]
    assert tick["slot_node"].tolist() == [1]
    assert len(tick["slot_patches"][0]) >= 1
    assert table.texts.count("kill") == 1  # one entry per distinct string
    table.save(tmp_path / "g.npz")
    again = GraphTable.load(tmp_path / "g.npz")
    assert again.texts == table.texts
    assert np.array_equal(again.edges, table.edges)


def test_steps_hold_the_last_valid_graph():
    rows = [_row("a", 0, valid=False), _row("a", 5), _row("a", 10, valid=False), _row("a", 15)]
    table = build(rows)
    held = step_ticks(table, "a", 18, 5)
    assert held.tolist() == [-1] * 5 + [1] * 5 + [1] * 5 + [3] * 3
    raw = step_ticks(table, "a", 18, 5, hold_invalid=False)
    assert raw[10] == 2  # the invalid tick itself (an empty graph)
    with pytest.raises(ValueError, match="expected"):
        step_ticks(table, "a", 24, 5)  # the extraction has a tick the annotation lacks


def test_collate_numbers_nodes_across_graphs():
    table = build([_row("a", 0), _row("a", 5)])
    batch = collate(table, np.array([[0, -1], [1, 1]]))
    assert batch.n_graphs == 4
    assert batch.has_graph.tolist() == [True, False, True, True]
    assert batch.qwen_graph.tolist() == [0, 0, 0, 2, 2, 2, 3, 3, 3]
    assert batch.qq_index[:, :2].T.tolist() == [[0, 1], [0, 2]]
    assert batch.qq_index[:, 2:4].T.tolist() == [[3, 4], [3, 5]]  # graph 2's own nodes
    # Every patch of a graph reaches the node Qwen linked "vision" to.
    assert batch.vision_node.tolist() == [1, 4, 7]
    import torch

    index, which = vision_edges(
        torch.from_numpy(batch.vision_node), torch.from_numpy(batch.qwen_graph)
    )
    assert index.shape == (2, 3 * PATCHES)
    assert index[0, :PATCHES].tolist() == list(range(PATCHES))  # graph 0's patches
    assert set(index[1, :PATCHES].tolist()) == {1}
    assert index[0, PATCHES : 2 * PATCHES].tolist() == list(range(2 * PATCHES, 3 * PATCHES))
    assert which.tolist() == [0] * PATCHES + [1] * PATCHES + [2] * PATCHES
    assert (batch.slot_index[0] // PATCHES).tolist() == sorted(batch.slot_index[0] // PATCHES)
    assert set((batch.qa_index[1]).tolist()) == {0, 2, 3}  # no action edges for the empty step
