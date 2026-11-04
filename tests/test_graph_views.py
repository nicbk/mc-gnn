"""The structure tests' graph views (``graphs.views``), as training and evaluation pack them."""

from __future__ import annotations

import numpy as np
import pytest

from mcgnn.graphs.schema import VISION, Graph, Node
from mcgnn.graphs.tensors import GraphTable, build
from mcgnn.graphs.views import GRAPH_VIEWS, view


def _row(clip: str = "a", step: int = 0) -> dict:
    """A tick whose beliefs link into two commands: turn camera (left, up, fast) and attack.

    Qwen wrote the turn's arguments manner first and "up" before "left", the
    order the "phrases" view must put back into the vocabulary's.
    """
    belief = {
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": "sheep", "slot": "A"}],
        "edges": [{"from": "n1", "to": "n2", "type": "targets"},
                  {"from": "vision", "to": "n2", "type": "shows"},
                  {"from": "n2", "to": "action", "type": "informs"}],
        "problems": [],
    }  # fmt: skip
    written = {
        "nodes": [{"id": "c1", "type": "command", "text": "turn camera"},
                  {"id": "c2", "type": "manner", "text": "fast"},
                  {"id": "c3", "type": "direction", "text": "up"},
                  {"id": "c4", "type": "direction", "text": "left"},
                  {"id": "c5", "type": "command", "text": "attack"}],
        "edges": [{"from": "c2", "to": "c1", "type": "manner_of"},
                  {"from": "c3", "to": "c1", "type": "direction_of"},
                  {"from": "c4", "to": "c1", "type": "direction_of"},
                  {"from": "n1", "to": "c5", "type": "calls_for"},
                  {"from": "n2", "to": "c1", "type": "guides"}],
        "problems": [],
    }  # fmt: skip
    return {"clip_id": clip, "step": step, "belief": belief, "written": written,
            "belief_valid": True, "slots": [["A", 230, 339, 20]]}  # fmt: skip


def _named(table: GraphTable, t: int = 0) -> dict:
    """Tick ``t`` with texts in place of indices."""
    x, texts = table.tick(t), table.texts
    return {
        "nodes": [texts[i] for i in x["node_text"]],
        "kinds": x["node_kind"].tolist(),
        "edges": [(int(a), int(b), texts[k]) for a, b, k in x["edges"]],
        "vision": [(int(n), texts[k]) for n, k in x["vision"]],
        "action": [(int(n), texts[k]) for n, k in x["action"]],
        "slots": x["slot_node"].tolist(),
    }


def test_full_view_is_the_graph_as_written():
    assert _named(build([_row()], "full")) == _named(build([_row()]))
    beliefs, commands = Graph([Node("n1", "task", "x")]), Graph([Node("c1", "command", "walk")])
    assert view(beliefs, commands, "full") == (beliefs, commands)


def test_commands_view_keeps_only_the_command_subgraph():
    g = _named(build([_row()], "commands"))
    assert g["nodes"] == ["turn camera", "fast", "up", "left", "attack"]
    assert g["kinds"] == [1] * 5  # all written by the command call
    # The argument edges stay; Qwen's links from beliefs (calls_for, guides) go with them.
    assert g["edges"] == [(1, 0, "manner_of"), (2, 0, "direction_of"), (3, 0, "direction_of")]
    # The screen reaches each head, not the arguments; heads reach the action as always,
    # and the arguments through their head (no readout fallback needed).
    assert g["vision"] == [(0, "shows"), (4, "shows")]
    assert g["action"] == [(0, "controls"), (4, "controls")]
    assert g["slots"] == []  # the slot letter was on a belief (the sheep)


def test_phrases_view_merges_each_head_with_its_arguments():
    g = _named(build([_row()], "phrases"))
    assert g["nodes"] == ["turn camera left up fast", "attack"]  # the vocabulary's order
    assert g["kinds"] == [1, 1]
    assert g["edges"] == []
    assert g["vision"] == [(0, "shows"), (1, "shows")]
    assert g["action"] == [(0, "controls"), (1, "controls")]


def test_a_screen_edge_qwen_drew_to_a_head_keeps_its_word():
    row = _row()
    row["written"]["edges"].append({"from": "vision", "to": "c5", "type": "guides"})
    assert _named(build([row], "commands"))["vision"] == [(0, "shows"), (4, "guides")]
    assert _named(build([row], "phrases"))["vision"] == [(0, "shows"), (1, "guides")]
    # As the full graph routes it (arm B).
    full = _named(build([row]))
    assert (full["nodes"].index("attack"), "guides") in full["vision"]


def test_a_word_outside_the_vocabulary_follows_in_qwens_order():
    commands = Graph(
        [Node("c1", "command", "walk"), Node("c2", "direction", "sideways"),
         Node("c3", "direction", "forward"), Node("c4", "manner", "quietly")],
        [("c2", "c1", "direction_of"), ("c3", "c1", "direction_of"),
         ("c4", "c1", "manner_of")],
    )  # fmt: skip
    _, out = view(Graph(), commands, "phrases")
    assert [n.text for n in out.nodes] == ["walk forward sideways quietly"]
    assert out.edges == [(VISION, "c1", "shows")]


def test_empty_and_invalid_ticks_give_empty_views():
    for name in GRAPH_VIEWS:
        beliefs, commands = view(Graph(), Graph(), name)
        assert beliefs.nodes == []
        assert commands.nodes == []
    with pytest.raises(ValueError, match="graph view"):
        view(Graph(), Graph(), "no_such_view")  # "beliefs" is a view since experiment 7


def test_the_table_keeps_its_view(tmp_path):
    table = build([_row()], "phrases")
    assert table.view == "phrases"
    table.save(tmp_path / "g.npz")
    assert GraphTable.load(tmp_path / "g.npz").view == "phrases"
    # A table saved before views existed holds the full graphs.
    with np.load(tmp_path / "g.npz") as z:
        old = {k: z[k] for k in z.files if k != "view"}
    np.savez_compressed(tmp_path / "old.npz", **old)
    assert GraphTable.load(tmp_path / "old.npz").view == "full"


def test_live_episodes_pack_their_graphs_in_the_trained_view():
    from mcgnn.evaluation.live_graphs import LiveGraphs

    live = LiveGraphs(lambda inputs: [], None, 5, None, view="commands")  # type: ignore[arg-type]
    live.start(0, "kill_entity:sheep", "kill_entity:sheep#0")
    episode = live.episodes[0]
    assert episode.view == "commands"
    episode.rows = [_row(episode.episode_id)]
    episode.table = build(episode.rows, episode.view)
    assert _named(episode.table) == _named(build([_row()], "commands"))


# ---------------------------------------------------------------------------------------------
# The proposal's views (features/proposal-experiments/index.md)
# ---------------------------------------------------------------------------------------------
def test_none_view_leaves_no_qwen_node():
    """Experiment 1: System 1 reads the patches only."""
    g = _named(build([_row()], "none"))
    assert g == {"nodes": [], "kinds": [], "edges": [], "vision": [], "action": [], "slots": []}


def test_full_phrases_view_merges_the_commands_and_keeps_the_beliefs():
    """Experiment 3: the full graph (as arm 2 reads it), each head merged with its arguments."""
    g = _named(build([_row()], "full_phrases"))
    assert g["nodes"] == ["kill", "sheep", "turn camera left up fast", "attack"]
    assert g["kinds"] == [0, 0, 1, 1]
    # Qwen's links from the beliefs into the heads stay; the argument edges are gone.
    assert g["edges"] == [(0, 1, "targets"), (0, 3, "calls_for"), (1, 2, "guides")]
    assert g["vision"] == [(1, "shows")]  # the beliefs' own screen edge, as in the full view
    assert g["action"] == [(1, "informs"), (2, "controls"), (3, "controls")]
    assert g["slots"] == [1]  # the sheep keeps its slot letter


def test_an_edge_to_an_argument_moves_to_its_head():
    commands = Graph(
        [Node("c1", "command", "turn camera"), Node("c2", "direction", "left"),
         Node("c3", "direction", "up")],
        [("c2", "c1", "direction_of"), ("n1", "c2", "guides"), ("n1", "c1", "guides")],
    )  # fmt: skip
    beliefs = Graph([Node("n1", "object", "sheep")])
    kept, merged = view(beliefs, commands, "full_phrases")
    assert kept == beliefs
    # "up" has no head: kept as written. n1's two edges into the turn become one.
    assert [n.text for n in merged.nodes] == ["turn camera left", "up"]
    assert merged.edges == [("n1", "c1", "guides")]


def test_json_views_start_from_their_base_view():
    """The JSON form is applied after assembly (graphs.json_document), not here."""
    row = _row()
    beliefs, commands = Graph.from_json(row["belief"]), Graph.from_json(row["written"])
    assert view(beliefs, commands, "full_json") == view(beliefs, commands, "full")
    assert view(beliefs, commands, "commands_json") == view(beliefs, commands, "commands")
