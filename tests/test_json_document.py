"""The JSON arm's input (experiment 4): a graph as one JSON document, read token by token."""

from __future__ import annotations

import json

import pytest

from mcgnn.graphs import json_document, tensors
from mcgnn.graphs.assemble import System1Graph
from mcgnn.graphs.schema import Node
from mcgnn.graphs.tensors import build


def _graph() -> System1Graph:
    """kill sheep → sheep (targets); the screen shows the sheep; attack controls the action."""
    return System1Graph(
        nodes=[Node("n1", "subgoal", "kill sheep"), Node("n2", "object", "sheep"),
               Node("c1", "command", "attack")],
        edges=[(0, 1, "targets")],
        vision=[(1, "shows")],
        action=[(1, "readout"), (2, "controls")],
    )  # fmt: skip


def test_the_document_lists_every_transition_as_a_triple():
    triples = json.loads(json_document.document(_graph()))
    assert triples == [
        ["subgoal: kill sheep", "targets", "object: sheep"],
        ["screen", "shows", "object: sheep"],
        ["object: sheep", "readout", "action"],
        ["command: attack", "controls", "action"],
    ]


def _split(text: str) -> list[str]:
    """A stand-in tokenizer: one token per character (no download in tests)."""
    return list(text)


def test_each_token_is_one_node_in_document_order_with_no_edges():
    tokens = json_document.token_graph(_graph(), _split)
    text = json_document.document(_graph())
    assert [n.text for n in tokens.nodes] == list(text)
    assert [n.type for n in tokens.nodes] == list(text)  # a token's type is itself
    assert (tokens.edges, tokens.vision, tokens.action, tokens.slots) == ([], [], [], [])


def test_an_empty_graph_has_no_document_and_a_long_one_is_cut():
    assert json_document.token_graph(System1Graph([]), _split).nodes == []
    long = json_document.token_graph(_graph(), lambda text: ["x"] * 5000)
    assert len(long.nodes) == json_document.MAX_TOKENS


def _row() -> dict:
    belief = {
        "nodes": [
            {"id": "n1", "type": "subgoal", "text": "kill"},
            {"id": "n2", "type": "object", "text": "sheep"},
        ],
        "edges": [
            {"from": "n1", "to": "n2", "type": "targets"},
            {"from": "vision", "to": "n2", "type": "shows"},
        ],
        "problems": [],
    }
    written = {
        "nodes": [{"id": "c1", "type": "command", "text": "attack"}],
        "edges": [{"from": "n1", "to": "c1", "type": "calls_for"}],
        "problems": [],
    }
    return {"clip_id": "a", "step": 0, "belief": belief, "written": written,
            "belief_valid": True, "slots": []}  # fmt: skip


def test_a_json_view_packs_the_document_tokens_as_the_ticks_nodes(monkeypatch):
    monkeypatch.setattr(tensors, "tokens", lambda text: text.split(" "))
    full = build([_row()], "full")
    doc = build([_row()], "full_json")
    x, texts = doc.tick(0), doc.texts
    words = [texts[i] for i in x["node_text"]]
    # The document of the full view's assembled graph, split by the stand-in tokenizer.
    assert " ".join(words).startswith('[["subgoal: kill", "targets", "object: sheep"]')
    assert '["command: attack", "controls", "action"]]' in " ".join(words)
    assert x["node_kind"].tolist() == [0] * len(words)
    assert len(x["edges"]) == len(x["vision"]) == len(x["action"]) == 0
    assert doc.view == "full_json"
    assert len(full.tick(0)["node_text"]) == 3  # the graph view itself is unchanged
    commands = build([_row()], "commands_json")
    assert " ".join(commands.texts[i] for i in commands.tick(0)["node_text"]) == (
        '[["screen", "shows", "command: attack"], ["command: attack", "controls", "action"]]'
    )


@pytest.mark.slow
def test_the_real_tokenizer_round_trips_and_gives_one_vector_per_token():
    """Downloads Qwen3-Embedding-0.6B (about 1.2 GB) and reads its embedding table."""
    from mcgnn import text_embedding

    doc = json_document.document(_graph())
    pieces = text_embedding.tokens(doc)
    tokenizer = text_embedding._tokenizer()
    assert tokenizer.convert_tokens_to_string(pieces) == doc
    vectors = text_embedding.token_vectors(pieces)
    assert vectors.shape == (len(pieces), text_embedding.DIM)
    repeated = [i for i, p in enumerate(pieces) if pieces.index(p) != i]
    for i in repeated:  # one token, one vector
        assert (vectors[i] == vectors[pieces.index(pieces[i])]).all()


def test_two_nodes_with_one_label_are_numbered_so_the_document_tells_them_apart():
    """Two "click" heads, each with its own direction (user, 2026-11-03)."""
    graph = System1Graph(
        nodes=[Node("c1", "command", "click"), Node("d1", "direction", "left"),
               Node("c2", "command", "click"), Node("d2", "direction", "right")],
        edges=[(1, 0, "direction_of"), (3, 2, "direction_of")],
        action=[(0, "controls"), (2, "controls")],
    )  # fmt: skip
    assert json_document.node_names(graph) == [
        "command: click #1", "direction: left", "command: click #2", "direction: right",
    ]  # fmt: skip
    triples = json.loads(json_document.document(graph))
    assert ["direction: left", "direction_of", "command: click #1"] in triples
    assert ["direction: right", "direction_of", "command: click #2"] in triples
