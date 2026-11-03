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


def test_an_empty_graph_has_no_document_and_a_long_one_is_cut_keeping_its_summary():
    assert json_document.token_graph(System1Graph([]), _split).nodes == []
    long = json_document.token_graph(_graph(), lambda text: ["x"] * 5000 + ["<|endoftext|>"])
    assert len(long.nodes) == json_document.MAX_TOKENS
    assert long.nodes[-1].text == "<|endoftext|>"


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


def _split_with_summary(text: str) -> list[str]:
    """A stand-in for ``text_embedding.document_tokens``: words, then the summary token."""
    return [*text.split(" "), "<|endoftext|>"]


def test_a_json_view_packs_the_document_tokens_as_the_ticks_nodes(monkeypatch):
    monkeypatch.setattr(tensors, "document_tokens", _split_with_summary)
    full = build([_row()], "full")
    doc = build([_row()], "full_json")
    x, texts = doc.tick(0), doc.texts
    words = [texts[i] for i in x["node_text"]]
    # The document of the full view's assembled graph, split by the stand-in tokenizer.
    assert " ".join(words).startswith('[["subgoal: kill", "targets", "object: sheep"]')
    assert '["command: attack", "controls", "action"]]' in " ".join(words)
    assert words[-1] == "<|endoftext|>"  # the summary token, last
    assert x["node_kind"].tolist() == [0] * len(words)
    assert len(x["edges"]) == len(x["vision"]) == len(x["action"]) == 0
    assert doc.view == "full_json"
    assert len(full.tick(0)["node_text"]) == 3  # the graph view itself is unchanged
    commands = build([_row()], "commands_json")
    assert " ".join(commands.texts[i] for i in commands.tick(0)["node_text"]) == (
        '[["screen", "shows", "command: attack"], ["command: attack", "controls", "action"]]'
        " <|endoftext|>"
    )


@pytest.mark.slow
def test_token_vectors_follow_the_recipe_and_the_summary_is_the_recipes_vector():
    """Downloads Qwen3-Embedding-0.6B (about 1.2 GB) and runs it on the CPU.

    The JSON arm's vectors are the recipe every other arm's are (user,
    2026-11-03), at every token: the summary token's is exactly the vector
    ``embed`` gives the whole document, every token's is unit length, and one
    token string gets different vectors in different documents (context).
    """
    import numpy as np

    from mcgnn import text_embedding

    doc = json_document.document(_graph())
    pieces = text_embedding.document_tokens(doc)
    assert pieces[-1] == "<|endoftext|>"
    tokenizer = text_embedding._tokenizer()
    assert tokenizer.convert_tokens_to_string(pieces[:-1]) == doc
    embedder = text_embedding.Embedder()
    short = json.dumps([["screen", "shows", "object: sheep"]])  # under the recipe's 64 tokens
    other = text_embedding.document_tokens(short)
    vectors, vectors_short = embedder.token_states([pieces, other])
    assert vectors.shape == (len(pieces), text_embedding.DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vectors_short[-1], embedder([short])[0], atol=1e-4)
    first_screen = pieces.index(next(p for p in pieces if "screen" in p))
    in_short = other.index(pieces[first_screen])
    assert not np.allclose(vectors[first_screen], vectors_short[in_short], atol=1e-3)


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


def test_every_node_row_gets_its_documents_vector_in_order(monkeypatch):
    """``json_vectors.write`` fills one row per node, tick by tick, in the table's order, and
    a batch reads a JSON node's vector by its row (``qwen_fusion.to_device``)."""
    import numpy as np
    import torch

    from mcgnn.graphs import json_vectors
    from mcgnn.graphs.batch import collate
    from mcgnn.qwen_fusion import to_device
    from mcgnn.text_embedding import DIM

    monkeypatch.setattr(tensors, "document_tokens", _split_with_summary)
    rows = [_row(), {**_row(), "step": 5}]
    rows[1]["written"] = {"nodes": [], "edges": [], "problems": []}  # a shorter document
    table = build(rows, "full_json")

    def states(documents):  # each token's vector: (its tick's length, its position)
        out = []
        for doc in documents:
            v = np.zeros((len(doc), DIM), dtype=np.float32)
            v[:, 0], v[:, 1] = len(doc), np.arange(len(doc))
            out.append(v)
        return out

    vectors = np.zeros((len(table.node_text), DIM), dtype=np.float16)
    json_vectors.write(table, states, vectors)
    sizes = np.diff(table.node_ptr).tolist()
    assert sizes[0] > sizes[1] > 0
    assert vectors[: sizes[0], 0].tolist() == [sizes[0]] * sizes[0]
    assert vectors[sizes[0] :, 1].tolist() == list(range(sizes[1]))
    graph = to_device(collate(table, np.array([1, 0])), torch.zeros((0, DIM)),
                      torch.from_numpy(vectors))  # fmt: skip
    assert graph.text[graph.graph == 0, 0].tolist() == [sizes[1]] * sizes[1]  # tick 1 first
    assert graph.text[graph.graph == 1, 1].tolist() == list(range(sizes[0]))
    assert not graph.type.any()  # a JSON token has no type
