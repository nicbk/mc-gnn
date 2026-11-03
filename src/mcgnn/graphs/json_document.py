"""A step's graph written as one JSON document, read by System 1 token by token (experiment 4).

The proposal's experiment 4 (features/proposal-experiments/index.md; user,
2026-11-03): every transition of the graph (source node, edge, target node)
goes into one JSON document, and a plain transformer reads the document's
tokens instead of the graph's nodes. The patches still reach the action node
directly, as in experiment 2.

**The document** (``document``): a JSON list with one ``[source, edge,
target]`` triple per edge of the assembled graph (``assemble.System1Graph``):

- Qwen's edges among its own nodes, in the order the graph holds them;
- the screen's edges, written from ``"screen"``;
- the edges into the action node, written to ``"action"`` (command heads'
  ``controls``, Qwen's own action edges, and the ``readout`` fallback). Every
  node has one, so every node appears in the document at least once.

A node is written as ``"<type>: <text>"`` ("subgoal: find bat"), so the
document carries the same words as the node features the other arms read.
Where two nodes share a label, each is numbered ("command: click #2";
``node_names``, user, 2026-11-03), so the document still tells them apart, as
the other arms' separate nodes do.
Slot links are not written: experiment 2's plain transformer does not read
them either.

**The tokens** (``token_graph``): the document is split with the text
encoder's own tokenizer (``text_embedding.tokens``), and each token becomes
one node of a graph with no edges. A token's vector is its row of the
encoder's input embeddings (``text_embedding.token_vectors``), and its
position in the document is its order in the graph, which the JSON arm
reads (``qwen_fusion``, ``qwen_json``). A document longer than
``MAX_TOKENS`` is cut there.

Agent's choices (2026-11-03), awaiting the user's review:

- triples rather than objects with keys (``{"from": …, "edge": …, "to": …}``):
  the same content in 61% of the tokens (259 against 422 on average over
  the training ticks, ``scripts/json_lengths.py``);
- the node label ``"<type>: <text>"``, and ``"screen"`` and ``"action"`` for
  the two node kinds System 1 adds;
- the tokens' input embeddings (no context) rather than the encoder's
  contextual outputs, which would have to be computed for every tick;
- a token's type vector is its own token's vector (a token has no type of its
  own), and every token is of the "belief" kind.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import TYPE_CHECKING

from mcgnn.graphs.assemble import System1Graph
from mcgnn.graphs.schema import Node

if TYPE_CHECKING:
    from collections.abc import Callable

SCREEN = "screen"  # the patches, as a document names them
ACTION = "action"  # the action node
# Positions the JSON arm has embeddings for. Over stage 3's 66,361 training ticks with a
# graph, the full view's documents are 259 tokens on average, 528 at the 99th percentile
# and 989 at most (scripts/json_lengths.py, 2026-11-03): no training document is cut, and
# an evaluation document would have to be twice the longest seen in training.
MAX_TOKENS = 2048


def label(node: Node) -> str:
    """How the document names a node: ``"<type>: <text>"``."""
    return f"{node.type}: {node.text}"


def node_names(graph: System1Graph) -> list[str]:
    """Each node's name in the document: its label, numbered where two nodes share it.

    A document names nodes only by their labels, so two nodes with one label
    (two "command: click" heads, each with its own direction) would read as
    one: 7.0% of training ticks have such a pair (2026-11-03). Every node of
    a repeated label is numbered in the graph's order ("command: click #1",
    "command: click #2"); a label seen once is written as it is.
    """
    labels = [label(n) for n in graph.nodes]
    counts = Counter(labels)
    seen: Counter[str] = Counter()
    out = []
    for text in labels:
        if counts[text] > 1:
            seen[text] += 1
            text = f"{text} #{seen[text]}"
        out.append(text)
    return out


def document(graph: System1Graph) -> str:
    """The graph as a JSON list of ``[source, edge, target]`` triples (module docstring)."""
    names = node_names(graph)
    triples = [[names[a], t, names[b]] for a, b, t in graph.edges]
    triples += [[SCREEN, t, names[n]] for n, t in graph.vision]
    triples += [[names[n], t, ACTION] for n, t in graph.action]
    return json.dumps(triples, ensure_ascii=False)


def token_graph(graph: System1Graph, tokenize: Callable[[str], list[str]]) -> System1Graph:
    """The document's tokens as a graph's nodes, in order, with no edges (module docstring).

    ``tokenize``: text → the tokenizer's token strings (``text_embedding.tokens``),
    each the name of one token in the encoder's vocabulary.
    """
    if not graph.nodes:
        return System1Graph([])  # no graph (the empty tick): no document either
    pieces = tokenize(document(graph))[:MAX_TOKENS]
    return System1Graph([Node(f"t{i}", piece, piece) for i, piece in enumerate(pieces)])
