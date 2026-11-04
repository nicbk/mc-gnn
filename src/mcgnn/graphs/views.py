"""Views of a tick's graph: which part of it System 1 reads (E5's and the proposal's ablations).

The user's tests of whether Qwen's graph structure, beyond its commands, is
useful to the policy (2026-10-15; features/system2-graph/e5-spec.md, "Graph
views"). A view rewrites a tick's belief graph and command subgraph before
System 1 assembles them (``tensors.build``), so training and evaluation,
which both pack their graphs with ``build``, read the same view.

- ``full``: the graphs as Qwen wrote them (arms A, B and C).
- ``commands`` (test 2): only the command subgraph: its heads, their direction
  and manner arguments, and the argument edges. Every belief node goes, and
  with it Qwen's links from beliefs into heads and all routing through
  beliefs. The screen reaches each head directly (an edge from ``VISION``):
  by the edges Qwen drew from the screen to it, with Qwen's words, else by
  one "shows" edge; heads reach the action as always (``assemble``:
  ``controls``).
- ``phrases`` (test 1; the proposal's 3a): one node per command head, whose
  text is the head with its arguments ("turn left fast"), and no argument
  nodes; the screen reaches each phrase directly and each phrase reaches the
  action.

The proposal's experiments (features/proposal-experiments/index.md; user,
2026-11-03) add:

- ``none`` (experiment 1): no Qwen node at all. System 1 reads only the
  patches, through its own fabric (``fabrics.patches.PatchFabric``).
- ``full_phrases`` (experiment 3): the full graph with each command head
  merged with its arguments, as ``phrases`` merges them, and the beliefs
  kept. Edges that touched an argument now touch its head
  (``_merge_arguments``).
- ``beliefs`` (experiment 7; user, 2026-11-04): the belief graph as Qwen wrote it,
  with no command at all: the command subgraph goes, and so do the few belief
  nodes Qwen itself typed as a command, direction or manner, with their edges.
  Assembly then gives any belief left without a path its ``readout`` edge.
  Qwen still answers the command call at evaluation (its beliefs are made as
  for every other arm); the view drops the answer.
- ``full_json`` and ``commands_json`` (experiments 4 and 4a): the ``full``
  and ``commands`` views, written out as one JSON document whose tokens
  System 1 reads (``graphs.json_document``; applied after assembly, in
  ``tensors.build``, because the document lists the screen and action
  edges that assembly adds).

Agent's choices (2026-10-15), awaiting the user's review:

- a head Qwen drew no screen edge to gets one of type "shows", the type
  Qwen's own edges from the screen take (``schema.BELIEF_EDGES``); a head it
  did keeps Qwen's edges and words ("guides", ...), as B reads them (about
  1% of training's heads; user, 2026-10-15);
- only heads get the screen's edge, not their arguments ("left", "fast"),
  which reach the action through their head;
- a phrase orders its arguments as the vocabulary does (directions in
  ``commands.DIRECTIONS`` order, then the manner), so the same command
  written in either order is the same text; a word outside the vocabulary
  follows, in Qwen's order;
- a head keeps its slot letter, if Qwen gave it one, in both views.
"""

from __future__ import annotations

from mcgnn.graphs.commands import DIRECTIONS, MANNERS
from mcgnn.graphs.schema import COMMAND_TYPES, VISION, Graph, Node

GRAPH_VIEWS = ("full", "commands", "phrases", "full_phrases", "none", "full_json", "commands_json",
               "beliefs")  # fmt: skip
# A JSON view is the graph of its base view, written as a document (graphs.json_document).
JSON_VIEWS = {"full_json": "full", "commands_json": "commands"}
SCREEN_EDGE = "shows"  # the type of the screen's edge to a head (module docstring)
_ARGUMENT_EDGES = ("direction_of", "manner_of")
_WORD_ORDER = {w: i for i, w in enumerate((*DIRECTIONS, *MANNERS))}


def view(beliefs: Graph, commands: Graph, name: str) -> tuple[Graph, Graph]:
    """The ``name`` view of a tick's belief graph and command subgraph (module docstring).

    Returns the belief graph and command subgraph ``assemble`` should read;
    ``full`` returns its inputs unchanged.
    """
    if name not in GRAPH_VIEWS:
        raise ValueError(f"graph view must be one of {GRAPH_VIEWS}, got {name!r}")
    name = JSON_VIEWS.get(name, name)  # a JSON view starts from its base view's graph
    if name == "full":
        return beliefs, commands
    if name == "none":
        return Graph(), Graph()
    if name == "full_phrases":
        return beliefs, _merge_arguments(commands)
    if name == "beliefs":
        return _without_commands(beliefs), Graph()
    heads = [n for n in commands.nodes if n.type == "command"]
    screen = []
    for head in heads:
        drawn = [(a, b, t) for a, b, t in commands.edges if a == VISION and b == head.id]
        screen += drawn or [(VISION, head.id, SCREEN_EDGE)]
    if name == "commands":
        ids = commands.ids()
        own = [(a, b, t) for a, b, t in commands.edges if a in ids and b in ids]
        return Graph(), Graph(list(commands.nodes), own + screen)
    return Graph(), Graph([_phrase(head, commands) for head in heads], screen)


def _phrase(head: Node, commands: Graph) -> Node:
    """The head as one node whose text carries its arguments, in the vocabulary's order."""
    texts = {n.id: n.text for n in commands.nodes}
    words = [texts[a] for a, b, t in commands.edges if b == head.id and t in _ARGUMENT_EDGES]
    words.sort(key=lambda w: _WORD_ORDER.get(w, len(_WORD_ORDER)))  # stable: unknowns keep order
    return Node(head.id, head.type, " ".join([head.text, *words]), head.box, head.slot)


def _without_commands(beliefs: Graph) -> Graph:
    """The belief graph without nodes typed as a command (or its arguments), nor their edges."""
    dropped = {n.id for n in beliefs.nodes if n.type in COMMAND_TYPES}
    nodes = [n for n in beliefs.nodes if n.id not in dropped]
    edges = [(a, b, t) for a, b, t in beliefs.edges if a not in dropped and b not in dropped]
    return Graph(nodes, edges)


def is_json(name: str) -> bool:
    """Whether the view is read as a JSON document (``graphs.json_document``)."""
    return name in JSON_VIEWS


def _merge_arguments(commands: Graph) -> Graph:
    """The command subgraph with each head and its arguments merged into one node.

    The merged node is ``_phrase``'s, the same as the ``phrases`` view's. The
    rest of the subgraph is kept:

    - an edge that touched an argument now touches the argument's head (a
      belief linked to "left" is linked to "turn camera left fast");
    - the argument edges themselves (``direction_of``, ``manner_of``) are
      gone, since what they said is now in the head's text;
    - an argument shared by two heads is in both phrases, and its edges go
      to both heads;
    - an argument with no head is kept as it was (nothing to merge it into);
    - a repeated edge is kept once, and an edge from a head to itself is
      dropped.
    """
    heads = [n for n in commands.nodes if n.type == "command"]
    head_ids = {h.id for h in heads}
    owners: dict[str, list[str]] = {}  # argument id -> the heads it is an argument of
    for a, b, t in commands.edges:
        if t in _ARGUMENT_EDGES and b in head_ids:
            owners.setdefault(a, []).append(b)
    edges: list[tuple[str, str, str]] = []
    for a, b, t in commands.edges:
        if t in _ARGUMENT_EDGES and a in owners:
            continue  # said by the phrase now
        for source in owners.get(a, [a]):
            for target in owners.get(b, [b]):
                edge = (source, target, t)
                if source != target and edge not in edges:
                    edges.append(edge)
    phrases = {h.id: _phrase(h, commands) for h in heads}
    nodes = [phrases.get(n.id, n) for n in commands.nodes if n.id not in owners]
    return Graph(nodes, edges)
