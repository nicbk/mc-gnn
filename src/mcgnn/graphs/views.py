"""Reduced views of a tick's graph: the commands alone (the structure ablations of E5).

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
- ``phrases`` (test 1): one node per command head, whose text is the head
  with its arguments ("turn left fast"), and no argument nodes; the screen
  reaches each phrase directly and each phrase reaches the action.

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
from mcgnn.graphs.schema import VISION, Graph, Node

GRAPH_VIEWS = ("full", "commands", "phrases")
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
    if name == "full":
        return beliefs, commands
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
