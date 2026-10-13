"""The task graph's schema: node types, edge types, and parsing of System 2's answers.

E5 (features/system2-graph/e5-design.md). Every System 2 tick produces one
graph of short text nodes (a word or a very short phrase each) joined by
typed edges, so that the structure itself says how information flows from
the task down to the next action.

**Every edge points along that flow** (user, 2026-10-13): task → subgoal →
object → command, with describing nodes pointing into what they describe
(property, location, event → object; direction, manner → command). In the
graph arms messages follow the edges, so this is the direction information
moves toward the action head. Cycles are allowed (Qwen may judge feedback
useful); self-loops are not.

**Belief nodes** are written by Qwen from the frames up to now and its
memory (causal):

| Type | Holds | Example |
|---|---|---|
| ``task`` | a piece of the overall goal | "obtain", "wool" |
| ``subgoal`` | a step of the task; subgoals may have their own subgoals | "kill" |
| ``object`` | a thing in the world or a menu, optionally boxed or on a numbered slot | "sheep" |
| ``property`` | a quality of an object, or a subgoal's status | "close", "hurt", "done" |
| ``location`` | where something is | "left", "behind", "out of view" |
| ``event`` | something that just happened | "left the view", "was hit" |
| ``concept`` | anything else that matters and fits no other type | "night", "low hunger" |

Node text is open: Qwen may name any mob, item, block or place, and System 1
embeds the text with the frozen text embedder (no fixed node vocabulary).
Only the types are fixed. Relations outside the typed set use ``relates``
with a short free-text ``label`` (user, 2026-10-13), embedded the same way.

**Command nodes** say what to do over the next second, from a fixed
vocabulary (``mcgnn.graphs.commands``): a ``command`` head ("turn camera",
"walk", "attack") with ``direction`` ("left") and ``manner`` ("fast")
arguments. In training Qwen writes them from the next second's footage; at
evaluation it chooses them. Either way Qwen links its beliefs into them
(``LINK_EDGES``; the command call of a tick, ``mcgnn.graphs.prompts``).

Node features are the frozen text embedding of the node's text; the node's
type and the edge types are separate learned embeddings in System 1.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

BELIEF_TYPES = ("task", "subgoal", "object", "property", "location", "event", "concept")
COMMAND_TYPES = ("command", "direction", "manner")
NODE_TYPES = BELIEF_TYPES + COMMAND_TYPES

# Edges among belief nodes (Qwen's), "from" → "to", each along the flow toward the action.
BELIEF_EDGES = {
    "has_part": "a task piece or subgoal has this smaller piece or subgoal",
    "then": "this task piece or subgoal comes before that one",
    "needs": "a task piece or subgoal needs this object",
    "targets": "a subgoal acts on this object",
    "property_of": "a property describes this object or subgoal (e.g. a subgoal is done)",
    "location_of": "a location says where this object is",
    "event_of": "an event happened to this object",
    "relates": 'any other relation, named by the edge\'s "label" (a word or short phrase)',
}
LABELLED_EDGES = ("relates",)  # edge types that carry a free-text "label"

_GOALS = ("task", "subgoal")
_DESCRIBED = ("object", "subgoal", "task", "concept")
# Which node types each edge type may join, "from" → "to" (None: any type). This is
# where the flow task → subgoal → object → command is enforced, not only asked for
# (agent's table implementing the user's decision of 2026-10-13; awaiting review).
EDGE_ENDS: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...] | None]] = {
    "has_part": (_GOALS, _GOALS),
    "then": (_GOALS, _GOALS),
    "needs": (_GOALS, ("object",)),
    "targets": (_GOALS, ("object",)),
    "property_of": (("property",), _DESCRIBED),
    "location_of": (("location",), ("object", "concept")),
    "event_of": (("event",), ("object", "concept")),
    "relates": (None, None),
    "direction_of": (("direction",), ("command",)),
    "manner_of": (("manner",), ("command",)),
    "calls_for": (_GOALS, ("command",)),
    "guides": (("object",), ("command",)),
}
# Edges of command subgraphs: arguments into their head (from the vocabulary), and Qwen's
# links from its beliefs into a command head (``LINK_EDGES``).
COMMAND_EDGES = {
    "direction_of": "a direction argument of this command",
    "manner_of": "a manner argument of this command",
    "calls_for": "a subgoal or task piece calls for this command",
    "guides": "this object is what the command acts on",
}
LINK_EDGES = ("calls_for", "guides")
EDGE_TYPES = tuple(BELIEF_EDGES) + tuple(COMMAND_EDGES)
MAX_TEXT_WORDS = 4  # a node is a word or a very short phrase
MAX_NODES = 40  # per graph; a longer answer is cut, and flagged
COORD_SCALE = 1000.0  # Qwen's relative coordinates


@dataclass
class Node:
    """One node: its type, its text, and for objects an optional box or menu slot.

    ``box``: ``(x1, y1, x2, y2)`` pixels of the frame Qwen saw last; ``slot``:
    the number of a menu slot marked on that frame (Set-of-Mark).
    """

    id: str
    type: str
    text: str
    box: tuple[float, float, float, float] | None = None
    slot: int | None = None


@dataclass
class Graph:
    """A task graph: nodes in order, edges as ``(source id, target id, type)``.

    ``labels`` holds the free-text label of each ``LABELLED_EDGES`` edge,
    keyed by the edge. ``problems`` lists what was wrong in the answer it was
    parsed from (and dropped or cut); an empty list means it was taken
    exactly as written.
    """

    nodes: list[Node] = field(default_factory=list)
    edges: list[tuple[str, str, str]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    labels: dict[tuple[str, str, str], str] = field(default_factory=dict)

    def ids(self) -> set[str]:
        """The node ids."""
        return {n.id for n in self.nodes}

    def of_type(self, *types: str) -> list[Node]:
        """The nodes of the given types, in order."""
        return [n for n in self.nodes if n.type in types]

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready dict (the stored form, and what the second call is shown)."""
        nodes = []
        for n in self.nodes:
            row: dict[str, Any] = {"id": n.id, "type": n.type, "text": n.text}
            if n.box is not None:
                row["box"] = [round(v, 1) for v in n.box]
            if n.slot is not None:
                row["slot"] = n.slot
            nodes.append(row)
        return {
            "nodes": nodes,
            "edges": [
                {"from": a, "to": b, "type": t}
                | ({"label": self.labels[(a, b, t)]} if (a, b, t) in self.labels else {})
                for a, b, t in self.edges
            ],
            "problems": list(self.problems),
        }

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> Graph:
        """Inverse of ``to_json``."""
        nodes = [
            Node(
                str(n["id"]),
                str(n["type"]),
                str(n["text"]),
                tuple(n["box"]) if n.get("box") is not None else None,  # type: ignore[arg-type]
                n.get("slot"),
            )
            for n in obj["nodes"]
        ]
        edges = [(str(e["from"]), str(e["to"]), str(e["type"])) for e in obj["edges"]]
        labels = {
            (str(e["from"]), str(e["to"]), str(e["type"])): str(e["label"])
            for e in obj["edges"]
            if "label" in e
        }
        return cls(nodes, edges, list(obj.get("problems", [])), labels)

    def merged(self, other: Graph) -> Graph:
        """This graph plus ``other``'s nodes and edges (ids must not clash)."""
        clash = self.ids() & other.ids()
        if clash:
            raise ValueError(f"node ids in both graphs: {sorted(clash)}")
        return Graph(
            self.nodes + other.nodes,
            self.edges + other.edges,
            self.problems + other.problems,
            self.labels | other.labels,
        )


def first_json_object(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` (markdown fences and trailing text ignored)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def _box(value: Any, width: int, height: int) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("a box must be [x1, y1, x2, y2]")
    v = [min(max(float(x), 0.0), COORD_SCALE) for x in value]
    x1, x2 = sorted((v[0] / COORD_SCALE * width, v[2] / COORD_SCALE * width))
    y1, y2 = sorted((v[1] / COORD_SCALE * height, v[3] / COORD_SCALE * height))
    return x1, y1, x2, y2


def parse_nodes(
    raw: Any,
    allowed_types: tuple[str, ...],
    width: int,
    height: int,
    known_ids: set[str] | None = None,
) -> tuple[list[Node], list[str]]:
    """Validate a list of node dicts; return the nodes kept and the problems found.

    A node is dropped (with a problem noted) if its id is missing or repeated,
    its type is not in ``allowed_types``, or its text is empty. Text longer
    than ``MAX_TEXT_WORDS`` words is kept but flagged. A bad box or slot is
    dropped from the node, which is kept.
    """
    problems: list[str] = []
    nodes: list[Node] = []
    seen = set(known_ids or ())
    if not isinstance(raw, list):
        return [], ["nodes is not a list"]
    for item in raw:
        if not isinstance(item, dict):
            problems.append("a node is not an object")
            continue
        nid, ntype, text = item.get("id"), item.get("type"), item.get("text")
        if not isinstance(nid, str) or not nid or nid in seen:
            problems.append(f"node id missing or repeated: {nid!r}")
            continue
        if ntype not in allowed_types:
            problems.append(f"node {nid}: type {ntype!r} not allowed")
            continue
        if not isinstance(text, str) or not text.strip():
            problems.append(f"node {nid}: empty text")
            continue
        text = " ".join(text.split())
        if len(text.split()) > MAX_TEXT_WORDS:
            problems.append(f"node {nid}: text longer than {MAX_TEXT_WORDS} words")
        node = Node(nid, ntype, text)
        if item.get("bbox_2d") is not None:
            try:
                node.box = _box(item["bbox_2d"], width, height)
            except (TypeError, ValueError):
                problems.append(f"node {nid}: bad bbox_2d")
        if item.get("slot") is not None:
            if isinstance(item["slot"], int) and not isinstance(item["slot"], bool):
                node.slot = item["slot"]
            else:
                problems.append(f"node {nid}: bad slot")
        seen.add(nid)
        nodes.append(node)
    if len(nodes) > MAX_NODES:
        problems.append(f"{len(nodes)} nodes, cut to {MAX_NODES}")
        nodes = nodes[:MAX_NODES]
    return nodes, problems


def parse_edges(
    raw: Any, allowed_types: tuple[str, ...], node_types: dict[str, str]
) -> tuple[list[tuple[str, str, str]], list[str], dict[tuple[str, str, str], str]]:
    """Validate a list of edge dicts against the nodes; return edges kept, problems, labels.

    ``node_types`` maps every node id an edge may use to its type. An edge is
    dropped if an end is not a node, its type is not allowed, its ends'
    types do not fit ``EDGE_ENDS``, it is a self-loop, or it repeats an
    earlier edge. A ``LABELLED_EDGES`` edge also needs a "label" of at most
    ``MAX_TEXT_WORDS`` words; ``labels`` maps each kept one to it.
    """
    ids = set(node_types)
    problems: list[str] = []
    edges: list[tuple[str, str, str]] = []
    labels: dict[tuple[str, str, str], str] = {}
    if not isinstance(raw, list):
        return [], ["edges is not a list"], {}
    for item in raw:
        if not isinstance(item, dict):
            problems.append("an edge is not an object")
            continue
        edge = (item.get("from"), item.get("to"), item.get("type"))
        a, b, t = edge
        if a not in ids or b not in ids:
            problems.append(f"edge {a!r} -> {b!r}: unknown node")
        elif t not in allowed_types:
            problems.append(f"edge {a} -> {b}: type {t!r} not allowed")
        elif not _ends_fit(t, node_types[a], node_types[b]):
            problems.append(
                f"edge {a} -> {b} ({t}): does not join a {node_types[a]} to a {node_types[b]}"
            )
        elif a == b:
            problems.append(f"edge {a} -> {b}: self-loop")
        elif edge in edges:
            problems.append(f"edge {a} -> {b} ({t}) repeated")
        elif t in LABELLED_EDGES and not _short_text(item.get("label")):
            problems.append(
                f"edge {a} -> {b} ({t}): needs a label of at most {MAX_TEXT_WORDS} words"
            )
        else:
            edges.append((str(a), str(b), str(t)))
            if t in LABELLED_EDGES:
                labels[edges[-1]] = str(item["label"]).strip()
    return edges, problems, labels


def _ends_fit(edge_type: str, source: str, target: str) -> bool:
    """Whether an edge of ``edge_type`` may run from a ``source`` node to a ``target`` node."""
    sources, targets = EDGE_ENDS[edge_type]
    return (sources is None or source in sources) and (targets is None or target in targets)


def _short_text(value: Any) -> bool:
    """Whether ``value`` is a non-empty string of at most ``MAX_TEXT_WORDS`` words."""
    return isinstance(value, str) and 0 < len(value.split()) <= MAX_TEXT_WORDS
