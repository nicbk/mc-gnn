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

**The schema is soft** (user, 2026-10-13). Node text is open: Qwen may name
any mob, item, block or place. The types above and the edge types below are
the defaults Qwen is asked to use whenever one fits, so graphs stay
consistent; where none fits, it may write its own short type (at most
``CUSTOM_TYPE_WORDS`` words) for a node or an edge. System 1 embeds node
text and type words alike with the frozen text embedder, so a custom type
("uses", "ingredient of") carries its meaning without a schema change.
Commands are the exception: they name the agent's controls, so their
vocabulary stays fixed.

**Command nodes** say what to do over the next second, from a fixed
vocabulary (``mcgnn.graphs.commands``): a ``command`` head ("turn camera",
"walk", "attack") with ``direction`` ("left") and ``manner`` ("fast")
arguments. In training Qwen writes them from the next second's footage; at
evaluation it chooses them. Either way Qwen links its beliefs into them
(``LINK_EDGES``; the command call of a tick, ``mcgnn.graphs.prompts``).

Node features are the frozen text embedding of the node's text; the node's
type and the edge types are separate learned embeddings in System 1.

**Routing to and from the controller** (user, 2026-10-13). System 1 adds the
DINOv3 patch nodes and an action node to every graph; Qwen is told of them
as two nodes it may link to, ``VISION`` and ``ACTION``. An edge from
``VISION`` to a node (``shows``) becomes an edge from every patch to that
node; an edge from a node to ``ACTION`` (``informs``) feeds the action
directly. Vision has no inputs and the action no outputs, so an edge into
``VISION`` or out of ``ACTION`` is reversed, whatever its type, and one
between the two is dropped (every patch already feeds the action). Command
heads are always linked to the action by code (``mcgnn.graphs.assemble``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

BELIEF_TYPES = ("task", "subgoal", "object", "property", "location", "event")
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
    "shows": "the screen shows this, so the controller should find or check it",
    "informs": "this should directly shape what the controller does",
}
# The controller's nodes, added by code (System 1): the screen's patches, seen by Qwen as
# one node, and the action. Reserved: Qwen's own nodes may not take these ids or types.
VISION, ACTION = "vision", "action"
CONTROLLER = (VISION, ACTION)
CUSTOM_TYPE_WORDS = 3  # a custom node or edge type: a word or two (three at most)

_GOALS = ("task", "subgoal")
_DESCRIBED = ("object", "subgoal", "task")
# The node types each default edge type is meant to join, "from" → "to" (None: any). An
# edge that fits only reversed is reversed (Qwen wrote it against the flow); one that fits
# neither way is kept as written, since its type word still carries its meaning (soft
# schema). Agent's table, after stage 1 (2026-10-13); awaiting review.
EDGE_ENDS: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...] | None]] = {
    "has_part": (_GOALS, _GOALS),
    "then": (_GOALS, _GOALS),
    "needs": (_GOALS, ("object",)),
    "targets": (_GOALS, ("object",)),
    "property_of": (("property",), _DESCRIBED),
    "location_of": (("location",), ("object",)),
    "event_of": (("event",), ("object",)),
    "shows": ((VISION,), BELIEF_TYPES),
    "informs": (BELIEF_TYPES, (ACTION,)),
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
    the letters of a slot lettered on the close-up (Set-of-Mark: the hotbar's
    A to I, or a menu's; ``mcgnn.graphs.slots``).
    """

    id: str
    type: str
    text: str
    box: tuple[float, float, float, float] | None = None
    slot: str | None = None


@dataclass
class Graph:
    """A task graph: nodes in order, edges as ``(source id, target id, type)``.

    ``problems`` lists what was wrong in the answer it was parsed from (and
    dropped, cut or reversed); an empty list means it was taken exactly as
    written.
    """

    nodes: list[Node] = field(default_factory=list)
    edges: list[tuple[str, str, str]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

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
            "edges": [{"from": a, "to": b, "type": t} for a, b, t in self.edges],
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
                str(n["slot"]) if n.get("slot") is not None else None,
            )
            for n in obj["nodes"]
        ]
        edges = [(str(e["from"]), str(e["to"]), str(e["type"])) for e in obj["edges"]]
        return cls(nodes, edges, list(obj.get("problems", [])))

    def merged(self, other: Graph) -> Graph:
        """This graph plus ``other``'s nodes and edges (ids must not clash)."""
        clash = self.ids() & other.ids()
        if clash:
            raise ValueError(f"node ids in both graphs: {sorted(clash)}")
        return Graph(
            self.nodes + other.nodes,
            self.edges + other.edges,
            self.problems + other.problems,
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
    custom: bool = False,
) -> tuple[list[Node], list[str]]:
    """Validate a list of node dicts; return the nodes kept and the problems found.

    A node is dropped (with a problem noted) if its id is missing or repeated,
    its type is not in ``allowed_types`` (with ``custom``, a short type of
    Qwen's own is kept instead), or its text is empty. Text longer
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
        if nid in CONTROLLER or ntype in CONTROLLER:
            problems.append(f"node {nid}: {VISION!r} and {ACTION!r} are the controller's")
            continue
        if ntype not in allowed_types:
            if not (custom and _custom_type(ntype)):
                problems.append(f"node {nid}: type {ntype!r} not allowed")
                continue
            ntype = " ".join(str(ntype).split())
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
            slot = item["slot"]
            if isinstance(slot, str) and slot.strip().isalpha() and len(slot.strip()) <= 2:
                node.slot = slot.strip().upper()
            else:
                problems.append(f"node {nid}: bad slot")
        seen.add(nid)
        nodes.append(node)
    if len(nodes) > MAX_NODES:
        problems.append(f"{len(nodes)} nodes, cut to {MAX_NODES}")
        nodes = nodes[:MAX_NODES]
    return nodes, problems


def controller_aliases(raw_nodes: Any, raw_edges: Any) -> tuple[Any, Any, list[str]]:
    """Read nodes Qwen declared as the controller's as the controller's nodes themselves.

    Told of the ``VISION`` and ``ACTION`` nodes, Qwen often lists them among
    its own nodes under ids of its own (stage 1, 2026-10-13: ``{"id": "n7",
    "type": "vision"}`` in most answers) and routes through those ids. Such a
    node (type or id ``VISION`` or ``ACTION``) is removed and its id in the
    edges replaced by the controller's, so the routing Qwen meant is kept.
    Returns the nodes and edges to parse, and a note per node taken.
    """
    if not isinstance(raw_nodes, list):
        return raw_nodes, raw_edges, []
    alias: dict[Any, str] = {}
    kept, notes = [], []
    for item in raw_nodes:
        if isinstance(item, dict):
            kind = next((c for c in CONTROLLER if c in (item.get("type"), item.get("id"))), None)
            if kind is not None:
                alias[item.get("id")] = kind
                notes.append(f"node {item.get('id')}: taken as the controller's {kind!r} node")
                continue
        kept.append(item)
    if isinstance(raw_edges, list) and alias:
        spelled = [_spelled_out(e) if isinstance(e, dict) else e for e in raw_edges]
        raw_edges = [
            {**e, **{k: alias.get(e[k], e[k]) for k in ("from", "to") if k in e}}
            if isinstance(e, dict)
            else e
            for e in spelled
        ]
    return kept, raw_edges, notes


def keep_shown_slots(graph: Graph, shown: set[str]) -> None:
    """Drop, from ``graph``'s nodes, any slot whose letters were not on the close-up.

    Qwen sees letters only on the close-up that follows its frames (the
    hotbar's, or an open menu's). A slot it names that was not shown points
    at no patches; the node is kept, without the slot, and a problem noted.
    """
    for node in graph.nodes:
        if node.slot is not None and node.slot not in shown:
            graph.problems.append(f"node {node.id}: slot {node.slot} not shown")
            node.slot = None


def parse_edges(
    raw: Any, allowed_types: tuple[str, ...], node_types: dict[str, str], custom: bool = False
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Validate a list of edge dicts against the nodes; return the edges kept and problems.

    ``node_types`` maps every node id an edge may use to its type. An edge is
    dropped if an end is not a node, it is a self-loop, it repeats an
    earlier edge, or its type is not in ``allowed_types`` (with ``custom``, a
    short type of Qwen's own is kept instead). An edge of a default type
    whose ends fit ``EDGE_ENDS`` only the other way round is reversed (and
    noted); one that fits neither way is kept with ``custom`` (its type word
    carries its meaning) and dropped without.
    """
    ids = set(node_types)
    problems: list[str] = []
    edges: list[tuple[str, str, str]] = []
    if not isinstance(raw, list):
        return [], ["edges is not a list"]
    for item in raw:
        if not isinstance(item, dict):
            problems.append("an edge is not an object")
            continue
        item = _spelled_out(item)
        a, b, t = item.get("from"), item.get("to"), item.get("type")
        if a not in ids or b not in ids:
            problems.append(f"edge {a!r} -> {b!r}: unknown node")
            continue
        if a == b:
            problems.append(f"edge {a} -> {b}: self-loop")
            continue
        if {a, b} == set(CONTROLLER):
            problems.append(f"edge {a} -> {b}: every patch already feeds the action")
            continue
        if b == VISION or a == ACTION:  # vision has no inputs, the action no outputs
            problems.append(f"edge {a} -> {b}: reversed: from {VISION!r}, into {ACTION!r}")
            a, b = b, a
        if t in allowed_types and t in EDGE_ENDS and not _ends_fit(t, node_types[a], node_types[b]):
            if _ends_fit(t, node_types[b], node_types[a]):
                problems.append(f"edge {a} -> {b} ({t}): reversed to run along the flow")
                a, b = b, a
            elif not custom:
                problems.append(
                    f"edge {a} -> {b} ({t}): does not join a {node_types[a]} to a {node_types[b]}"
                )
                continue
        elif t not in allowed_types:
            if not (custom and _custom_type(t)):
                problems.append(f"edge {a} -> {b}: type {t!r} not allowed")
                continue
            t = " ".join(str(t).split())
        edge = (str(a), str(b), str(t))
        if edge in edges:
            problems.append(f"edge {a} -> {b} ({t}) repeated")
        else:
            edges.append(edge)
    return edges, problems


def _spelled_out(item: dict[str, Any]) -> dict[str, Any]:
    """An edge written ``{"from": a, "<type>": b}``, read as ``{"from": a, "to": b, "type": ...}``.

    Qwen writes this compact form in some answers (stage 1, 2026-10-13: 120
    edges); with no "to" or "type" and one other key, the reading is
    unambiguous. Any other edge is returned as it is.
    """
    others = [k for k in item if k != "from"]
    if "to" in item or "type" in item or len(others) != 1 or not isinstance(item[others[0]], str):
        return item
    return {"from": item.get("from"), "to": item[others[0]], "type": others[0]}


def _ends_fit(edge_type: str, source: str, target: str) -> bool:
    """Whether an edge of ``edge_type`` may run from a ``source`` node to a ``target`` node."""
    sources, targets = EDGE_ENDS[edge_type]
    return (sources is None or source in sources) and (targets is None or target in targets)


def _custom_type(value: Any) -> bool:
    """Whether ``value`` can be a custom type: a string of 1 to ``CUSTOM_TYPE_WORDS`` words."""
    return isinstance(value, str) and 0 < len(value.split()) <= CUSTOM_TYPE_WORDS
