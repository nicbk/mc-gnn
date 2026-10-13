"""The two System 2 calls of an E5 tick: their prompts and the parsing of their answers.

E5 (features/system2-graph/e5-design.md, decisions of 2026-10-13). Each System
2 tick (every ``period`` steps, 1 s) makes two calls to the frozen Qwen:

1. **Belief call** (images): the last ``n`` frames since the previous tick,
   the task, and Qwen's own memory (at most ``MEMORY_MAX_WORDS`` words). It
   answers the belief graph (``mcgnn.graphs.schema``) and a new memory.
   Causal: it sees nothing after the current step (``mcgnn.graphs.annotate``
   enforces this).
2. **Command call** (text only): the task and the belief graph.
   - ``choose`` (evaluation, and in the annotation for comparison): Qwen
     writes command subgraphs from the fixed vocabulary
     (``mcgnn.graphs.commands``) and links each command into its beliefs.
   - ``link`` (training): the commands are given (what the player actually
     did next), and Qwen only links them into its beliefs.

   Both modes share one template and differ only in the commands paragraph,
   so the links are made the same way in training and at evaluation.

Engines (Hugging Face, vLLM) render the messages with Qwen's chat template,
thinking off, and prefill the answer with the call's ``PREFIX``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.schema import (
    BELIEF_EDGES,
    BELIEF_TYPES,
    COMMAND_EDGES,
    COMMAND_TYPES,
    MAX_TEXT_WORDS,
    Graph,
    first_json_object,
    parse_edges,
    parse_nodes,
)

MEMORY_MAX_WORDS = 350  # about 512 tokens (user, 2026-10-13)
NO_MEMORY = "nothing yet"
BELIEF_PREFIX = '{"nodes": ['
COMMAND_PREFIX = "{"

_TYPES_TEXT = """\
- "task": a piece of the overall goal (e.g. "obtain", "wool")
- "subgoal": what you are doing now (e.g. "kill", "find", "craft")
- "object": a thing in the world or in a menu that matters for the task (e.g. "sheep", \
"oak planks"). If it is visible in the LAST image, give "bbox_2d": [x1, y1, x2, y2] \
(x from 0 at the left edge to 1000 at the right, y from 0 at the top to 1000 at the \
bottom). If it is on a numbered menu slot, give "slot": the number.
- "property": a quality of an object (e.g. "close", "far", "hurt", "running")
- "location": where an object is (e.g. "left", "behind", "out of view", "in hotbar")
- "event": something that just happened (e.g. "left the view", "was hit")"""

BELIEF_PROMPT = """These are {n} consecutive first-person screenshots from Minecraft \
(Java Edition), oldest first, about half a second apart. The crosshair is at the centre \
of each. Menu slots, when a menu is open, may be marked with numbers.

Your task: {task}
Your memory from your previous look: "{memory}"

Write what you believe now, as a graph of short nodes (a word or a phrase of at most \
{max_words} words each) joined by typed edges, so that the graph shows how the task \
breaks down and what matters for it right now. Use only what the images and your \
memory show: never guess what will happen next.

Node types:
{types}

Edge types ("from" → "to"):
{edges}

Then rewrite your memory (at most {memory_words} words) for your next look. Keep in it \
what you will need later and cannot see then: progress on the task (e.g. how many \
collected), your plan, where important things went when they left the view, and which \
directions you have already looked in.

Reply with one JSON object and nothing else, for example:
{{"nodes": [{{"id": "n1", "type": "task", "text": "mine"}}, {{"id": "n2", "type": \
"subgoal", "text": "reach"}}, {{"id": "n3", "type": "object", "text": "iron ore", \
"bbox_2d": [610, 420, 700, 560]}}, {{"id": "n4", "type": "location", "text": "ahead"}}], \
"edges": [{{"from": "n2", "to": "n1", "type": "part_of"}}, {{"from": "n3", "to": "n2", \
"type": "target_of"}}, {{"from": "n4", "to": "n3", "type": "location_of"}}], "memory": \
"Task: mine iron ore. Iron ore ahead in the cave wall. Already looked left and right."}}"""

COMMAND_PROMPT = """You are playing Minecraft (Java Edition).
Your task: {task}

What you believe now, as a graph (node ids, types and texts; edges):
{beliefs}

{commands}

Each command is a "command" node with its "direction" and "manner" nodes, joined by \
"direction_of" and "manner_of" edges (from the argument to the command). Link each \
command node into your beliefs with edges from the command:
{links}

Reply with one JSON object and nothing else, for example:
{example}"""

CHOOSE_PARAGRAPH = """Choose what to do over the next second. Commands (texts must be \
exactly these):
- command: {heads}
- direction: {directions}
- manner: {manners}
Use as many commands as needed (e.g. turning and walking together), or none."""

LINK_PARAGRAPH = """These are the commands for the next second, already decided (do not \
change, add or remove them):
{given}
Write only the edges that link them into your beliefs."""

CHOOSE_EXAMPLE = (
    '{"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}, {"id": "c2", '
    '"type": "direction", "text": "right"}], "edges": [{"from": "c2", "to": "c1", '
    '"type": "direction_of"}, {"from": "c1", "to": "n2", "type": "acts_on"}]}'
)
LINK_EXAMPLE = '{"edges": [{"from": "c1", "to": "n2", "type": "acts_on"}]}'


def command_prefix(beliefs: Graph) -> str:
    """The id prefix for given command nodes: "c", unless Qwen used ids like "c1" for beliefs."""
    import re

    return "cmd" if any(re.fullmatch(r"c\d+", n.id) for n in beliefs.nodes) else "c"


def _bullets(table: dict[str, str]) -> str:
    return "\n".join(f'- "{name}": {meaning}' for name, meaning in table.items())


def belief_text(task: str, memory: str, n_images: int) -> str:
    """The belief call's text (the images come first in the message)."""
    return BELIEF_PROMPT.format(
        n=n_images,
        task=task,
        memory=memory,
        max_words=MAX_TEXT_WORDS,
        types=_TYPES_TEXT,
        edges=_bullets(BELIEF_EDGES),
        memory_words=MEMORY_MAX_WORDS,
    )


def belief_messages(task: str, memory: str, n_images: int) -> list[dict[str, Any]]:
    """Chat messages of the belief call: ``n_images`` image slots, then the text."""
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": belief_text(task, memory, n_images)})
    return [{"role": "user", "content": content}]


def _beliefs_for_prompt(beliefs: Graph) -> str:
    """The belief graph as compact JSON (ids, types, texts, slots; boxes left out)."""
    nodes = [
        {"id": n.id, "type": n.type, "text": n.text, **({"slot": n.slot} if n.slot else {})}
        for n in beliefs.nodes
    ]
    edges = [{"from": a, "to": b, "type": t} for a, b, t in beliefs.edges]
    return json.dumps({"nodes": nodes, "edges": edges})


def command_text(task: str, beliefs: Graph, given: list[cmd.Command] | None) -> str:
    """The command call's text: ``given`` None chooses (evaluation), else links (training)."""
    links = _bullets({k: v for k, v in COMMAND_EDGES.items() if k in ("serves", "acts_on")})
    if given is None:
        paragraph = CHOOSE_PARAGRAPH.format(
            heads=", ".join(f'"{h}"' for h in cmd.HEADS),
            directions=", ".join(f'"{d}"' for d in cmd.DIRECTIONS),
            manners=", ".join(f'"{m}"' for m in cmd.MANNERS),
        )
        example = CHOOSE_EXAMPLE
    else:
        sub = cmd.command_graph(given, command_prefix(beliefs))
        shown = {
            "nodes": [{"id": n.id, "type": n.type, "text": n.text} for n in sub.nodes],
            "edges": [{"from": a, "to": b, "type": t} for a, b, t in sub.edges],
        }
        paragraph = LINK_PARAGRAPH.format(given=json.dumps(shown) if sub.nodes else "(none)")
        example = LINK_EXAMPLE
    return COMMAND_PROMPT.format(
        task=task,
        beliefs=_beliefs_for_prompt(beliefs),
        commands=paragraph,
        links=links,
        example=example,
    )


def command_messages(
    task: str, beliefs: Graph, given: list[cmd.Command] | None
) -> list[dict[str, Any]]:
    """Chat messages of the command call (text only)."""
    return [
        {"role": "user", "content": [{"type": "text", "text": command_text(task, beliefs, given)}]}
    ]


@dataclass
class BeliefAnswer:
    """A parsed belief call: the graph (with its ``problems``), the new memory, validity."""

    graph: Graph
    memory: str
    valid: bool  # the answer was one JSON object
    text: str  # the raw answer, prefix included


def parse_belief(text: str, width: int, height: int) -> BeliefAnswer:
    """Parse a belief answer (``BELIEF_PREFIX`` + generated text); never raises.

    Nodes must have belief types; edges must have belief edge types. An
    invalid answer gives an empty graph and ``NO_MEMORY``.
    """
    try:
        obj = first_json_object(text)
    except (ValueError, TypeError):
        return BeliefAnswer(Graph(problems=["not one JSON object"]), NO_MEMORY, False, text)
    nodes, problems = parse_nodes(obj.get("nodes"), BELIEF_TYPES, width, height)
    graph = Graph(nodes)
    edges, edge_problems = parse_edges(obj.get("edges"), tuple(BELIEF_EDGES), graph.ids())
    graph.edges, graph.problems = edges, problems + edge_problems
    memory = obj.get("memory")
    if isinstance(memory, str) and memory.strip():
        words = memory.split()
        if len(words) > MEMORY_MAX_WORDS:
            graph.problems.append(f"memory cut from {len(words)} words")
        memory = " ".join(words[:MEMORY_MAX_WORDS])
    else:
        memory = NO_MEMORY
    return BeliefAnswer(graph, memory, True, text)


@dataclass
class CommandAnswer:
    """A parsed command call: the command subgraph with its links, and validity."""

    graph: Graph  # command nodes and their argument and link edges (no belief nodes)
    valid: bool
    text: str


def parse_command(text: str, beliefs: Graph, given: list[cmd.Command] | None) -> CommandAnswer:
    """Parse a command answer (``COMMAND_PREFIX`` + generated text); never raises.

    ``given`` None (choose): Qwen's command nodes, which must be in the
    vocabulary, with their argument edges and links. Otherwise (link): the
    given commands' subgraph, plus Qwen's ``serves``/``acts_on`` edges from
    a command head to a belief node; anything else is dropped as a problem.
    """
    try:
        obj = first_json_object(text)
    except (ValueError, TypeError):
        base = cmd.command_graph(given, command_prefix(beliefs)) if given is not None else Graph()
        base.problems.append("not one JSON object")
        return CommandAnswer(base, False, text)
    link_types = ("serves", "acts_on")
    if given is None:
        nodes, problems = parse_nodes(
            obj.get("nodes"), COMMAND_TYPES, 0, 0, known_ids=beliefs.ids()
        )
        vocab_bad = [n for n in nodes if n.text not in cmd.VOCABULARY]
        problems += [f"node {n.id}: {n.text!r} is not in the command vocabulary" for n in vocab_bad]
        sub = Graph([n for n in nodes if n not in vocab_bad])
    else:
        sub, problems = cmd.command_graph(given, command_prefix(beliefs)), []
    ids = sub.ids() | beliefs.ids()
    edges, edge_problems = parse_edges(obj.get("edges"), tuple(COMMAND_EDGES), ids)
    heads = {n.id for n in sub.nodes if n.type == "command"}
    kept = list(sub.edges) if given is not None else []
    for a, b, t in edges:
        is_link = t in link_types and a in heads and b in beliefs.ids()
        is_argument = given is None and t not in link_types and a in sub.ids() and b in heads
        if is_link or is_argument:
            if (a, b, t) not in kept:
                kept.append((a, b, t))
        else:
            problems.append(f"edge {a} -> {b} ({t}) does not fit this call")
    sub.edges, sub.problems = kept, problems + edge_problems
    return CommandAnswer(sub, True, text)
