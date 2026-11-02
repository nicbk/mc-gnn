"""The two System 2 calls of an E5 tick: their prompts and the parsing of their answers.

E5 (features/system2-graph/e5-design.md, decisions of 2026-10-13). Each System
2 tick (every ``period`` steps, 1 s) makes two calls to the frozen Qwen:

1. **Belief call** (images): the last ``n`` frames since the previous tick,
   the task, and Qwen's own memory (at most ``MEMORY_MAX_WORDS`` words). It
   answers the belief graph (``mcgnn.graphs.schema``) and a new memory.
   Causal: it sees nothing after the current step (``mcgnn.graphs.annotate``
   enforces this).
2. **Command call** (images, the task and the belief graph): Qwen writes
   command subgraphs from the fixed vocabulary (``mcgnn.graphs.commands``),
   with only the arguments each head takes, and links each command into its
   beliefs. Two modes, one template (user, corrected 2026-10-13):
   - ``footage`` (training): the frames are now and the next second; Qwen
     writes what the player did. These are the training graph's commands.
   - ``choose`` (evaluation): the belief call's frames, up to now; Qwen
     chooses what to do over the next second.

   They differ only in what the frames are said to show and in the one
   sentence that asks, so commands and links are written the same way in
   training and at evaluation, by the same writer.

Engines (Hugging Face, vLLM) render the messages with Qwen's chat template,
and, with thinking off, prefill the answer with the call's ``PREFIX``
(``mcgnn.graphs.vllm_engine``: with thinking on, nothing is prefilled).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.lines import read_lines, write_lines
from mcgnn.graphs.schema import (
    ACTION,
    BELIEF_EDGES,
    BELIEF_TYPES,
    COMMAND_EDGES,
    COMMAND_TYPES,
    CONTROLLER,
    EDGE_ENDS,
    LINK_EDGES,
    MAX_TEXT_WORDS,
    VISION,
    Graph,
    Node,
    controller_aliases,
    first_json_object,
    parse_edges,
    parse_nodes,
)

# The user's limit is 512 tokens (2026-10-13). Measured on stage 1's memories with Qwen's
# tokenizer: 1.26 tokens per word (median), 1.68 at most; 300 words stays under 512 even
# at the most.
MEMORY_MAX_WORDS = 300
NO_MEMORY = "nothing yet"  # only for tests and old callers; a clip starts from first_memory


def first_memory(task: str) -> str:
    """Qwen's memory at a clip's or episode's first tick (user, 2026-10-13).

    The task, and that the agent has just started: there are no earlier
    screenshots, so the first call's images all repeat the current view.
    """
    return (
        f"Task: {task} I have just started, so there are no earlier screenshots yet: "
        "the images all show this first moment, and I know nothing of what happened before."
    )


BELIEF_PREFIX = '{"nodes": ['
COMMAND_PREFIX = "{"

# How Qwen writes its graphs (user, 2026-10-14): "json", the default and the preserved
# baseline, or "lines" (``mcgnn.graphs.lines``), an option that must show no regression
# against JSON on the same clips before anything uses it. The format sets how answers are
# asked for, prefilled and read, and how the belief graph is shown to the command call;
# everything else in the prompts is the same, and both are read by the same parser.
ANSWER_FORMATS = ("json", "lines")
LINES_PREFIX = "NODES\n"
PREFIXES = {  # format → (belief call's prefix, command call's prefix)
    "json": (BELIEF_PREFIX, COMMAND_PREFIX),
    "lines": (LINES_PREFIX, LINES_PREFIX),
}

_TYPES_TEXT = """\
- "task": a piece of the overall goal (e.g. "obtain", "wool")
- "subgoal": what you are doing now (e.g. "kill", "find", "craft")
- "object": a thing in the world or in a menu that matters for the task (e.g. "sheep", \
"oak planks"). If it is on a lettered slot of the close-up, {slot_how}. Only an item in \
the hotbar or an open menu is on a slot, never a thing in \
the world. A slot is never a node of its own: it is the "slot" of the object on it.
- "property": a quality of an object or a subgoal (e.g. "close", "hurt", "done")
- "location": where an object is (e.g. "left", "behind", "out of view")
- "event": something that just happened (e.g. "left the view", "was hit")"""
SLOT_HOW = {
    "json": 'give "slot": its letters (e.g. "C")',
    "lines": 'end its line with "| slot" and its letters (e.g. "| slot C")',
}

# The schema is soft (user, 2026-10-13): the listed types keep graphs consistent, and Qwen
# may name its own type where none fits; System 1 embeds type words like node text.
# One rule for every edge, default or custom (user, 2026-10-13: Qwen should get directions
# right itself, not rely on the parser reversing default types).
EDGE_DIRECTION = (
    "Every edge, including any of your own type, points the way information flows toward "
    "what to do: from the more general to the more specific (task to subgoal to object to "
    "command), and from a node that describes or affects another into that node."
)

# What the graph is for (user, 2026-10-13).
CONTROLLER_NOTE = (
    "Your graph guides a controller that sees the same screen and acts on your commands, so "
    "keep to what matters for acting now."
)
# The controller's two nodes, which Qwen routes to and from (user, 2026-10-13): "vision"
# stands for the controller's view of the screen (in System 1, every image patch), and
# "action" for what it does. Code links every command to the action (``assemble``).
ROUTING = (
    f'Two more nodes are always there for you to link: "{VISION}", the controller\'s view of '
    f'the screen, and "{ACTION}", what the controller does. Draw an edge from "{VISION}" to '
    "each of your nodes the controller should find or check on the screen, and an edge from "
    f'a node to "{ACTION}" when it should directly shape what the controller does. The '
    f'commands you give later are always linked to "{ACTION}". Do not list these two among '
    f'your nodes: write "{VISION}" and "{ACTION}" directly as the ends of those edges.'
)

CUSTOM_TYPES = (
    "Use these types whenever one fits, so your graphs stay consistent. If none fits, write "
    "your own type: a word or two."
)

BELIEF_PROMPT = """These are consecutive first-person screenshots from Minecraft \
(Java Edition), oldest first, spread over the last second (at the start, the same \
screenshot may repeat). The crosshair is at the centre of each. After the screenshots \
comes a close-up of the last one with every slot lettered in its top-left corner: of the \
hotbar (slots A to I), or, when a menu is open, of the menu (its bottom row is the hotbar, \
A to I). A number at a slot's bottom right is how many items it holds.

Your task: {task}
Your memory from your previous look: "{memory}"
{controller}

Write what you believe now, as a graph of short nodes (a word or a phrase of at most \
{max_words} words each) joined by typed edges, so that the graph shows how the task \
breaks down and what matters for it right now. Name only what you can see in these \
images or know from your memory; if unsure, leave it out. The item you hold is the one in \
the highlighted slot of the hotbar; when it matters for the task, include it as an object \
with that slot's letter. Never guess what will \
happen next. {direction} A subgoal may have subgoals of its own; when one is achieved, \
mark it "done" (a property) or leave it out, and add the next.

Node types:
{types}

Edge types ("from" → "to"):
{edges}

{custom}

{routing}

Then rewrite your memory (at most {memory_words} words) for your next look. Keep in it \
what you will need later and cannot see then: progress on the task (e.g. how many \
collected), your plan, where important things went when they left the view, and which \
directions you have already looked in. The memory is about the game only: never copy these \
instructions into it.

{reply}"""

# The belief call's example answer, the same graph in either format.
BELIEF_EXAMPLE = {
    "nodes": [
        {"id": "n1", "type": "task", "text": "mine"},
        {"id": "n2", "type": "subgoal", "text": "reach"},
        {"id": "n3", "type": "object", "text": "iron ore"},
        {"id": "n4", "type": "location", "text": "ahead"},
    ],
    "edges": [
        {"from": "n1", "to": "n2", "type": "has_part"},
        {"from": "n2", "to": "n3", "type": "targets"},
        {"from": "n4", "to": "n3", "type": "location_of"},
        {"from": "vision", "to": "n3", "type": "shows"},
        {"from": "n4", "to": "action", "type": "informs"},
    ],
    "memory": (
        "Task: mine iron ore. Iron ore ahead in the cave wall. Already looked left and right."
    ),
}
LINES_LAYOUT = (
    "a line NODES, then one line per node (id | type | text, and | slot with its letters for "
    "an object on a slot); a line EDGES, then one line per edge (from | type | to)"
)
BELIEF_REPLY = {
    "json": "Reply with one JSON object and nothing else, for example:\n"
    + json.dumps(BELIEF_EXAMPLE),
    "lines": f"Reply in exactly this form and nothing else: {LINES_LAYOUT}; a line MEMORY, then "
    "your memory. For example:\n" + write_lines(BELIEF_EXAMPLE),
}

COMMAND_PROMPT = """These are first-person screenshots from Minecraft (Java Edition), \
oldest first, spread over about a second. {frames}{record}

Your task: {task}
{controller}

What you believe now, as a graph (node ids, types and texts; edges):
{beliefs}

{history}{ask} Commands (texts must be exactly these):
{vocabulary}
Use as many commands as needed (e.g. turning and walking together), or none.

Each command is a "command" node with its "direction" and "manner" nodes, joined by \
"direction_of" and "manner_of" edges (from the argument to the command). List every \
direction and manner node in {nodes_section} before an edge uses it, and use only the directions \
and manners listed above (a manner is "slow" or "fast"; leave it out otherwise). Only the \
commands listed with directions or manners take them. Link your beliefs into each command \
node with edges from a belief node to the command:
{links}
If neither fits, write your own edge type: a word or two.

{reply}"""

# Reach before acting (user, 2026-10-14, after the first evaluation smoke run: the choose call
# picked "attack" on 14 of 15 sheep ticks while the sheep stood out of reach on a ledge, and
# never moved closer). Choose call only, so evaluation-only: the footage call that wrote the
# training commands, and the belief call, are unchanged. No distances are given (E5 feeds
# Qwen no geometry rules); the mining sentence keeps this from contradicting the history's
# "mining a block until it breaks" (agent's wording). Second smoke run: the first wording
# ("make sure you are close enough") left "attack" on 29 of 30 sheep ticks, Qwen judging the
# sheep within reach; the user asked to get even closer than seems close enough.
CHOOSE_REACH = (
    " Before you attack or use something in the world, get even closer to it than seems close "
    "enough: being only just within reach is often not enough, so move closer first. If you "
    "attacked or used something over the last seconds and it did not work, you were too far "
    "away: move closer before trying again. Mining a block is different: it takes several "
    "seconds of attacking, so keep attacking a block that is cracking."
)
# What the frames show, and what is asked, per mode (the only differences between them).
COMMAND_MODES = {
    "footage": (
        "The first is now; the others show what you did over the next second.",
        "Write the commands that describe what you did over this second, as the "
        "screenshots show it.",
    ),
    "choose": (
        "The last screenshot is now; a lettered close-up of its hotbar, or of the open menu, "
        "follows.",
        "Choose what to do over the next second: give every action you will take, as the game "
        "would record it (turning, walking, jumping, sprinting, attacking, clicking and so on)."
        + CHOOSE_REACH,
    ),
}


# Footage mode with the game's record (user, 2026-10-13): the commands' facts come from the
# labels, their wording and links from Qwen, who also writes them at evaluation.
RECORD_SENTENCE = " The game's record of the keys and mouse you used over this second: {did}."
RECORD_ASK = (
    "Write the commands that describe what you did over this second, from the screenshots "
    "and the game's record. Keep every action in the record, with all of its directions "
    '(a turn "right down" is one "turn camera" with both "right" and "down").'
)

# The choose call is shown what it chose over the last few seconds (user, 2026-10-13):
# deciding each second afresh, Qwen could alternate (left, right, left) where an action
# must be held for several seconds (turning around, mining a block). Code keeps the
# history exactly, rather than Qwen in its memory, and every command counts, since
# holding attack to mine is the same problem as holding a turn (agent's choices).
HISTORY_TICKS = 3
# Evaluation only: the footage call (training commands) is never shown a history. Stage 1
# (2026-10-13) chose "attack" on nearly every tick under "continue an action under way";
# the user's wording: use the earlier commands only to carry a whole trajectory through
# where it still fits, and otherwise change course.
HISTORY_CONTINUE = (
    "Use these only to carry a longer action through to its end when it still fits what you "
    "see now (such as turning until something comes into view, or mining a block until it "
    "breaks). Otherwise, change course as needed."
)


def history_text(history: list[list[cmd.Command]]) -> str:
    """The choose call's history paragraph: the last commands, oldest first; "" if none.

    ``history``: per earlier tick, oldest first, the commands chosen then
    (at most ``HISTORY_TICKS``; an empty list where nothing was chosen).
    """
    if not history:
        return ""
    n = len(history)
    ticks = [
        f"{n - i} s ago: " + ("; ".join(c.phrase() for c in chosen) or "nothing")
        for i, chosen in enumerate(history)
    ]
    seconds = "second" if n == 1 else f"{n} seconds"
    return f"What you chose over the last {seconds}, oldest first: {'. '.join(ticks)}. " + (
        HISTORY_CONTINUE + "\n\n"
    )


COMMAND_EXAMPLE = (
    '{"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}, {"id": "c2", '
    '"type": "direction", "text": "right"}], "edges": [{"from": "c2", "to": "c1", '
    '"type": "direction_of"}, {"from": "n2", "to": "c1", "type": "guides"}]}'
)
NODES_SECTION = {"json": '"nodes"', "lines": "NODES"}
COMMAND_REPLY = {
    "json": "Reply with one JSON object and nothing else, for example:\n" + COMMAND_EXAMPLE,
    "lines": "Reply in exactly this form and nothing else: a line NODES, then one line per node "
    "(id | type | text); a line EDGES, then one line per edge (from | type | to). For example:\n"
    + write_lines(json.loads(COMMAND_EXAMPLE), memory=False),
}


def _vocabulary_text() -> str:
    """The command vocabulary as the prompt lists it: heads, their arguments and meanings."""
    lines = []
    for head, (directions, takes_manner) in cmd.HEAD_ARGUMENTS.items():
        args = [f"direction {', '.join(f'{d!r}' for d in directions)}".replace("'", '"')]
        if takes_manner:
            args.append(f"manner {', '.join(f'{m!r}' for m in cmd.MANNERS)}".replace("'", '"'))
        where = " (in a menu)" if head in cmd.MENU_HEADS else ""
        lines.append(f'- "{head}"{where}: {"; ".join(args)}')
    lines.append(
        '  A turn may take two directions, one of "left"/"right" and one of "up"/"down" '
        '(e.g. "turn camera" with "right" and "down").'
    )
    for group, in_menu in (("in the world", False), ("in a menu", True)):
        heads = [
            h for h in cmd.HEADS if h not in cmd.HEAD_ARGUMENTS and (h in cmd.MENU_HEADS) == in_menu
        ]
        named = [
            f'"{h}"' + (f" ({cmd.HEAD_MEANINGS[h]})" if h in cmd.HEAD_MEANINGS else "")
            for h in heads
        ]
        lines.append(f"- no arguments, {group}: " + ", ".join(named))
        if not in_menu:
            first, last = cmd.HOTBAR_LETTERS[0], cmd.HOTBAR_LETTERS[-1]
            lines.append(
                f'  "select hotbar {first}" to "select hotbar {last}" hold the item in that '
                "lettered slot of the hotbar."
            )
    return "\n".join(lines)


def _edge_bullets(table: dict[str, str]) -> str:
    """Edge types with their direction spelled out: ``- "name": from types → to types: meaning``.

    The ends come from ``schema.EDGE_ENDS``, the table the parser checks, so
    the prompt and the check cannot disagree.
    """

    def ends(types: tuple[str, ...] | None) -> str:
        if types is None:
            return "anything"
        return (
            "any of your nodes"
            if types == BELIEF_TYPES
            else " or ".join(f'"{t}"' if t in CONTROLLER else t for t in types)
        )

    lines = []
    for name, meaning in table.items():
        sources, targets = EDGE_ENDS[name]
        lines.append(f'- "{name}": {ends(sources)} → {ends(targets)}: {meaning}')
    return "\n".join(lines)


def _bullets(table: dict[str, str]) -> str:
    return "\n".join(f'- "{name}": {meaning}' for name, meaning in table.items())


def belief_text(task: str, memory: str, n_images: int, answer_format: str = "json") -> str:
    """The belief call's text (the images come first in the message), in ``ANSWER_FORMATS``."""
    return BELIEF_PROMPT.format(
        n=n_images,
        task=task,
        memory=memory,
        max_words=MAX_TEXT_WORDS,
        types=_TYPES_TEXT.format(slot_how=SLOT_HOW[answer_format]),
        controller=CONTROLLER_NOTE,
        direction=EDGE_DIRECTION,
        edges=_edge_bullets(BELIEF_EDGES),
        routing=ROUTING,
        custom=CUSTOM_TYPES,
        memory_words=MEMORY_MAX_WORDS,
        reply=BELIEF_REPLY[answer_format],
    )


def belief_messages(
    task: str, memory: str, n_images: int, answer_format: str = "json"
) -> list[dict[str, Any]]:
    """Chat messages of the belief call: ``n_images`` image slots, then the text."""
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    text = belief_text(task, memory, n_images, answer_format)
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def _beliefs_for_prompt(beliefs: Graph, answer_format: str = "json") -> str:
    """The belief graph in the answer format (ids, types, texts, slots; boxes left out).

    JSON: one compact object. Lines: the NODES and EDGES sections, so the
    command call reads its beliefs in the form it writes its answer.
    """
    nodes = [
        {"id": n.id, "type": n.type, "text": n.text, **({"slot": n.slot} if n.slot else {})}
        for n in beliefs.nodes
    ]
    edges = [{"from": a, "to": b, "type": t} for a, b, t in beliefs.edges]
    if answer_format == "lines":
        return write_lines({"nodes": nodes, "edges": edges}, memory=False)
    return json.dumps({"nodes": nodes, "edges": edges})


def command_text(
    task: str,
    beliefs: Graph,
    mode: str,
    n_images: int,
    record: list[cmd.Command] | None = None,
    history: list[list[cmd.Command]] | None = None,
    answer_format: str = "json",
) -> str:
    """The command call's text, for ``mode`` in ``COMMAND_MODES`` (images come first).

    ``record``: in footage mode, what the labels say the player did over the
    second (``commands.clip_commands``), given to Qwen as the game's record;
    None where there are no labels (simulator rollouts) and always in
    choose mode. ``history``: in choose mode, what Qwen chose at the last
    ticks (``history_text``); None or empty at a clip's first tick and
    always in footage mode.
    """
    if history and mode != "choose":
        raise ValueError("only the choose call is shown its earlier commands")
    frames, ask = COMMAND_MODES[mode]
    record_text = ""
    if record is not None:
        if mode != "footage":
            raise ValueError("only the footage call is given the game's record")
        did = "; ".join(c.phrase() for c in record) or "nothing"
        record_text, ask = RECORD_SENTENCE.format(did=did), RECORD_ASK
    links = _edge_bullets({k: v for k, v in COMMAND_EDGES.items() if k in LINK_EDGES})
    return COMMAND_PROMPT.format(
        n=n_images,
        frames=frames,
        record=record_text,
        controller=CONTROLLER_NOTE,
        task=task,
        beliefs=_beliefs_for_prompt(beliefs, answer_format),
        history=history_text(history or []),
        ask=ask,
        vocabulary=_vocabulary_text(),
        links=links,
        nodes_section=NODES_SECTION[answer_format],
        reply=COMMAND_REPLY[answer_format],
    )


def command_messages(
    task: str,
    beliefs: Graph,
    mode: str,
    n_images: int,
    record: list[cmd.Command] | None = None,
    history: list[list[cmd.Command]] | None = None,
    answer_format: str = "json",
) -> list[dict[str, Any]]:
    """Chat messages of the command call: ``n_images`` image slots, then the text."""
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    text = command_text(task, beliefs, mode, n_images, record, history, answer_format)
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


@dataclass
class BeliefAnswer:
    """A parsed belief call: the graph (with its ``problems``), the new memory, validity."""

    graph: Graph
    memory: str | None  # None: the answer gave no memory (the caller keeps the previous one)
    valid: bool  # the answer was one JSON object
    text: str  # the raw answer, prefix included


def read_answer(text: str, answer_format: str = "json") -> dict[str, Any]:
    """The raw answer object of either format; the one place the formats differ in reading.

    Raises:
        ValueError, TypeError: the text is not an answer in this format.
    """
    if answer_format == "lines":
        return read_lines(text)
    return first_json_object(text)


NOT_AN_ANSWER = {"json": "not one JSON object", "lines": "no NODES line"}


def parse_belief(text: str, width: int, height: int, answer_format: str = "json") -> BeliefAnswer:
    """Parse a belief answer (the format's prefix + generated text); never raises.

    Nodes must have belief types; edges must have belief edge types. An
    invalid answer gives an empty graph; an invalid answer or one without a
    memory gives ``memory`` None, so the memory chain is never wiped.
    """
    try:
        obj = read_answer(text, answer_format)
    except (ValueError, TypeError):
        return BeliefAnswer(Graph(problems=[NOT_AN_ANSWER[answer_format]]), None, False, text)
    raw_nodes, raw_edges, taken = controller_aliases(obj.get("nodes"), obj.get("edges"))
    nodes, problems = parse_nodes(raw_nodes, BELIEF_TYPES, width, height, custom=True)
    graph = Graph(nodes)
    types = {n.id: n.type for n in nodes} | {c: c for c in CONTROLLER}  # routing ends
    edges, edge_problems = parse_edges(raw_edges, tuple(BELIEF_EDGES), types, custom=True)
    graph.edges, graph.problems = edges, taken + problems + edge_problems
    memory = obj.get("memory")
    if isinstance(memory, str) and memory.strip():
        words = memory.split()
        if len(words) > MEMORY_MAX_WORDS:
            graph.problems.append(f"memory cut from {len(words)} words")
        memory = " ".join(words[:MEMORY_MAX_WORDS])
    else:
        graph.problems.append("no memory written")
        memory = None
    return BeliefAnswer(graph, memory, True, text)


@dataclass
class CommandAnswer:
    """A parsed command call: the command subgraph with its links, and validity."""

    graph: Graph  # command nodes and their argument and link edges (no belief nodes)
    valid: bool
    text: str


def parse_command(text: str, beliefs: Graph, answer_format: str = "json") -> CommandAnswer:
    """Parse a command answer (the format's prefix + generated text); never raises.

    Keeps Qwen's command subgraph only where it spells valid commands, so the
    stored graph and ``commands.parse_command_graph`` always agree:

    - a node's text must be in its type's vocabulary (a "command" node names
      a head, a "direction" node a direction, a "manner" node a manner);
    - an argument edge must give a head an argument it takes
      (``commands.HEAD_ARGUMENTS``), and a head keeps at most one manner:
      "attack" ← "forward" keeps "attack" and drops the argument;
    - links run from a belief node into a command head, with a default type
      (``calls_for``, ``guides``) or a short one of Qwen's own (soft schema);
      a link written from the command to the belief is reversed.

    Everything else, including argument nodes attached to no command, is
    dropped and listed in ``problems``.
    """
    try:
        obj = read_answer(text, answer_format)
    except (ValueError, TypeError):
        return CommandAnswer(Graph(problems=[NOT_AN_ANSWER[answer_format]]), False, text)
    nodes, problems = parse_nodes(obj.get("nodes"), COMMAND_TYPES, 0, 0, known_ids=beliefs.ids())
    off = [n for n in nodes if n.text not in cmd.TYPE_VOCABULARY[n.type]]
    problems += [f"node {n.id}: {n.text!r} is not a {n.type} in the vocabulary" for n in off]
    nodes = [n for n in nodes if n not in off]
    by_id = {n.id: n for n in nodes}
    heads = {n.id for n in nodes if n.type == "command"}
    # The controller's nodes are ends too: Qwen routes vision into a command it judges
    # needs the screen, and beliefs into the action (stage 2: 387 and 35 such edges per
    # 2,060 footage answers, dropped until 2026-10-14; the user: keep the graph's contents).
    types = (
        {n.id: n.type for n in nodes}
        | {n.id: n.type for n in beliefs.nodes}
        | {c: c for c in CONTROLLER}
    )
    raw_edges = obj.get("edges")
    if isinstance(raw_edges, list):  # a link written from the command to a belief: reverse it
        flipped = [_link_into_command(e, heads, beliefs.ids()) for e in raw_edges]
        problems += [
            f"edge {e['to']} -> {e['from']}: link reversed into the command"
            for e, f in zip(raw_edges, flipped, strict=True)
            if f is not e
        ]
        raw_edges = flipped
    edges, edge_problems = parse_edges(raw_edges, tuple(COMMAND_EDGES), types, custom=True)
    kept: list[tuple[str, str, str]] = []
    has_manner: set[str] = set()
    for a, b, t in edges:
        if t not in ("direction_of", "manner_of"):  # a link: a belief node into a command head
            fits = (a in beliefs.ids() and b in heads) or _routes(a, b, heads, beliefs.ids())
        else:  # direction_of / manner_of: an argument into a head that takes it
            fits = a in by_id and b in heads and _takes(by_id[b].text, by_id[a], t)
            if fits and t == "manner_of":
                fits = b not in has_manner  # one manner per head: the first is kept
                has_manner.add(b)
        if not fits:
            problems.append(f"edge {a} -> {b} ({t}) does not fit this call")
        elif (a, b, t) not in kept:
            kept.append((a, b, t))
    attached = {a for a, _, t in kept if t in ("direction_of", "manner_of")}
    loose = [n for n in nodes if n.type != "command" and n.id not in attached]
    problems += [f"node {n.id}: {n.text!r} is not an argument of a command" for n in loose]
    nodes = [n for n in nodes if n not in loose]
    _bare_walk_forward(nodes, kept, problems, beliefs.ids())
    graph = Graph(nodes, kept, problems + edge_problems)
    return CommandAnswer(graph, True, text)


def _bare_walk_forward(
    nodes: list[Node], edges: list[tuple[str, str, str]], problems: list[str], taken: set[str]
) -> None:
    """Give every "walk" without a direction the direction "forward" (in place, noted).

    The user's rule (2026-10-14): Qwen writes "walk" alone to mean walking
    forward. Stage 2's game records agree for 84% of 121 bare "walk"
    commands (89% include forward; back 6%, sideways only 4%). The same
    rule applies to training and evaluation commands, since both pass
    through this parser.
    """
    directed = {b for _, b, t in edges if t == "direction_of"}
    ids = {n.id for n in nodes} | taken
    for head in [n for n in nodes if n.type == "command" and n.text == "walk"]:
        if head.id in directed:
            continue
        k = 1
        while f"{head.id}_forward{k}" in ids:
            k += 1
        arg = Node(f"{head.id}_forward{k}", "direction", "forward")
        ids.add(arg.id)
        nodes.append(arg)
        edges.append((arg.id, head.id, "direction_of"))
        problems.append(f'node {head.id}: "walk" without a direction read as "walk forward"')


def _routes(a: str, b: str, heads: set[str], beliefs: set[str]) -> bool:
    """Whether the edge ``a`` → ``b`` routes to or from the controller's nodes.

    Vision into a command or a belief, or a belief or a command into the
    action (code adds command → action anyway, so keeping it changes nothing).
    """
    return (a == VISION and (b in heads or b in beliefs)) or (
        b == ACTION and (a in heads or a in beliefs)
    )


def _link_into_command(edge: Any, heads: set[str], beliefs: set[str]) -> Any:
    """``edge`` reversed if it runs from a command head to a belief node (else unchanged)."""
    if isinstance(edge, dict) and edge.get("from") in heads and edge.get("to") in beliefs:
        return {**edge, "from": edge["to"], "to": edge["from"]}
    return edge


def _takes(head: str, argument: Node, edge_type: str) -> bool:
    """Whether command ``head`` takes ``argument`` through an edge of ``edge_type``."""
    directions, takes_manner = cmd.allowed_arguments(head)
    if edge_type == "direction_of":
        return argument.type == "direction" and argument.text in directions
    return edge_type == "manner_of" and argument.type == "manner" and takes_manner
