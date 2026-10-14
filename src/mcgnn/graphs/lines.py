"""The line answer format: a graph written as pipe-separated lines instead of JSON.

An option beside the JSON format, not a replacement (user, 2026-10-14; e5-spec.md,
"Data and staged generation"). JSON stays the default and the preserved baseline;
this format is used only where a run asks for it, and replaces nothing until a
comparison on the same clips shows no regression. Why it exists: Qwen's output
tokens are most of an annotation pass's cost, and the same graphs take about 43%
of JSON's tokens as lines (300 stage-2 answers: belief 403 → 190, footage
237 → 83).

The format, by example::

    NODES
    n1 | task | kill sheep
    n2 | object | sword | slot A
    EDGES
    n1 | targets | n2
    vision | shows | n2
    MEMORY
    Task: kill a sheep. The sheep went left.

A node is ``id | type | text``, with ``| slot <letters>`` for an object on a
lettered slot; an edge is ``from | type | to``. Command answers have no MEMORY.

``read_lines`` turns an answer into the same raw object ``schema.first_json_object``
gives for a JSON answer (``{"nodes": [...], "edges": [...], "memory": ...}``), so
both formats then pass through the one parser (``prompts.parse_belief``,
``prompts.parse_command``): only the reading of the text differs. ``write_lines``
is its inverse, for the prompt's example and for checking the reader on stored
JSON answers.
"""

from __future__ import annotations

import re
from typing import Any

from mcgnn.graphs.schema import spelled_out

SECTIONS = ("NODES", "EDGES", "MEMORY")
SEPARATOR = "|"
_SLOT = re.compile(r"slot\s+(\S+)$", re.IGNORECASE)
_HEADER = re.compile(r"^(NODES|EDGES|MEMORY)\s*:?\s*(.*)$", re.IGNORECASE)


def read_lines(text: str) -> dict[str, Any]:
    """The raw answer object of a line answer (the prefill included).

    Lines outside a section, and blank lines, are ignored; markdown fences
    are dropped. A node or edge line with too few fields is passed on with
    the fields it has, so the parser drops it and notes why, as it does for
    an incomplete JSON node. Memory lines are joined with spaces.

    Raises:
        ValueError: no NODES line (the answer is not in this format).
    """
    text = re.sub(r"```\w*", "", text)
    obj: dict[str, Any] = {}
    section = None
    memory: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        header = _HEADER.match(line)
        if header and header.group(1).upper() not in obj:
            section = header.group(1).upper()
            obj[section] = True
            rest = header.group(2).strip()
            if section == "MEMORY" and rest:
                memory.append(rest)
            continue
        if not line or section is None:
            continue
        if section == "MEMORY":
            memory.append(line)
        elif section == "NODES":
            obj.setdefault("nodes", []).append(_node(line))
        else:
            obj.setdefault("edges", []).append(_edge(line))
    if "NODES" not in obj:
        raise ValueError("no NODES line")
    out: dict[str, Any] = {"nodes": obj.get("nodes", []), "edges": obj.get("edges", [])}
    if "MEMORY" in obj:
        out["memory"] = " ".join(memory)
    return out


def _fields(line: str) -> list[str]:
    return [f.strip() for f in line.split(SEPARATOR)]


def _node(line: str) -> dict[str, Any]:
    """``id | type | text [| slot X]`` as a node dict; a text holding "|" is rejoined."""
    fields = _fields(line)
    node: dict[str, Any] = {"id": fields[0]}
    if len(fields) > 1:
        node["type"] = fields[1]
    rest = fields[2:]
    if len(rest) > 1 and (slot := _SLOT.match(rest[-1])):
        node["slot"] = slot.group(1)
        rest = rest[:-1]
    if rest:
        node["text"] = " | ".join(rest)
    return node


def _edge(line: str) -> dict[str, Any]:
    """``from | type | to`` as an edge dict (fewer fields: the ends it has)."""
    fields = _fields(line)
    keys = ("from", "type", "to")
    return dict(zip(keys, fields, strict=False)) if len(fields) <= 3 else {"line": line}


def write_lines(obj: dict[str, Any], memory: bool = True) -> str:
    """A raw answer object (as JSON gives it) written in the line format.

    Writes each node's id, type, text and slot, and each edge's ends and type
    (an edge Qwen spelled ``{"from": a, "<type>": b}`` as its full form).
    Values are written as text, with whitespace runs collapsed. Items that
    are not objects are left out. ``memory``: write the MEMORY section
    (belief answers).
    """

    def clean(value: Any) -> str:
        return " ".join(str(value).split()) if value is not None else ""

    lines = ["NODES"]
    for n in obj.get("nodes") or []:
        if isinstance(n, dict):
            fields = [clean(n.get(k)) for k in ("id", "type", "text")]
            if n.get("slot") is not None:
                fields.append(f"slot {clean(n['slot'])}")
            lines.append(" | ".join(fields))
    lines.append("EDGES")
    for e in obj.get("edges") or []:
        if isinstance(e, dict):
            e = spelled_out(e)
            lines.append(f"{clean(e.get('from'))} | {clean(e.get('type'))} | {clean(e.get('to'))}")
    if memory:
        lines += ["MEMORY", clean(obj.get("memory"))]
    return "\n".join(lines)
