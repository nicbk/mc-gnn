"""Every tick's commands/phrases view checked against the spec, read straight from the raw rows.

The expected graph is derived here from the stored JSON, without graphs.views, and
compared with what tensors.build packs (what training and evaluation read). Also
counts what the command subgraphs contain (types, edges, shared arguments).

    uv run python scripts/graph_views_audit.py <annotation records dir> [<eval graphs.jsonl> ...]

The records dir holds stage 3's records.jsonl files (one per annotation run,
any names ending in .jsonl); each evaluation file is an e5_evaluate result's
graphs.jsonl. Run 2026-10-15: no mismatch (status.md).
"""

import collections
import glob
import json
import sys

from mcgnn.graphs.commands import DIRECTIONS, MANNERS, TYPE_VOCABULARY
from mcgnn.graphs.reparse import reparse_row
from mcgnn.graphs.tensors import build

ARG = {"direction_of", "manner_of"}
ORDER = {w: i for i, w in enumerate(DIRECTIONS + MANNERS)}


def expected(row, view):
    """The view of ``row`` the spec describes, derived from its stored JSON."""
    w = row["written"]
    nodes = w["nodes"]
    ids = [n["id"] for n in nodes]
    heads = [n for n in nodes if n["type"] == "command"]
    head_ids = {n["id"] for n in heads}
    text = {n["id"]: n["text"] for n in nodes}
    args = collections.defaultdict(list)  # head -> argument words, in Qwen's order
    for e in w["edges"]:
        if e["type"] in ARG and e["to"] in head_ids and e["from"] in text:
            args[e["to"]].append(text[e["from"]])
    if view == "commands":
        node_list = [(n["type"], n["text"]) for n in nodes]
        edges = sorted(
            (ids.index(e["from"]), ids.index(e["to"]), e["type"])
            for e in w["edges"]
            if e["from"] in text and e["to"] in text
        )
        vision = sorted(screen(w, heads, ids.index))
        reach = set(head_ids)
        changed = True
        while changed:
            changed = False
            for e in w["edges"]:
                if e["to"] in reach and e["from"] in text and e["from"] not in reach:
                    reach.add(e["from"])
                    changed = True
        action = sorted(
            [(ids.index(h), "controls") for h in head_ids]
            + [(ids.index(i), "readout") for i in ids if i not in reach]
        )
    else:
        node_list = [
            (
                h["type"],
                " ".join([h["text"], *sorted(args[h["id"]], key=lambda a: ORDER.get(a, 99))]),
            )
            for h in heads
        ]
        edges = []
        vision = sorted(screen(w, heads, lambda i: [h["id"] for h in heads].index(i)))
        action = sorted((i, "controls") for i in range(len(heads)))
    return {
        "nodes": node_list,
        "kinds": [1] * len(node_list),
        "edges": edges,
        "vision": vision,
        "action": action,
    }


def screen(w, heads, position):
    """Qwen's own screen edges to each head (its words), else one "shows" edge."""
    out = []
    for h in heads:
        drawn = [e["type"] for e in w["edges"] if e["from"] == "vision" and e["to"] == h["id"]]
        out += [(position(h["id"]), t) for t in drawn or ["shows"]]
    return out


def packed(table, t):
    """Tick ``t`` as ``tensors.build`` packed it, with texts in place of indices."""
    x, tx = table.tick(t), table.texts
    return {
        "nodes": [(tx[a], tx[b]) for a, b in zip(x["node_type"], x["node_text"], strict=True)],
        "kinds": x["node_kind"].tolist(),
        "edges": sorted((int(a), int(b), tx[k]) for a, b, k in x["edges"]),
        "vision": sorted((int(n), tx[k]) for n, k in x["vision"]),
        "action": sorted((int(n), tx[k]) for n, k in x["action"]),
    }


def audit(name, rows):
    """Print what the rows' command subgraphs contain and every mismatch with the spec."""
    rows = sorted(rows, key=lambda r: (r["clip_id"], r["step"]))
    full = build(rows)
    print(f"== {name}: {len(rows)} ticks")
    # What the written (training) or chosen (evaluation) command subgraphs contain.
    ntypes, etypes, oov, orphan, shared, cmd_slots, ctrl_edges, multi_manner = (
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        0,
        0,
        0,
        0,
        0,
    )
    for r in rows:
        w = r["written"]
        types = {n["id"]: n["type"] for n in w["nodes"]}
        for n in w["nodes"]:
            ntypes[n["type"]] += 1
            if n["type"] in TYPE_VOCABULARY and n["text"] not in TYPE_VOCABULARY[n["type"]]:
                oov[(n["type"], n["text"])] += 1
            if n.get("slot"):
                cmd_slots += 1
        into = collections.Counter()
        manners = collections.Counter()
        for e in w["edges"]:
            src = types.get(e["from"], e["from"] if e["from"] in ("vision", "action") else "belief")
            dst = types.get(e["to"], e["to"] if e["to"] in ("vision", "action") else "belief")
            etypes[(src, e["type"], dst)] += 1
            if e["type"] in ARG and e["from"] in types:
                into[e["from"]] += 1
            if e["type"] == "manner_of":
                manners[e["to"]] += 1
            if "vision" in (e["from"], e["to"]) or "action" in (e["from"], e["to"]):
                ctrl_edges += 1
        orphan += sum(1 for i, t in types.items() if t != "command" and into[i] == 0)
        shared += sum(1 for i in into if into[i] > 1)
        multi_manner += sum(1 for h in manners if manners[h] > 1)
    print("  node types:", dict(ntypes))
    print("  edges (from type, edge, to type):", dict(etypes))
    print("  words outside the vocabulary:", dict(oov.most_common(8)), "total", sum(oov.values()))
    print(
        f"  arguments with no head: {orphan}; arguments of several heads: {shared}; "
        f"heads with 2+ manners: {multi_manner}; command nodes with a slot letter: {cmd_slots}; "
        f"edges to/from vision or action in the command subgraph: {ctrl_edges}"
    )
    for view in ("commands", "phrases"):
        table = build(rows, view)
        same_ticks = (
            table.clip_ids == full.clip_ids
            and (table.steps == full.steps).all()
            and (table.valid == full.valid).all()
        )
        bad = collections.Counter()
        example = None
        for t, r in enumerate(rows):
            got, want = packed(table, t), expected(r, view)
            for k in want:
                if got[k] != want[k]:
                    bad[k] += 1
                    example = example or (t, k, got[k], want[k])
            if table.slot_ptr[t + 1] != table.slot_ptr[t]:
                bad["slot links"] += 1  # counted, not an error by itself
        print(
            f"  [{view}] same ticks, order and validity as the full view: {same_ticks}; "
            f"mismatches by field: {dict(bad) or 'none'}"
        )
        if example:
            print("    first mismatch:", example)


train = []
for path in sorted(glob.glob(f"{sys.argv[1]}/*.jsonl")):
    with open(path) as f:
        train += [reparse_row(json.loads(line)) for line in f]
audit("training (footage commands)", train)
for path in sys.argv[2:]:
    live = []
    with open(path) as f:
        for line in f:
            live += json.loads(line)["ticks"]
    audit(f"{path} live (Qwen's chosen commands)", live)
