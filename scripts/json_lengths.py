"""How many tokens the JSON arm reads per tick: document lengths over a graph table (free).

The proposal's experiment 4 (``mcgnn.graphs.json_document``) feeds a plain
transformer one token per node, so the document length sets its cost and
its positional table (``json_document.MAX_TOKENS``). This rebuilds every
tick's assembled graph from a stored table (``graphs.npz`` of the full or
commands view), writes its document in the chosen form (triples) and in the
form with keys, and prints the token counts of both (each with the summary token the
tokenizer appends, as the JSON arm reads it).

    python scripts/json_lengths.py path/to/graphs.npz [--every 10]

Reads a local file only; nothing is launched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mcgnn.graphs.assemble import System1Graph
from mcgnn.graphs.json_document import ACTION, SCREEN, document, label
from mcgnn.graphs.schema import Node
from mcgnn.graphs.tensors import GraphTable
from mcgnn.text_embedding import document_tokens


def tick_graph(table: GraphTable, t: int) -> System1Graph:
    """Tick ``t`` of a packed table as the assembled graph it was packed from."""
    x, texts = table.tick(t), table.texts
    nodes = [
        Node(f"n{i}", texts[k], texts[s])
        for i, (s, k) in enumerate(zip(x["node_text"], x["node_type"], strict=True))
    ]
    return System1Graph(
        nodes,
        edges=[(int(a), int(b), texts[k]) for a, b, k in x["edges"]],
        vision=[(int(n), texts[k]) for n, k in x["vision"]],
        action=[(int(n), texts[k]) for n, k in x["action"]],
    )


def keyed_document(graph: System1Graph) -> str:
    """The same transitions as objects with keys, the form not chosen (for comparison)."""
    names = [label(n) for n in graph.nodes]
    items = [{"from": names[a], "edge": t, "to": names[b]} for a, b, t in graph.edges]
    items += [{"from": SCREEN, "edge": t, "to": names[n]} for n, t in graph.vision]
    items += [{"from": names[n], "edge": t, "to": ACTION} for n, t in graph.action]
    return json.dumps(items, ensure_ascii=False)


def describe(counts: list[int]) -> str:
    """Mean, median, 99th percentile and maximum."""
    a = np.array(counts)
    return (
        f"mean {a.mean():.0f}, median {np.median(a):.0f}, "
        f"99th {np.percentile(a, 99):.0f}, max {a.max()}"
    )


def main() -> None:
    """Print the token counts of every ``--every``-th tick that has nodes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", type=Path, help="a graph table's graphs.npz")
    parser.add_argument("--every", type=int, default=1, help="read every n-th tick only")
    args = parser.parse_args()
    table = GraphTable.load(args.table)
    triples, keyed = [], []
    for t in range(0, len(table.steps), args.every):
        graph = tick_graph(table, t)
        if not graph.nodes:
            continue
        triples.append(len(document_tokens(document(graph))))
        keyed.append(len(document_tokens(keyed_document(graph))))
    print(f"view {table.view}: {len(triples)} ticks with a graph")
    print(f"  triples (chosen): {describe(triples)}")
    print(f"  objects with keys: {describe(keyed)}")


if __name__ == "__main__":
    main()
