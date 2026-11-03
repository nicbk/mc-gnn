"""System 1's graphs as arrays: every annotated tick, assembled and indexed for training.

E5 (features/system2-graph/e5-spec.md, "System 1"). The annotation stores one
row per System 2 tick (``graphs.annotate.TickRecord``): Qwen's belief graph,
the footage command subgraph and the slots lettered on the tick's frame.
``build`` assembles each row into System 1's graph (``graphs.assemble``) and
packs every tick into flat arrays with offsets, so a training batch reads a
tick's graph by slicing, without JSON.

**Texts are shared.** Node texts, node types and edge types are open words
(the soft schema), and System 1 embeds them all with the frozen text encoder.
``GraphTable.texts`` lists each distinct string once; every array refers to
it by index, so the encoder runs once per string over the whole annotation.

**Steps, not ticks.** System 1 acts every decision step (4 frames); System 2
answers every ``period`` steps and its graph is held in between, as at
evaluation. ``step_ticks`` gives each step of a clip the row of the tick that
holds then. A tick whose belief answer was invalid has no graph (the
annotation keeps none); by default the clip's previous valid graph is held
instead, which is what evaluation does when an answer fails, and a clip whose
first answer failed has no graph (-1) until one succeeds.

Index conventions: node indices in ``edges``, ``vision``, ``action`` and
``slot_node`` are local to their tick (0 … its node count - 1); patches are
row-major indices into the encoder's 18 × 32 grid (``assemble.PATCHES``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from mcgnn.graphs.assemble import assemble
from mcgnn.graphs.json_document import token_graph
from mcgnn.graphs.schema import Graph
from mcgnn.graphs.slots import Slot
from mcgnn.graphs.structure import ENCODING_DIM, PATH_EDGES
from mcgnn.graphs.views import is_json
from mcgnn.graphs.views import view as graph_view
from mcgnn.text_embedding import document_tokens

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

FRAME_WIDTH, FRAME_HEIGHT = 640, 360  # the recorded frame the slots are measured on
NODE_KINDS = ("belief", "command")  # which call wrote a node (``node_kind``)

Int = npt.NDArray[np.int64]


# The fields only a table built with ``structure=True`` fills (``add_structure``).
STRUCTURE_FIELDS = (
    "structure",
    "tok_ptr",
    "enc_node",
    "pair_ptr",
    "enc_distance",
    "enc_direction",
    "enc_path",
)


@dataclass
class GraphTable:
    """Every tick's System 1 graph, packed. ``T`` ticks, ``N`` nodes in all, etc.

    Per tick (length ``T``): ``clip_ids``, ``steps``, ``valid`` (the belief
    answer was valid). Each ``*_ptr`` is ``(T + 1,)``: tick ``t``'s items are
    ``[ptr[t], ptr[t + 1])`` of its arrays.

    - nodes: ``node_text``, ``node_type`` (indices into ``texts``),
      ``node_kind`` (index into ``NODE_KINDS``);
    - ``edges`` ``(E, 3)``: from, to (local nodes), type (text index): Qwen's
      edges among its own nodes;
    - ``vision`` ``(V, 2)``: node, type: every patch has an edge to node;
    - ``action`` ``(A, 2)``: node, type: node has an edge to the action node
      (``controls`` for command heads, ``readout`` for the fallback);
    - slots: ``slot_node`` ``(S,)`` and, per slot link, its patches in
      ``slot_patches`` (``slot_patch_ptr`` ``(S + 1,)``).
    """

    texts: list[str]
    clip_ids: list[str]
    steps: Int
    valid: npt.NDArray[np.bool_]
    node_ptr: Int
    node_text: Int
    node_type: Int
    node_kind: Int
    edge_ptr: Int
    edges: Int
    vision_ptr: Int
    vision: Int
    action_ptr: Int
    action: Int
    slot_ptr: Int
    slot_node: Int
    slot_patch_ptr: Int
    slot_patches: Int
    view: str = "full"  # the part of each tick's graph packed (``graphs.views``)
    # Experiment 5's structural encodings of each tick's token graph (``graphs.structure``),
    # present when built with ``structure=True`` (empty otherwise, and in every table saved
    # before them). Per tick ``t`` with ``n_t`` tokens: rows ``[tok_ptr[t], tok_ptr[t + 1])``
    # of ``enc_node`` ``(Σ n_t, ENCODING_DIM)``, and the ``n_t × n_t`` pairs, row-major,
    # ``[pair_ptr[t], pair_ptr[t + 1])`` of ``enc_distance``, ``enc_direction`` (int8) and
    # ``enc_path`` ``(Σ n_t², PATH_EDGES)`` int16.
    structure: bool = False
    tok_ptr: Int = field(default_factory=lambda: np.zeros(1, np.int64))
    enc_node: npt.NDArray[np.float16] = field(
        default_factory=lambda: np.zeros((0, ENCODING_DIM), np.float16)
    )
    pair_ptr: Int = field(default_factory=lambda: np.zeros(1, np.int64))
    enc_distance: npt.NDArray[np.int8] = field(default_factory=lambda: np.zeros(0, np.int8))
    enc_direction: npt.NDArray[np.int8] = field(default_factory=lambda: np.zeros(0, np.int8))
    enc_path: npt.NDArray[np.int16] = field(
        default_factory=lambda: np.zeros((0, PATH_EDGES), np.int16)
    )

    @cached_property
    def clip_rows(self) -> dict[str, list[int]]:
        """Each clip's tick rows, in step order (rows are sorted by clip, then step)."""
        out: dict[str, list[int]] = {}
        for t, clip_id in enumerate(self.clip_ids):
            out.setdefault(clip_id, []).append(t)
        return out

    def tick(self, t: int) -> dict[str, Int]:
        """Tick ``t``'s arrays (local node indices), for checks and small tools."""

        def part(ptr: Int, values: Int) -> Int:
            return values[ptr[t] : ptr[t + 1]]

        slots = range(self.slot_ptr[t], self.slot_ptr[t + 1])
        return {
            "node_text": part(self.node_ptr, self.node_text),
            "node_type": part(self.node_ptr, self.node_type),
            "node_kind": part(self.node_ptr, self.node_kind),
            "edges": part(self.edge_ptr, self.edges),
            "vision": part(self.vision_ptr, self.vision),
            "action": part(self.action_ptr, self.action),
            "slot_node": part(self.slot_ptr, self.slot_node),
            "slot_patches": [
                self.slot_patches[self.slot_patch_ptr[s] : self.slot_patch_ptr[s + 1]]
                for s in slots
            ],
        }

    def save(self, path: Path) -> None:
        """Write the table as one ``.npz`` (texts and clip ids as string arrays)."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        arrays["texts"] = np.array(self.texts, dtype=object).astype(str)
        arrays["clip_ids"] = np.array(self.clip_ids).astype(str)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> GraphTable:
        """Read a table written by ``save``."""
        with np.load(path) as z:
            values: dict[str, Any] = {name: z[name] for name in z.files}
        values["texts"] = [str(t) for t in values["texts"]]
        values["clip_ids"] = [str(c) for c in values["clip_ids"]]
        values["view"] = str(values.get("view", "full"))  # tables saved before views: full
        values["structure"] = bool(values.get("structure", False))  # tables before encodings
        return cls(**values)


class _Texts:
    """Index of distinct strings, in first-seen order."""

    def __init__(self) -> None:
        self.index: dict[str, int] = {}

    def __call__(self, text: str) -> int:
        return self.index.setdefault(text, len(self.index))


def build(
    rows: Iterable[dict[str, Any]], view: str = "full", structure: bool = False
) -> GraphTable:
    """Assemble and pack annotation rows (``TickRecord.to_json``), sorted by (clip, step).

    ``structure``: also store each tick's structural encodings (experiment 5,
    ``graphs.structure``), computed on its token graph after packing.

    The footage subgraph is the training commands (``row["written"]``); the
    slots are the tick's own (``row["slots"]``, frame pixels). ``view``: which
    part of each tick's graph System 1 reads (``graphs.views.GRAPH_VIEWS``); a
    JSON view packs each tick's document tokens as its nodes, in order, with
    no edges (``graphs.json_document``), and ``texts`` then holds token strings.
    """
    ordered = sorted(rows, key=lambda r: (r["clip_id"], r["step"]))
    texts = _Texts()
    out: dict[str, list[Any]] = {
        k: []
        for k in (
            "node_text", "node_type", "node_kind", "edges", "vision", "action",
            "slot_node", "slot_patches",
        )
    }  # fmt: skip
    ptrs: dict[str, list[int]] = {k: [0] for k in ("node", "edge", "vision", "action", "slot")}
    slot_patch_ptr = [0]
    for row in ordered:
        beliefs, commands = graph_view(
            Graph.from_json(row["belief"]), Graph.from_json(row["written"]), view
        )
        slots = [Slot(label, x, y, size) for label, x, y, size in row["slots"]]
        g = assemble(beliefs, commands, slots, FRAME_WIDTH, FRAME_HEIGHT)
        n_beliefs = len(beliefs.nodes)  # beliefs come first: kind 0, then commands: kind 1
        if is_json(view):  # the graph as one JSON document's tokens (experiment 4)
            g = token_graph(g, document_tokens)
            n_beliefs = len(g.nodes)  # a token has no kind of its own: all are kind 0
        for i, node in enumerate(g.nodes):
            out["node_text"].append(texts(node.text))
            out["node_type"].append(texts(node.type))
            out["node_kind"].append(0 if i < n_beliefs else 1)
        out["edges"] += [(a, b, texts(t)) for a, b, t in g.edges]
        out["vision"] += [(n, texts(t)) for n, t in g.vision]
        out["action"] += [(n, texts(t)) for n, t in g.action]
        for node, patches in g.slots:
            out["slot_node"].append(node)
            out["slot_patches"] += patches
            slot_patch_ptr.append(slot_patch_ptr[-1] + len(patches))
        for key, items in (("node", g.nodes), ("edge", g.edges), ("vision", g.vision),
                           ("action", g.action), ("slot", g.slots)):  # fmt: skip
            ptrs[key].append(ptrs[key][-1] + len(items))

    def ints(values: list[Any], width: int | None = None) -> Int:
        shape = (len(values), width) if width else (len(values),)
        return np.array(values, dtype=np.int64).reshape(shape)

    table = GraphTable(
        texts=list(texts.index),
        clip_ids=[r["clip_id"] for r in ordered],
        steps=ints([r["step"] for r in ordered]),
        valid=np.array([bool(r["belief_valid"]) for r in ordered]),
        node_ptr=ints(ptrs["node"]),
        node_text=ints(out["node_text"]),
        node_type=ints(out["node_type"]),
        node_kind=ints(out["node_kind"]),
        edge_ptr=ints(ptrs["edge"]),
        edges=ints(out["edges"], 3),
        vision_ptr=ints(ptrs["vision"]),
        vision=ints(out["vision"], 2),
        action_ptr=ints(ptrs["action"]),
        action=ints(out["action"], 2),
        slot_ptr=ints(ptrs["slot"]),
        slot_node=ints(out["slot_node"]),
        slot_patch_ptr=ints(slot_patch_ptr),
        slot_patches=ints(out["slot_patches"]),
        view=view,
    )
    if structure:
        add_structure(table)
    return table


def add_structure(table: GraphTable) -> None:
    """Compute and store every tick's structural encodings in ``table``, in place."""
    from mcgnn.graphs import structure as st

    parts: dict[str, list[np.ndarray]] = {"node": [], "distance": [], "direction": [], "path": []}
    tok_ptr, pair_ptr = [0], [0]
    for t in range(len(table.clip_ids)):
        enc = tick_encodings(table, t)
        n = len(enc.node)
        parts["node"].append(enc.node.astype(np.float16))
        parts["distance"].append(enc.distance.reshape(-1))
        parts["direction"].append(enc.direction.reshape(-1))
        parts["path"].append(enc.path.reshape(-1, st.PATH_EDGES))
        tok_ptr.append(tok_ptr[-1] + n)
        pair_ptr.append(pair_ptr[-1] + n * n)
    table.structure = True
    table.tok_ptr = np.array(tok_ptr, dtype=np.int64)
    table.pair_ptr = np.array(pair_ptr, dtype=np.int64)
    if parts["node"]:
        table.enc_node = np.concatenate(parts["node"])
        table.enc_distance = np.concatenate(parts["distance"])
        table.enc_direction = np.concatenate(parts["direction"])
        table.enc_path = np.concatenate(parts["path"])


def tick_encodings(table: GraphTable, t: int) -> Any:
    """Tick ``t``'s token graph and its encodings (``graphs.structure.encode``)."""
    from mcgnn.graphs import structure as st

    x = table.tick(t)
    pairs, _ = st.incidence(
        len(x["node_text"]), x["edges"], x["vision"], x["slot_node"], x["action"]
    )
    return st.encode(len(x["node_text"]), pairs)


def step_ticks(
    table: GraphTable, clip_id: str, n_steps: int, period: int, hold_invalid: bool = True
) -> Int:
    """``(n_steps,)`` int64: per decision step of a clip, its graph's tick row (-1: none).

    Step ``s`` reads the tick at step ``period * (s // period)``. With
    ``hold_invalid``, a tick whose belief answer was invalid is replaced by
    the clip's latest valid tick before it (-1 if there is none yet).

    Raises:
        ValueError: the table does not hold exactly the clip's ticks
            ``0, period, …`` below ``n_steps`` (the annotation and the
            extraction disagree about the clip).
    """
    rows = table.clip_rows.get(clip_id, [])
    steps = [int(table.steps[t]) for t in rows]
    if steps != list(range(0, n_steps, period)):
        raise ValueError(f"{clip_id}: ticks at steps {steps}, expected 0, {period}, … < {n_steps}")
    held: list[int] = []
    latest = -1
    for t in rows:
        if table.valid[t] or not hold_invalid:
            latest = t
        held.append(latest)
    return np.array([held[s // period] for s in range(n_steps)], dtype=np.int64)
