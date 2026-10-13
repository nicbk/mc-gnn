"""System 1's graph for one step: Qwen's nodes routed to and from the controller's nodes.

E5 (features/system2-graph/e5-spec.md, "System 1"; user decisions 2026-10-13).
Qwen writes the task-level graph; System 1 adds, at every step, the DINOv3
patch nodes (``PATCHES``: the frame's 18 × 32 grid of 16-px tokens) and one
action node. The edges joining them:

| Edge | From → to | Who decides |
|---|---|---|
| ``reads`` | every patch → action | always (the skip connection) |
| ``shows`` (or Qwen's type) | every patch → each node Qwen linked from ``vision`` | Qwen |
| ``slot`` | the patches under a lettered slot → its object | Qwen names the slot |
| ``controls`` | every command head → action | always |
| ``informs`` (or Qwen's type) | a node Qwen linked to ``action`` → action | Qwen |
| ``readout`` | any node with no path to the action → action | the fallback |

Direction and manner nodes feed their command head, not the action (their
path runs through it). Qwen's other edges are kept as written. This module
only says which edges exist; turning them into tensors, and the patch and
text features, belong to System 1.

**Patches.** The encoders resize the whole 640×360 frame to 512×288 without
cropping (``mcgnn.features.encoders``), so each patch covers a 20×20-pixel
square of the frame. A slot's patches are those it overlaps by at least
``SLOT_OVERLAP`` of the slot's area: an 18-pixel slot lies on 1 to 4 patches.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mcgnn.graphs.schema import ACTION, VISION, Graph, Node

if TYPE_CHECKING:
    from mcgnn.graphs.slots import Slot

# The encoders' token grid (mcgnn.features.encoders.ROWS, COLS; checked by a test, so this
# module needs no torch).
ROWS, COLS = 18, 32
PATCHES = ROWS * COLS
SLOT_OVERLAP = 0.2  # share of a slot's area a patch must cover to be one of its patches


@dataclass
class System1Graph:
    """One step's graph, by node index into ``nodes`` (Qwen's nodes, beliefs then commands).

    ``edges``: Qwen's edges among its own nodes, ``(from, to, type)``.
    ``vision``: ``(node, type)``: every patch has an edge to ``node``.
    ``slots``: ``(node, patches)``: these patches have a ``slot`` edge to ``node``.
    ``action``: ``(node, type)``: ``node`` has an edge to the action node.
    Every patch also has a ``reads`` edge to the action node (not listed).
    """

    nodes: list[Node]
    edges: list[tuple[int, int, str]] = field(default_factory=list)
    vision: list[tuple[int, str]] = field(default_factory=list)
    slots: list[tuple[int, tuple[int, ...]]] = field(default_factory=list)
    action: list[tuple[int, str]] = field(default_factory=list)


def slot_patches(slot: Slot, width: int, height: int) -> tuple[int, ...]:
    """Indices (row-major) of the patches a slot covers in a ``width`` × ``height`` frame."""
    px, py = width / COLS, height / ROWS  # frame pixels per patch side (20 at 640×360)
    area = slot.size * slot.size
    out = []
    for row in range(int(slot.y // py), min(ROWS, int((slot.y + slot.size) // py) + 1)):
        for col in range(int(slot.x // px), min(COLS, int((slot.x + slot.size) // px) + 1)):
            dx = min(slot.x + slot.size, (col + 1) * px) - max(slot.x, col * px)
            dy = min(slot.y + slot.size, (row + 1) * py) - max(slot.y, row * py)
            if dx > 0 and dy > 0 and dx * dy >= SLOT_OVERLAP * area:
                out.append(row * COLS + col)
    return tuple(out)


def assemble(
    beliefs: Graph, commands: Graph, slots: list[Slot], width: int, height: int
) -> System1Graph:
    """System 1's graph from a tick's belief graph, command subgraph and lettered slots.

    Args:
        beliefs: the belief call's graph, its routing edges to and from
            ``VISION`` and ``ACTION`` included.
        commands: the command call's subgraph (heads, arguments, and links
            from belief nodes into heads): the footage call's in training,
            the choose call's at evaluation.
        slots: the slots lettered on the tick's frame (``slots.slot_closeup``).
        width: that frame's width in pixels.
        height: its height in pixels.
    """
    nodes = [*beliefs.nodes, *commands.nodes]
    index = {n.id: i for i, n in enumerate(nodes)}
    out = System1Graph(nodes)
    action: dict[int, str] = {}  # node → its edge type to the action (one each)
    for a, b, t in [*beliefs.edges, *commands.edges]:
        if a == VISION and b in index:
            out.vision.append((index[b], t))
        elif b == ACTION and a in index:
            action.setdefault(index[a], t)
        elif a in index and b in index:
            out.edges.append((index[a], index[b], t))
    by_label = {s.label: s for s in slots}
    for i, node in enumerate(nodes):
        if node.slot is not None and node.slot in by_label:
            out.slots.append((i, slot_patches(by_label[node.slot], width, height)))
        if node.type == "command":
            action[i] = "controls"  # always, whatever Qwen wrote
    # The fallback: a node from which no path reaches the action gets its own edge.
    reaches = set(action)
    into: dict[int, list[int]] = defaultdict(list)
    for a, b, _ in out.edges:
        into[b].append(a)
    frontier = list(reaches)
    while frontier:
        for a in into[frontier.pop()]:
            if a not in reaches:
                reaches.add(a)
                frontier.append(a)
    for i in range(len(nodes)):
        if i not in reaches:
            action[i] = "readout"
    out.action = sorted(action.items())
    return out
