"""Command subgraphs: the fixed vocabulary, and what the player did, from the labels.

E5 (features/system2-graph/e5-design.md). A command is a ``command`` head
node with ``direction`` and ``manner`` argument nodes, joined by fixed edges
(``direction_of``, ``manner_of``):

    "turn camera" ← "left" (direction_of), "turn camera" ← "fast" (manner_of)

The words are shared across heads ("left" for the camera, walking and the
menu cursor), so what System 1 learns about one combination can carry over
to another. Only some heads take arguments (``HEAD_ARGUMENTS``): a camera
turn has a direction and a manner, "attack" has neither.

**Qwen writes the commands, in training too** (user, corrected 2026-10-13):
in training it watches the next second of footage and writes what the player
did; at evaluation it chooses from the frames up to now. Both come from the
same writer, so System 1 sees the same kind of commands in both.

**The labels as the game's record.** ``clip_commands`` reads what the player
did over steps ``t … t + period - 1`` from the extracted labels. In training
these are given to Qwen's footage call as the game's record of keys and
mouse (user, 2026-10-13, after stage 1 showed Qwen cannot read them from
frames): the facts come from the labels, the wording and links from Qwen.
``channels`` reduces both these and Qwen's commands to coarse per-action
channels (``mcgnn.graphs.tracking``) to measure whether Qwen's commands
follow the record. ``clip_commands`` is checked on known action arrays in
``tests/test_graphs.py``.

Thresholds (degrees and shares of the period's ticks):

- camera, or the menu cursor when a menu is open at the tick: an axis whose
  net move is at least ``TURN_DEG`` (15°, as ``mcgnn.instructions``) gives a
  direction; the larger axis sets the manner: under ``SLOW_DEG`` "slow", at
  least ``FAST_DEG`` "fast", else none. On the calibration clips 37% of 1 s
  windows turn at least 30° and 15% at least 60° (status.md, 2026-10-12);
- walking: a movement key held on at least ``HOLD_SHARE`` of the ticks;
- attack: held on at least ``mcgnn.instructions.ATTACK_SHARE`` (outside
  menus), any press inside a menu ("click");
- sneak: held on at least ``HOLD_SHARE``; jump, sprint, use, drop, hotbar and
  inventory keys: pressed on any tick.

The menu cursor uses the same degree thresholds as the camera. The cursor
moves in the camera action's units; whether they suit it is a stage-1 review
item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.graphs.schema import Graph, Node
from mcgnn.instructions import ATTACK_SHARE, TURN_DEG

if TYPE_CHECKING:
    import numpy.typing as npt

SLOW_DEG = 30.0
FAST_DEG = 60.0
HOLD_SHARE = 0.5

# The hotbar's slots, left to right, by the letters Qwen sees on them (user, 2026-10-13:
# letters, which no stack count looks like; ``mcgnn.graphs.slots`` letters them the same).
HOTBAR_LETTERS = tuple("ABCDEFGHI")

HEADS = (
    "turn camera", "move cursor", "walk", "jump", "sneak", "sprint", "attack", "use",
    "drop", "click", "right click", "open inventory", "close inventory",
    *(f"select hotbar {letter}" for letter in HOTBAR_LETTERS),
)  # fmt: skip
DIRECTIONS = ("left", "right", "up", "down", "forward", "back")
MANNERS = ("slow", "fast")
VOCABULARY = HEADS + DIRECTIONS + MANNERS  # every text a command subgraph may contain
TYPE_VOCABULARY = {"command": HEADS, "direction": DIRECTIONS, "manner": MANNERS}
# Heads that act on a menu; the labels use them only while a menu is open (``period_commands``).
MENU_HEADS = ("move cursor", "click", "right click", "close inventory")
# What a head means where the word alone misleads (stage 1: Qwen chose "right click" to mine).
HEAD_MEANINGS = {
    "attack": "hit or mine: the left mouse button",
    "use": "use or place the held item: the right mouse button",
    "click": "left click a slot",
    "right click": "right click a slot",
}

_TURN = ("left", "right", "up", "down")
# The arguments each head takes: (directions, whether it takes a manner). Heads not
# listed take none. The labels' commands (``period_commands``) keep to this too.
HEAD_ARGUMENTS: dict[str, tuple[tuple[str, ...], bool]] = {
    "turn camera": (_TURN, True),
    "move cursor": (_TURN, True),
    "walk": (("forward", "back", "left", "right"), False),
}


def allowed_arguments(head: str) -> tuple[tuple[str, ...], bool]:
    """The directions ``head`` takes, and whether it takes a manner."""
    return HEAD_ARGUMENTS.get(head, ((), False))


_WALK = {"forward": "forward", "back": "back", "left": "left", "right": "right"}


@dataclass(frozen=True)
class Command:
    """One command: a head from ``HEADS`` with its direction and manner arguments."""

    head: str
    directions: tuple[str, ...] = ()
    manner: str | None = None

    def __post_init__(self) -> None:
        """Reject anything outside the vocabulary."""
        if self.head not in HEADS:
            raise ValueError(f"unknown command head {self.head!r}")
        if any(d not in DIRECTIONS for d in self.directions):
            raise ValueError(f"unknown direction in {self.directions}")
        if self.manner is not None and self.manner not in MANNERS:
            raise ValueError(f"unknown manner {self.manner!r}")
        directions, takes_manner = allowed_arguments(self.head)
        if any(d not in directions for d in self.directions):
            raise ValueError(f"{self.head!r} does not take the direction(s) {self.directions}")
        if self.manner is not None and not takes_manner:
            raise ValueError(f"{self.head!r} does not take a manner")

    def to_json(self) -> list[Any]:
        """``[head, [directions], manner]``, as stored (``from_json`` reads it back)."""
        return [self.head, list(self.directions), self.manner]

    @classmethod
    def from_json(cls, value: list[Any]) -> Command:
        """The command ``to_json`` stored."""
        head, directions, manner = value
        return cls(head, tuple(directions), manner)

    def phrase(self) -> str:
        """The command as one line of text (for review sheets and prompts)."""
        return " ".join([self.head, *self.directions, *([self.manner] if self.manner else [])])


@cache
def key_masks() -> dict[str, npt.NDArray[np.bool_]]:
    """``(8641,)`` bool per key: which VPT button classes hold it.

    Keys: forward, back, left, right, jump, sneak, sprint, attack, use, drop,
    hotbar.1 … hotbar.9, and inventory (VPT gives the inventory key a class
    of its own).
    """
    from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping

    from mcgnn.camera import N_BINS

    combos = CameraHierarchicalMapping(n_camera_bins=N_BINS).BUTTONS_IDX_TO_COMBINATION
    rows = [combos[i] for i in range(len(combos))]
    names = ["forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use"]
    names += ["drop", *(f"hotbar.{k}" for k in range(1, 10))]
    masks = {k: np.array([isinstance(c, tuple) and k in c for c in rows]) for k in names}
    masks["inventory"] = np.array([c == "inventory" for c in rows])
    return masks


def _turn(pitch: float, yaw: float) -> tuple[tuple[str, ...], str | None]:
    """Directions and manner of a net move (degrees; negative pitch looks up)."""
    directions = []
    if abs(yaw) >= TURN_DEG:
        directions.append("left" if yaw < 0 else "right")
    if abs(pitch) >= TURN_DEG:
        directions.append("up" if pitch < 0 else "down")
    if not directions:
        return (), None
    size = max(abs(pitch), abs(yaw))
    manner = "slow" if size < SLOW_DEG else "fast" if size >= FAST_DEG else None
    return tuple(directions), manner


def period_commands(
    buttons: npt.NDArray[np.integer],
    camera_deg: npt.NDArray[np.floating],
    menu_open: bool,
) -> list[Command]:
    """The commands for one period of the player's actions.

    Args:
        buttons: ``(steps, ticks)`` VPT button classes of the period.
        camera_deg: ``(steps, ticks, 2)`` [pitch, yaw] degrees of the period.
        menu_open: whether a menu is open at the period's first step.

    Returns:
        The commands, in ``HEADS`` order; empty if the player did nothing
        that passes a threshold.
    """
    masks = key_masks()
    b = np.asarray(buttons, dtype=np.int64).reshape(-1)
    share = {k: float(m[b].mean()) for k, m in masks.items()}
    pressed = {k: bool(m[b].any()) for k, m in masks.items()}
    pitch, yaw = (float(v) for v in np.asarray(camera_deg, dtype=np.float64).sum((0, 1)))
    out: list[Command] = []
    directions, manner = _turn(pitch, yaw)
    if directions:
        out.append(Command("move cursor" if menu_open else "turn camera", directions, manner))
    if not menu_open:
        walk = tuple(
            _WALK[k] for k in ("forward", "back", "left", "right") if share[k] >= HOLD_SHARE
        )
        if walk:
            out.append(Command("walk", walk))
        if pressed["jump"]:
            out.append(Command("jump"))
        if share["sneak"] >= HOLD_SHARE:
            out.append(Command("sneak"))
        if pressed["sprint"]:
            out.append(Command("sprint"))
        if share["attack"] >= ATTACK_SHARE:
            out.append(Command("attack"))
        if pressed["use"]:
            out.append(Command("use"))
        if pressed["drop"]:
            out.append(Command("drop"))
    else:
        if pressed["attack"]:
            out.append(Command("click"))
        if pressed["use"]:
            out.append(Command("right click"))
    if pressed["inventory"]:
        out.append(Command("close inventory" if menu_open else "open inventory"))
    out += [
        Command(f"select hotbar {letter}")
        for k, letter in enumerate(HOTBAR_LETTERS, start=1)
        if pressed[f"hotbar.{k}"]
    ]
    return out


@dataclass
class ClipCommands:
    """A clip's training commands: ``ticks[i]`` are the commands at step ``steps[i]``."""

    steps: list[int] = field(default_factory=list)
    ticks: list[list[Command]] = field(default_factory=list)


def clip_commands(
    buttons: npt.NDArray[np.integer],
    camera_deg: npt.NDArray[np.floating],
    gui_open: npt.NDArray[np.integer],
    period: int,
) -> ClipCommands:
    """Hindsight commands at each System 2 tick of a clip (steps ``0, period, …``).

    Args:
        buttons: ``(S, ticks)`` VPT button classes per step.
        camera_deg: ``(S, ticks, 2)`` degrees per step and tick.
        gui_open: ``(S,)`` whether a menu is open at each step.
        period: steps per System 2 tick.

    Returns:
        The commands of the next ``period`` steps (fewer at the clip's end)
        at every tick.
    """
    out = ClipCommands()
    for start in range(0, len(buttons), period):
        window = slice(start, start + period)
        out.steps.append(start)
        out.ticks.append(
            period_commands(buttons[window], camera_deg[window], bool(gui_open[start]))
        )
    return out


def command_graph(commands: list[Command], prefix: str = "c") -> Graph:
    """Commands as a subgraph: head and argument nodes, joined by the fixed edges.

    Node ids are ``<prefix><n>`` in order, so the same commands always give
    the same graph.
    """
    graph = Graph()
    n = 0

    def node(ntype: str, text: str) -> str:
        nonlocal n
        n += 1
        graph.nodes.append(Node(f"{prefix}{n}", ntype, text))
        return f"{prefix}{n}"

    for command in commands:
        head = node("command", command.head)
        for d in command.directions:
            graph.edges.append((node("direction", d), head, "direction_of"))
        if command.manner:
            graph.edges.append((node("manner", command.manner), head, "manner_of"))
    return graph


def parse_command_graph(graph: Graph) -> tuple[list[Command], list[str]]:
    """The commands a command subgraph spells out, and anything outside the vocabulary.

    Used on Qwen's commands (from footage, or chosen), so they can be reduced
    to ``channels`` and compared with what the player did.
    """
    problems: list[str] = []
    args: dict[str, tuple[list[str], list[str]]] = {
        n.id: ([], []) for n in graph.nodes if n.type == "command"
    }
    texts = {n.id: n.text for n in graph.nodes}
    for a, b, t in graph.edges:
        if b in args and t == "direction_of":
            args[b][0].append(texts[a])
        elif b in args and t == "manner_of":
            args[b][1].append(texts[a])
    commands = []
    for head_id, (directions, manners) in args.items():
        try:
            commands.append(
                Command(texts[head_id], tuple(directions), manners[0] if manners else None)
            )
        except ValueError as e:
            problems.append(str(e))
    return commands, problems


# Coarse per-action channels for measuring whether commands track what the player did
# (``mcgnn.graphs.tracking``). Each maps a tick's commands to one label. The mouse and
# its buttons are compared whether a menu is open or not ("click" is the attack
# button, "move cursor" the camera's mouse), so a menu misjudged by one side does not
# count as a different action.
CHANNELS: dict[str, tuple[str, ...]] = {
    "camera_x": ("left", "right", "none"),
    "camera_y": ("up", "down", "none"),
    "forward": ("yes", "no"),
    "attack": ("yes", "no"),
    "use": ("yes", "no"),
    "jump": ("yes", "no"),
    "inventory": ("yes", "no"),
}


def channels(commands: list[Command]) -> dict[str, str]:
    """One label per ``CHANNELS`` entry for a tick's commands.

    A camera axis given both ways (e.g. "left" and "right") is "none".
    """
    mouse = [c for c in commands if c.head in ("turn camera", "move cursor")]
    turned = {d for c in mouse for d in c.directions}
    heads = {c.head for c in commands}

    def axis(a: str, b: str) -> str:
        if (a in turned) == (b in turned):
            return "none"
        return a if a in turned else b

    def yes(present: bool) -> str:
        return "yes" if present else "no"

    return {
        "camera_x": axis("left", "right"),
        "camera_y": axis("up", "down"),
        "forward": yes(any(c.head == "walk" and "forward" in c.directions for c in commands)),
        "attack": yes(bool(heads & {"attack", "click"})),
        "use": yes(bool(heads & {"use", "right click"})),
        "jump": yes("jump" in heads),
        "inventory": yes(bool(heads & {"open inventory", "close inventory"})),
    }
