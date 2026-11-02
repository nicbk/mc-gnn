"""Raw VPT ticks → GameWAM's per-frame action, state, null flag and events.

This reproduces, rule for rule, how GameWAM turned the OpenAI VPT contractor
``.jsonl`` files into its ``vpt_event`` clips. Source: GameWAM's
``scripts/datasets/minecraft/converters/vpt.py`` and ``vpt_event.py``,
``src/gamewam/envs/minecraft/action_space.py`` and ``observations/state.py``,
and ``converters/state_tracking.py`` (github.com/yunncheng/GameWAM, commit
e3a3d29a, Apache-2.0), run with the options of its ``convert_vpt_event.sh``
(``--skip_null_actions --win_len 96 --bias 8``). The check against GameWAM's
own parquet files is ``scripts/check_vpt_windows.py``.

One raw tick (one ``.jsonl`` line, one video frame at 20 Hz) becomes:

- ``action``: ``(22,)`` float32 in GameWAM's layout (``mcgnn.actions``):
  ``[camera_pitch, camera_yaw]`` in degrees (mouse ``dy``, ``dx`` × 360/2400),
  then the 20 binary keys of ``GAMEWAM_BINARY_KEYS`` as 0.0/1.0.
- ``state``: ``(6,)`` float32 ``[pitch, yaw, cursor_x, cursor_y,
  current_hotbar, is_gui_open]``: pitch and yaw in degrees as recorded (yaw is
  not wrapped), the cursor in pixels of the 640×360 frame (only while a menu is
  open), the hotbar slot 0–8 *before* this tick's action, the menu flag 0/1.
- ``state_valid``: ``(6,)`` bool, which state fields are meaningful.
- ``is_null``: no key, no attack/use button and no mouse movement.
- ``events``: the game events GameWAM detects at this tick (stat counters that
  increased) and keeps (meaningful families, a known key, late enough in the
  segment for a full clip). Their frames are never dropped as null frames.
- ``cursor_px``: where GameWAM draws the menu cursor on this frame, if anywhere.

The converter is stateful (the stuck-attack workaround, the hotbar carried
forward, the previous stat counters), so ticks must be fed in order from the
first tick of the segment.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from mcgnn.actions import GAMEWAM_ACTION_DIM, GAMEWAM_BINARY_KEYS

# GameWAM's vpt_event options (convert_vpt_event.sh): a clip is WIN_LEN kept
# frames whose last frame lies BIAS kept frames after the event.
GAMEWAM_WIN_LEN = 96
GAMEWAM_BIAS = 8
# An event is kept only if a full clip fits before it in the raw segment:
# frame + 1 + BIAS - WIN_LEN >= 0 (vpt_event.filter_jsonl_events).
MIN_EVENT_FRAME = GAMEWAM_WIN_LEN - 1 - GAMEWAM_BIAS  # 87

# One mouse unit of dx/dy is 360/2400 degrees of camera rotation (VPT's own
# data loader and GameWAM's CAMERA_SCALER).
CAMERA_DEGREES_PER_MOUSE_UNIT = 360.0 / 2400.0
# VPT records mouse.x/y in the recorder's 1280×720 window; frames are 640×360.
MOUSE_SCREEN_SIZE = (1280.0, 720.0)
FRAME_SIZE = (640, 360)  # (width, height) pixels; GameWAM's cursor reference size

# VPT keyboard keys → GameWAM action keys. ESC means "inventory" while a menu
# is open; otherwise ESC and swapHands (f) are not in GameWAM's action space
# and are dropped, and they do not make a tick non-null.
KEYBOARD_TO_ACTION: dict[str, str] = {
    "key.keyboard.escape": "ESC",
    "key.keyboard.s": "back",
    "key.keyboard.q": "drop",
    "key.keyboard.w": "forward",
    **{f"key.keyboard.{i}": f"hotbar.{i}" for i in range(1, 10)},
    "key.keyboard.e": "inventory",
    "key.keyboard.space": "jump",
    "key.keyboard.a": "left",
    "key.keyboard.d": "right",
    "key.keyboard.left.shift": "sneak",
    "key.keyboard.left.control": "sprint",
    "key.keyboard.f": "swapHands",
}
_ACTION_INDEX = {key: 2 + i for i, key in enumerate(GAMEWAM_BINARY_KEYS)}

# State layout (GameWAM observations/state.py FIELD_NAMES).
PITCH, YAW, CURSOR_X, CURSOR_Y, HOTBAR, GUI_OPEN = range(6)
STATE_DIM = 6

# Event gates (vpt_event.py): stat families kept, and the "custom" stats kept.
_STAT_FAMILIES = {
    "minecraft.mine_block": "mine_block",
    "minecraft.kill_entity": "kill_entity",
    "minecraft.craft_item": "craft_item",
    "minecraft.use_item": "use_item",
    "minecraft.pickup": "pickup",
    "minecraft.drop": "drop",
    "minecraft.custom": "custom",
}
_MEANINGFUL_FAMILIES = frozenset(
    {"mine_block", "kill_entity", "craft_item", "use_item", "pickup", "drop"}
)
_MEANINGFUL_CUSTOM = frozenset(
    {
        "animals_bred", "bell_ring", "damage_absorbed", "damage_blocked_by_shield",
        "damage_dealt", "damage_resisted", "damage_taken", "deaths", "eat_cake_slice",
        "enchant_item", "fill_cauldron", "fish_caught", "inspect_dispenser",
        "inspect_dropper", "inspect_hopper", "mob_kills", "open_barrel", "open_chest",
        "open_enderchest", "open_shulker_box", "play_noteblock", "pot_flower",
        "raid_trigger", "raid_win", "sleep_in_bed", "talked_to_villager", "target_hit",
        "traded_with_villager", "trigger_trapped_chest", "tune_noteblock", "use_cauldron",
    }
)  # fmt: skip

_EVENT_KEYS_FILE = Path(__file__).parent / "assets" / "gamewam_event_keys.json"


def load_event_keys() -> frozenset[str]:
    """GameWAM's known event keys (its ``event_description.json``, keys only)."""
    return frozenset(json.loads(_EVENT_KEYS_FILE.read_text())["keys"])


class ConvertedTick(NamedTuple):
    """One raw tick in GameWAM's terms (see the module docstring)."""

    action: npt.NDArray[np.float32]  # (22,)
    state: npt.NDArray[np.float32]  # (6,)
    state_valid: npt.NDArray[np.bool_]  # (6,)
    is_null: bool
    events: tuple[str, ...]  # kept event keys detected at this tick
    cursor_px: tuple[int, int] | None  # (x, y) of the cursor's top-left pixel


@dataclass
class TickConverter:
    """Converts a segment's ticks one by one, in order from its first tick.

    Attributes:
        event_keys: event keys GameWAM knows; others are not kept.
    """

    event_keys: frozenset[str] = field(default_factory=load_event_keys)
    _frame: int = 0
    _attack_is_stuck: bool = False
    _known_hotbar: int | None = None
    _previous_stats: dict[str, float] = field(default_factory=dict)

    def step(self, raw: dict[str, Any]) -> ConvertedTick:
        """Convert the next tick of the segment (a parsed ``.jsonl`` line)."""
        gui_open = _gui_open(raw)
        action, is_null, hotbar_key = self._action(raw, gui_open)
        cursor = _cursor_in_frame(raw, gui_open)
        state, valid = self._state(raw, gui_open, cursor, hotbar_key)
        events = self._events(raw)
        cursor_px = None if cursor is None else (int(cursor[0]), int(cursor[1]))
        self._frame += 1
        return ConvertedTick(action, state, valid, is_null, events, cursor_px)

    def _action(
        self, raw: dict[str, Any], gui_open: bool
    ) -> tuple[npt.NDArray[np.float32], bool, int | None]:
        """GameWAM's ``_json_action_to_env_action`` + ``action_to_vector``.

        Returns the 22-D vector, the null flag and the first hotbar slot whose
        key is held (0-based), which the state tracker uses.
        """
        mouse = raw.get("mouse", {})
        buttons = list(mouse.get("buttons", []))
        new_buttons = mouse.get("newButtons", [])
        # VPT recorder bug (as in OpenAI's data_loader.py): if the first tick
        # reports attack as newly pressed, attack is "stuck" and ignored until
        # it is freshly pressed again.
        if self._frame == 0:
            if new_buttons == [0]:
                self._attack_is_stuck = True
        elif self._attack_is_stuck and 0 in new_buttons:
            self._attack_is_stuck = False
        if self._attack_is_stuck:
            buttons = [b for b in buttons if b != 0]

        vector = np.zeros(GAMEWAM_ACTION_DIM, dtype=np.float32)
        is_null = True
        for key in raw.get("keyboard", {}).get("keys", []):
            mapped = KEYBOARD_TO_ACTION.get(key)
            if mapped == "ESC" and gui_open:
                mapped = "inventory"
            if mapped in _ACTION_INDEX:
                vector[_ACTION_INDEX[mapped]] = 1.0
                is_null = False
        for button in buttons:
            if button == 0:
                vector[_ACTION_INDEX["attack"]] = 1.0
                is_null = False
            elif button == 1:
                vector[_ACTION_INDEX["use"]] = 1.0
                is_null = False
        dx = float(mouse.get("dx", 0.0))
        dy = float(mouse.get("dy", 0.0))
        # GameWAM stores the camera as float32 [pitch, yaw] degrees.
        vector[0] = np.float32(dy * CAMERA_DEGREES_PER_MOUSE_UNIT)
        vector[1] = np.float32(dx * CAMERA_DEGREES_PER_MOUSE_UNIT)
        if dx != 0.0 or dy != 0.0:
            is_null = False
        hotbar_key = next(
            (slot for slot in range(9) if vector[_ACTION_INDEX[f"hotbar.{slot + 1}"]] > 0), None
        )
        return vector, is_null, hotbar_key

    def _state(
        self,
        raw: dict[str, Any],
        gui_open: bool | None,
        cursor: tuple[float, float] | None,
        hotbar_key: int | None,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """GameWAM's state before this tick's action.

        As ``extract_state_with_validity``, ``MinecraftStateTracker`` and
        ``apply_gui_semantic_validity_numpy`` compute it.
        """
        values = np.zeros(STATE_DIM, dtype=np.float32)
        valid = np.zeros(STATE_DIM, dtype=np.bool_)
        for index, name in ((PITCH, "pitch"), (YAW, "yaw")):
            if raw.get(name) is not None:
                values[index] = _finite(raw[name], name)
                valid[index] = True
        recorded_hotbar = _recorded_hotbar(raw)
        if gui_open is not None:
            values[GUI_OPEN] = float(gui_open)
            valid[GUI_OPEN] = True
        if gui_open is True and cursor is not None:
            values[CURSOR_X], values[CURSOR_Y] = cursor
            valid[CURSOR_X] = valid[CURSOR_Y] = True

        # The hotbar is the slot held *before* this tick's action: the slot
        # recorded at the previous tick (or switched to by a key, when the
        # recording had none). Unknown until the first one is seen.
        if self._known_hotbar is None:
            values[HOTBAR], valid[HOTBAR] = 0.0, False
        else:
            values[HOTBAR], valid[HOTBAR] = float(self._known_hotbar), True
        if recorded_hotbar is not None:
            self._known_hotbar = recorded_hotbar
        elif hotbar_key is not None:
            self._known_hotbar = hotbar_key

        # Menu semantics: camera and hotbar are meaningful only with the menu
        # known closed, the cursor only with it open.
        gui_known_open = bool(valid[GUI_OPEN] and values[GUI_OPEN] > 0.5)
        gui_known_closed = bool(valid[GUI_OPEN]) and not gui_known_open
        valid[[PITCH, YAW, HOTBAR]] &= gui_known_closed
        valid[[CURSOR_X, CURSOR_Y]] &= gui_known_open
        return values, valid

    def _events(self, raw: dict[str, Any]) -> tuple[str, ...]:
        """GameWAM's ``detect_events_from_jsonl`` + ``filter_jsonl_events`` for one tick."""
        stats = raw.get("stats", {})
        if not stats:  # GameWAM keeps the previous counters on a tick without stats
            return ()
        events: list[str] = []
        for stat, value in stats.items():
            if value - self._previous_stats.get(stat, 0) <= 0:
                continue
            for prefix, family in _STAT_FAMILIES.items():
                if stat.startswith((prefix + ".", prefix + ":")):
                    item = stat[len(prefix) + 1 :].removeprefix("minecraft.")
                    key = f"{family}:{item}"
                    if self._keeps(family, item, key):
                        events.append(key)
                    break
        self._previous_stats = dict(stats)
        return tuple(events)

    def _keeps(self, family: str, item: str, key: str) -> bool:
        if family == "custom":
            meaningful = item.startswith("interact_with_") or item in _MEANINGFUL_CUSTOM
        else:
            meaningful = family in _MEANINGFUL_FAMILIES
        return meaningful and key in self.event_keys and self._frame >= MIN_EVENT_FRAME


def _gui_open(raw: dict[str, Any]) -> bool | None:
    """The recorded menu flag, or None when the tick has none."""
    gui = raw.get("is_gui_open", raw.get("isGuiOpen"))
    if gui is None:
        return None
    if isinstance(gui, (bool, int, float)) and gui in (0, 1):
        return bool(gui)
    raise ValueError(f"isGuiOpen must be boolean or 0/1, got {gui!r}")


def _recorded_hotbar(raw: dict[str, Any]) -> int | None:
    """The recorded hotbar slot 0–8, or None when the tick has none."""
    hotbar = raw.get("current_hotbar", raw.get("hotbar"))
    if hotbar is None:
        return None
    value = _finite(hotbar, "hotbar")
    if value != int(value) or not 0 <= int(value) <= 8:
        raise ValueError(f"hotbar must be an integer in [0, 8], got {hotbar!r}")
    return int(value)


def _cursor_in_frame(raw: dict[str, Any], gui_open: bool | None) -> tuple[float, float] | None:
    """The menu cursor in 640×360 frame pixels, or None.

    None when no menu is open, the position is missing, or it lies outside the
    recorder's 1280×720 window (GameWAM marks those invalid rather than
    clamping them to the edge).
    """
    if not gui_open:
        return None
    mouse = raw.get("mouse")
    if not isinstance(mouse, dict) or mouse.get("x") is None or mouse.get("y") is None:
        return None
    x, y = _finite(mouse["x"], "mouse.x"), _finite(mouse["y"], "mouse.y")
    width, height = MOUSE_SCREEN_SIZE
    if not (0.0 <= x < width and 0.0 <= y < height):
        return None
    return x / width * FRAME_SIZE[0], y / height * FRAME_SIZE[1]


def _finite(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number
