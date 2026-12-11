"""GIFs of the crafting experiment's training data: the dataset footage beside the policy's input.

For the final report (2026-12-11). Each GIF plays one scripted ``mc_scripted_gui`` episode
(GameWAM) and, beside it, what training feeds the policy at each decision:

- **left:** the episode's own video, cropped to the crafting-table GUI and upscaled ×3, with
  the current move edge drawn as an arrow from its source slot to its target slot. At every
  decision frame (``parse.Decision.tick``) the GIF pauses;
- **right:** the decision's 47 nodes laid out as the GUI: each slot's clean 16×16 crop
  (``frames.clean_crops``, the call the table was built with), bordered in the colour of the
  item code training gives that node, and the labelled move: its source and target.

Nothing here is re-derived: the decisions come from ``parse.decisions`` and are checked against
the stored table (source, target and decision tick of every row), and the item codes are the
table's (``outputs/crafting/table/codes.npy``) with the output-slot rule and the replayed grid
codes, exactly as ``train.batch`` builds them (``Items.output_rule``, ``train._replayed_grid``),
without the placement augmentation. Crops are recomputed from the video for display only.

Inputs (all free): the table under ``outputs/crafting/table`` (fetched from the Modal Volume,
2026-12-10) and the episodes' parquet and MP4 from Hugging Face
(``Yunncheng/gamewam-minecraft``, Apache-2.0), downloaded to ``outputs/crafting/gamewam``.

Usage (Pillow is not a project dependency, so it is added for this run only)::

    uv run --extra train --with pillow python scripts/crafting_training_gifs.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from mcgnn.crafting.episodes import REPO_ID, Episode
from mcgnn.crafting.evaluate import slot_name
from mcgnn.crafting.frames import clean_crops, read_all
from mcgnn.crafting.items import Items
from mcgnn.crafting.layout import CENTRES, CROP, HELD_NODE, N_NODES, OUTPUT, ROLES
from mcgnn.crafting.parse import STOP, decisions
from mcgnn.crafting.recipes import all_recipes
from mcgnn.crafting.train import _replayed_grid

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "outputs/crafting/table"
DATA = ROOT / "outputs/crafting/gamewam"
OUT = ROOT / "features/relational-crafting/report/media"

# Training episodes shown (recipes never held out in any fold, no validation episodes):
# 418 is the episode replayed in the simulator check (data-findings.md); 7044 starts with an
# apple in the inventory, coded OTHER (one of the 118 kept episodes that start with a real
# non-ingredient item, checked by eye 2026-12-11; media/README.md).
EPISODES = (418, 259, 360, 7044)

# The GUI's region of the 640×360 frame (every slot lies within x 239-401, y 113-256).
GUI_X0, GUI_Y0, GUI_W, GUI_H = 228, 92, 184, 176
SCALE = 3  # left panel: GUI region upscaled ×3, nearest neighbour (pixel art stays sharp)
TILE = 48  # right panel: a 16 px crop upscaled ×3
PITCH_X, PITCH_Y = 56, 70  # right panel: tile pitch (room for a border and a code label)
TICK_STEP = 2  # play every 2nd tick: 100 ms a frame at the data's 20 fps, so real time
FRAME_MS, DECISION_MS, END_MS = 100, 1600, 2500

# One colour per item code (the order of items.json's classes, then OTHER). Source and target
# use green and red, which no code uses.
CODE_STYLE = {
    "cobblestone": ("cobble", (150, 150, 150)),
    "diamond": ("diamond", (77, 208, 225)),
    "empty": ("empty", (90, 90, 90)),
    "gold_ingot": ("gold", (255, 213, 79)),
    "iron_ingot": ("iron", (236, 236, 236)),
    "leather": ("leather", (161, 103, 63)),
    "oak_planks": ("planks", (214, 170, 105)),
    "stick": ("stick", (120, 84, 50)),
    "other": ("OTHER", (213, 0, 249)),
}
SOURCE_COLOUR, TARGET_COLOUR = (0, 230, 118), (255, 23, 68)
BACKGROUND, PANEL, TEXT, DIM = (24, 24, 28), (36, 36, 42), (240, 240, 240), (160, 160, 170)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


@dataclass
class Step:
    """One decision of the episode, ready to draw."""

    source: int  # slot id, HELD_NODE, or STOP
    target: int  # slot id or STOP
    tick: int  # decision frame
    crops: np.ndarray  # (N_NODES, 16, 16, 3) uint8: 46 clean slot crops, then the held stack
    codes: np.ndarray  # (N_NODES,) int64: the item code training gives each node
    cursor: tuple[float, float]  # cursor pixel at the decision frame


def fetch(index: int) -> tuple[Path, Path]:
    """The episode's parquet and MP4 (downloaded once to ``DATA``)."""
    from huggingface_hub import hf_hub_download

    e = Episode(index, "", "")
    paths = [
        Path(hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=DATA))
        for f in (e.parquet(), e.video())
    ]
    return paths[0], paths[1]


def load_table() -> tuple[dict, np.ndarray, Items, dict[int, str]]:
    """The decision table, each decision's node codes as ``train.batch`` builds them, and texts.

    Returns ``(d, node_codes, items, tasks)``; ``node_codes`` is ``(D, N_NODES)`` int64.
    ``Items`` is built from the class names only: the output rule needs the empty and OTHER
    indices, not the prototypes or centres (``items.npz`` is not needed here).
    """
    d = dict(np.load(TABLE / "decisions.npz"))
    names = [*json.loads((TABLE / "items.json").read_text())["classes"], "other"]
    items = Items(names, np.zeros((len(names) - 1, 1)), np.zeros((len(names), 1)))
    codes = np.load(TABLE / "codes.npy")
    node_codes = items.output_rule(codes[d["crop"]])  # (D, N_NODES), as train.batch
    node_codes[:, :9] = _replayed_grid(d, items)  # grid cells from the replay, as train.batch
    tasks = {int(k): v for k, v in json.loads((TABLE / "tasks.json").read_text()).items()}
    return d, node_codes, items, tasks


def episode_steps(index: int, d: dict, node_codes: np.ndarray) -> tuple[list[Step], dict, int]:
    """The episode's decisions with their crops and codes; its frames; its recipe index.

    Raises if the parsed decisions differ from the stored table's rows for this episode.
    """
    parquet, video = fetch(index)
    df = pd.read_parquet(parquet)
    actions = np.stack(df["action"])  # (T, 22)
    cursor = np.stack(df["observation.state"])[:, 2:4]  # (T, 2) pixel x, y
    parsed = decisions(actions, cursor)
    rows = np.flatnonzero(d["episode"] == index)
    rows = rows[np.argsort(d["step"][rows])]
    stored = [(int(d["source"][r]), int(d["target"][r]), int(d["tick"][r])) for r in rows]
    if [(p.source, p.target, p.tick) for p in parsed] != stored:
        raise AssertionError(f"episode {index}: parsed decisions differ from the table")
    frames = read_all(video)
    empty = np.full((CROP, CROP, 3), 139, np.uint8)  # an empty slot's grey, for "nothing held"
    held = empty
    steps = []
    for dec, row in zip(parsed, rows, strict=True):
        slots = clean_crops(frames, cursor, dec.tick, min(dec.press, len(frames)))
        node_crops = np.concatenate([slots, (held if dec.holding else empty)[None]])
        steps.append(Step(dec.source, dec.target, dec.tick, node_crops, node_codes[row],
                          (float(cursor[dec.tick, 0]), float(cursor[dec.tick, 1]))))  # fmt: skip
        # The held node's crop follows features.build: the pick-up source as it lay in its slot.
        if dec.source >= 0 and dec.source != HELD_NODE and ROLES[dec.source] != OUTPUT:
            held = slots[dec.source]
    return steps, frames, int(d["recipe"][rows[0]])


def to_panel(x: float, y: float) -> tuple[float, float]:
    """A frame pixel ``(x, y)`` in the left panel's coordinates."""
    return (x - GUI_X0) * SCALE, (y - GUI_Y0) * SCALE


def tile_xy(node: int) -> tuple[int, int]:
    """Top-left of a node's tile in the right panel (the GUI's arrangement)."""
    if node < 9:  # grid
        return (node % 3) * PITCH_X, 18 + (node // 3) * PITCH_Y
    if node == 9:  # output
        return 4 * PITCH_X, 18 + PITCH_Y
    if node == HELD_NODE:
        return 7 * PITCH_X, 18 + PITCH_Y
    if node < 37:  # inventory, 3 rows of 9
        i = node - 10
        return (i % 9) * PITCH_X, 18 + 3 * PITCH_Y + 20 + (i // 9) * PITCH_Y
    return (node - 37) * PITCH_X, 18 + 6 * PITCH_Y + 40  # hotbar


def arrow(draw: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float]) -> None:
    """A yellow arrow from ``a`` to ``b`` with a dark outline, readable on the GUI's greys."""
    a_, b_ = np.array(a), np.array(b)
    u = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-6)
    tip = b_ - u * 12
    normal = np.array([-u[1], u[0]])  # perpendicular to the arrow, for the head's two corners
    left, right = tip + normal * 9 - u * 6, tip - normal * 9 - u * 6
    for width, colour in ((9, (20, 20, 20)), (4, (255, 235, 59))):
        draw.line([tuple(a_), tuple(tip)], fill=colour, width=width)
    draw.polygon([tuple(b_), tuple(left), tuple(right)], fill=(255, 235, 59), outline=(20, 20, 20))


class Renderer:
    """Draws one GIF frame: header, the footage (left) and the policy's input (right)."""

    def __init__(self, items: Items):
        """``items``: the code names, in code order."""
        self.items = items
        self.font = ImageFont.truetype(FONT, 14)
        self.small = ImageFont.truetype(FONT, 11)
        self.bold = ImageFont.truetype(BOLD, 15)
        self.left_w, self.left_h = GUI_W * SCALE, GUI_H * SCALE
        self.right_x = self.left_w + 40
        self.top = 58
        self.width = self.right_x + 9 * PITCH_X + 16
        self.height = self.top + tile_xy(37)[1] + 18 + TILE + 26 + 48

    def frame(self, image: np.ndarray, tick: int, n_ticks: int, steps: list[Step], k: int,
              header: tuple[str, str], paused: bool) -> Image.Image:  # fmt: skip
        """The GIF frame at ``tick``, decision ``k`` current; ``paused``: its decision frame."""
        canvas = Image.new("RGB", (self.width, self.height), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), header[0], font=self.bold, fill=TEXT)
        draw.text((12, 30), header[1], font=self.font, fill=DIM)
        # Left: the footage, the GUI region upscaled.
        gui = image[GUI_Y0 : GUI_Y0 + GUI_H, GUI_X0 : GUI_X0 + GUI_W]
        left = Image.fromarray(gui).resize((self.left_w, self.left_h), Image.NEAREST)
        canvas.paste(left, (12, self.top))
        step = steps[k]
        if step.source != STOP:
            start = step.cursor if step.source == HELD_NODE else tuple(CENTRES[step.source])
            a, b = to_panel(*start), to_panel(*CENTRES[step.target])
            arrow(draw, (a[0] + 12, a[1] + self.top), (b[0] + 12, b[1] + self.top))
        status = f"dataset video · tick {tick} of {n_ticks - 1}"
        if paused:
            status = f"DECISION FRAME · tick {tick} of {n_ticks - 1}"
            draw.rectangle([12, self.top, 12 + self.left_w - 1, self.top + self.left_h - 1],
                           outline=(255, 235, 59), width=4)  # fmt: skip
        draw.text((12, self.top + self.left_h + 8), status, font=self.font,
                  fill=(255, 235, 59) if paused else DIM)  # fmt: skip
        self._policy_input(canvas, draw, steps, k)
        return canvas

    def _policy_input(self, canvas: Image.Image, draw: ImageDraw.ImageDraw, steps: list[Step],
                      k: int) -> None:  # fmt: skip
        """Right panel: decision ``k``'s 47 node crops, code borders, and its labelled move."""
        step = steps[k]
        x0, y0 = self.right_x, self.top
        if step.source == STOP:
            move = "stop"
        else:
            move = f"{slot_name(step.source)} → {slot_name(step.target)}"
        draw.text((x0, y0 - 2), f"policy input, decision {k + 1} of {len(steps)}   label: {move}",
                  font=self.font, fill=TEXT)  # fmt: skip
        for label, node in (("grid (codes from the replay)", 0), ("output", 9), ("held", HELD_NODE),
                            ("inventory", 10), ("hotbar", 37)):  # fmt: skip
            tx, ty = tile_xy(node)
            # Above the tile and clear of a source/target ring (6 px outside the tile).
            draw.text((x0 + tx, y0 + ty - 2), label, font=self.small, fill=DIM)
        for node in range(N_NODES):
            tx, ty = tile_xy(node)
            px, py = x0 + tx, y0 + ty + 18
            name = self.items.names[int(step.codes[node])]
            short, colour = CODE_STYLE[name]
            ring = SOURCE_COLOUR if node == step.source else (
                TARGET_COLOUR if node == step.target else None)  # fmt: skip
            if ring:
                draw.rectangle([px - 6, py - 6, px + TILE + 5, py + TILE + 5], fill=ring)
            draw.rectangle([px - 3, py - 3, px + TILE + 2, py + TILE + 2], fill=colour)
            tile = Image.fromarray(step.crops[node]).resize((TILE, TILE), Image.NEAREST)
            canvas.paste(tile, (px, py))
            draw.text((px, py + TILE + 5), short, font=self.small,
                      fill=TEXT if name != "empty" else DIM)  # fmt: skip
        hotbar_y = tile_xy(37)[1]
        self._legend(draw, x0, y0 + hotbar_y + 18 + TILE + 26)

    def _legend(self, draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
        """Code colours, then the source and target rings."""
        entries = [*(CODE_STYLE[n] for n in self.items.names),
                   ("source", SOURCE_COLOUR), ("target", TARGET_COLOUR)]  # fmt: skip
        cx = x
        for i, (label, colour) in enumerate(entries):
            if i == 6:  # second row
                cx, y = x, y + 20
            draw.rectangle([cx, y + 2, cx + 11, y + 13], fill=colour)
            draw.text((cx + 16, y), label, font=self.small, fill=TEXT)
            cx += 22 + int(draw.textlength(label, font=self.small)) + 12


def render(index: int, d: dict, node_codes: np.ndarray, items: Items, tasks: dict) -> Path:
    """Write ``OUT/training-<recipe>-ep<index>.gif`` and a still of one decision; return the GIF."""
    steps, frames, recipe_i = episode_steps(index, d, node_codes)
    recipe = all_recipes()[recipe_i]
    header = (
        f"Training data: GameWAM mc_scripted_gui episode {index} · {recipe.replace('_', ' ')}",
        f'task text: "{tasks[index]}"   (training uses this or the template, 50/50)',
    )
    r = Renderer(items)
    n_ticks = len(frames)
    decision_ticks = {s.tick: k for k, s in enumerate(steps)}
    ticks = sorted(set(range(0, n_ticks, TICK_STEP)) | set(decision_ticks))
    images, durations = [], []
    for t in ticks:
        k = max([i for i, s in enumerate(steps) if s.tick <= t], default=0)
        paused = t in decision_ticks
        images.append(r.frame(frames[t], t, n_ticks, steps, k, header, paused))
        durations.append(DECISION_MS if paused else FRAME_MS)
    durations[-1] = END_MS
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"training-{recipe.replace('_', '-')}-ep{index}"
    still = steps[1].tick if len(steps) > 1 else steps[0].tick
    images[ticks.index(still)].save(OUT / f"{name}-decision2.png")
    # One palette per frame without dithering keeps the pixel art and text crisp.
    frames_p = [im.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                for im in images]  # fmt: skip
    path = OUT / f"{name}.gif"
    frames_p[0].save(path, save_all=True, append_images=frames_p[1:], duration=durations,
                     loop=0, optimize=True)  # fmt: skip
    return path


def main() -> None:
    """Render every episode in ``EPISODES``."""
    d, node_codes, items, tasks = load_table()
    for index in EPISODES:
        path = render(index, d, node_codes, items, tasks)
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
