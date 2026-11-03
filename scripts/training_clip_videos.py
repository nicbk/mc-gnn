"""Render a varied sample of training clips with the player's recorded actions drawn on each frame.

The question it answers: what does the policy see, and what does it learn to
do in response? Training is imitation of these clips (the proposal runs'
data: ``modal_s2.data_keys`` plus ``window_data_keys``), so each frame here is
an (observation, action) pair the policy was fit to.

- **Which clips:** the training side only (``is_validation`` false, the
  held-out zombie excluded, as ``modal_e5.E5_HELD_OUT``), one per event in
  ``EVENTS`` and one 30 s window per event in ``WINDOW_EVENTS``, drawn with a
  fixed seed so the sample is reproducible.
- **Each frame gets:** (in black bars outside the frame, so the game's HUD stays
  visible) a top bar with the event the clip ends at, the clip id
  and the time; a bottom bar with the keys held on that frame
  (``actions.GAMEWAM_BINARY_KEYS``) and the camera move in degrees, plus an
  arrow from the crosshair in the camera's direction.
- A GameWAM clip is 96 frames (4.8 s at 20 Hz) ending near its event; a
  window is 600 frames (30 s) ending where its GameWAM clip ends.

Reads the user's Volume (free) and writes MP4s locally:

    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... python scripts/training_clip_videos.py \
        <out dir> <clips.json> [<clips.json> ...]

The ``clips.json`` files are the prepare and window stages' (``results/<key>/clips.json``).
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import av
import modal
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from mcgnn.actions import GAMEWAM_BINARY_KEYS

VOLUME = "mcgnn-data"
HELD_OUT = ("kill_entity:zombie",)  # as modal_e5.E5_HELD_OUT
SEED = 0
FPS = 20

# One 4.8 s clip each: the evaluated tasks' relatives first, then the variety around them.
EVENTS = (
    "kill_entity:sheep", "kill_entity:cow", "kill_entity:pig", "kill_entity:chicken",
    "kill_entity:zombie_villager", "kill_entity:husk", "kill_entity:drowned",
    "kill_entity:skeleton", "kill_entity:spider", "kill_entity:creeper",
    "kill_entity:enderman", "kill_entity:iron_golem", "kill_entity:cod",
    "craft_item:crafting_table", "craft_item:iron_ingot", "craft_item:ladder",
    "mine_block:iron_ore", "mine_block:obsidian",
)  # fmt: skip
# One 30 s window each (the window stage's splits end in "-w30").
WINDOW_EVENTS = ("kill_entity:sheep", "craft_item:crafting_table", "mine_block:diamond_ore")

WHITE, YELLOW, RED, GREY = (255, 255, 255), (255, 220, 0), (255, 80, 80), (150, 150, 150)
SHOWN_KEYS = ("forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use",
              "inventory")  # fmt: skip
FONT = ImageFont.load_default(size=15)  # readable on a phone at the clips' 640 px width
BAR = 22  # px of each bar above and below the frame, so the game's own HUD stays visible


def training_rows(paths: list[str]) -> list[dict]:
    """Every training clip in the given ``clips.json`` files (validation and held-out removed)."""
    rows = []
    for path in paths:
        rows += json.loads(Path(path).read_text())
    return [r for r in rows if not r["is_validation"] and r["event_key"] not in HELD_OUT]


def choose(rows: list[dict]) -> list[dict]:
    """One clip per ``EVENTS`` entry and one window per ``WINDOW_EVENTS`` entry, seeded."""
    rng = random.Random(SEED)
    chosen = []
    for events, windows in ((EVENTS, False), (WINDOW_EVENTS, True)):
        for event in events:
            pool = sorted(
                (
                    r
                    for r in rows
                    if r["event_key"] == event and r["split"].endswith("-w30") == windows
                ),
                key=lambda r: r["clip_id"],
            )
            if not pool:
                print(f"no training clip for {event} (window={windows})")
                continue
            chosen.append(rng.choice(pool))
    return chosen


def read(volume: modal.Volume, path: str) -> bytes:
    """A file of the Volume's ``gamewam/`` copy of the dataset."""
    return b"".join(volume.read_file(f"gamewam/{path}"))


def label(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, colour: tuple) -> float:
    """``text`` at ``xy``; returns its width."""
    d.text(xy, text, fill=colour, font=FONT)
    return d.textlength(text, font=FONT)


def draw(frame: Image.Image, action: np.ndarray, row: dict, i: int, n: int) -> Image.Image:
    """One frame with its action drawn on (module docstring). ``action``: (22,) GameWAM layout."""
    w, h = frame.size
    img = Image.new("RGB", (w, h + 2 * BAR))  # black bars above and below the frame
    img.paste(frame.convert("RGB"), (0, BAR))
    d = ImageDraw.Draw(img)
    pitch, yaw = float(action[0]), float(action[1])  # degrees this frame
    held = {k for k, v in zip(GAMEWAM_BINARY_KEYS, action[2:], strict=True) if v >= 0.5}
    label(
        d, (6, 3), f"{row['event_key']}  {row['clip_id']}  t={i / FPS:4.1f}/{n / FPS:.1f}s", WHITE
    )
    x, y = 6, h + BAR + 3
    for key in SHOWN_KEYS:
        colour = (RED if key == "attack" else YELLOW) if key in held else GREY
        x += label(d, (x, y), key, colour) + 7
    hotbar = [k for k in held if k.startswith("hotbar")]
    label(d, (x, y), f"cam {pitch:+4.1f},{yaw:+4.1f}" + (f" {hotbar[0]}" if hotbar else ""), WHITE)
    # The camera move as an arrow from the crosshair: right for +yaw, down for +pitch.
    cx, cy, scale = w / 2, BAR + h / 2, 4.0
    if abs(pitch) + abs(yaw) > 0.1:
        d.line((cx, cy, cx + yaw * scale, cy + pitch * scale), fill=YELLOW, width=2)
    return img


def summary(actions: np.ndarray) -> str:
    """One line: share of frames with each main key held, and the camera's travel.

    ``actions``: (T, 22) GameWAM layout; camera travel is the sum of absolute
    per-frame degrees.
    """
    index = {k: 2 + i for i, k in enumerate(GAMEWAM_BINARY_KEYS)}
    shares = "  ".join(
        f"{k} {np.mean(actions[:, index[k]] >= 0.5):.2f}"
        for k in ("attack", "forward", "jump", "sprint", "use", "inventory")
    )
    travel = np.abs(actions[:, :2]).sum(0)
    return f"{shares}  camera pitch {travel[0]:.0f}° yaw {travel[1]:.0f}°"


def render(volume: modal.Volume, row: dict, out: Path) -> None:
    """Write one clip's annotated MP4 to ``out`` and print its action summary."""
    actions = np.array(pq.read_table(io.BytesIO(read(volume, row["parquet"]))).column("action")
                       .to_pylist(), dtype=np.float32)  # (T, 22)  # fmt: skip
    src = av.open(io.BytesIO(read(volume, row["video"])))
    frames = [f.to_image() for f in src.decode(video=0)]
    if len(frames) != len(actions):
        print(
            f"{row['clip_id']}: {len(frames)} frames, {len(actions)} actions; drawing the shorter"
        )
    n = min(len(frames), len(actions))
    print(f"{row['event_key']:28} {row['clip_id']:16} {n / FPS:4.1f}s  {summary(actions[:n])}")
    dst = av.open(str(out), "w")
    stream = dst.add_stream("libx264", rate=FPS)
    stream.width, stream.height = frames[0].size[0], frames[0].size[1] + 2 * BAR
    stream.pix_fmt = "yuv420p"
    for i in range(n):
        image = draw(frames[i], actions[i], row, i, n)
        for packet in stream.encode(av.VideoFrame.from_image(image)):
            dst.mux(packet)
    for packet in stream.encode():
        dst.mux(packet)
    dst.close()


def main() -> None:
    """Choose, then render each clip (module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name(VOLUME)
    for k, row in enumerate(choose(training_rows(args.clips))):
        name = f"{k:02d}-{row['event_key'].replace(':', '-')}-{row['clip_id']}.mp4"
        render(volume, row, out / name)


if __name__ == "__main__":
    main()
