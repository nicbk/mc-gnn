"""Draw an evaluation's per-step log onto its rollout video, to check by eye what drove the agent.

For one trial of an evaluation with System 2 instructions, each frame gets:

- **green**: slot 0's tracked target as the policy sees it (centre, patch
  count; "lost" with the dead-reckoned bearing when out of view);
- **yellow**: Qwen's box on the last System 2 tick (held for the period),
  or its exit side; and the search's side and degrees turned;
- **top bar**: the instruction held this step; **bottom bar**: the action
  sampled (camera degrees, share of ticks with attack / forward /
  inventory).

Where the green target and Qwen's box disagree, the tracker and System 2
disagree about the target; this is the check that the tracker does not lock
onto something else while Qwen says to look elsewhere.

    python scripts/overlay_video.py <videos/kill_entity-sheep-00.mp4> <steps.jsonl> 0 out.mp4

The video has one frame per 20 Hz tick, starting with the frame of step 0, so
step ``s`` covers frames ``4 s`` to ``4 s + 3`` (``ticks_per_step`` 4).
"""

from __future__ import annotations

import argparse
import json

import av
from PIL import Image, ImageDraw

from mcgnn.instructions import PHRASES

TICKS_PER_STEP = 4
GREEN, YELLOW, WHITE = (60, 255, 60), (255, 220, 0), (255, 255, 255)


def phrase(ids: int | list[int] | None) -> str:
    """Instruction index or indices as text."""
    if ids is None:
        return "-"
    ids = ids if isinstance(ids, list) else [ids]
    return " + ".join(PHRASES[i] or "<none>" for i in ids)


def label(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, colour: tuple) -> None:
    """``text`` at ``xy`` on a dark backing, readable over sky and grass alike."""
    left, top, right, bottom = d.textbbox(xy, text)
    d.rectangle((left - 2, top - 1, right + 2, bottom + 1), fill=(0, 0, 0))
    d.text(xy, text, fill=colour)


def draw(image: Image.Image, row: dict, qwen: dict | None) -> Image.Image:
    """``image`` with ``row`` (one ``steps.jsonl`` step) and the held Qwen answer drawn on it."""
    d = ImageDraw.Draw(image)
    w, h = image.size
    target = row.get("target") or {}
    if target.get("visible"):
        x, y = target["xy"]
        d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=GREEN, width=3)
        label(d, (x + 10, y - 6), f"track {target['patches']}p", GREEN)
    elif target.get("bearing") is not None:
        label(d, (8, 40), f"track lost, bearing {target['bearing']}", GREEN)
    if qwen is not None:
        if qwen.get("box"):
            d.rectangle(qwen["box"], outline=YELLOW, width=2)
            height = qwen["box"][3] - qwen["box"][1]
            label(d, (qwen["box"][0], qwen["box"][3] + 2), f"qwen {height:.0f}px", YELLOW)
        elif qwen.get("point"):
            x, y = qwen["point"]
            d.line((x - 8, y, x + 8, y), fill=YELLOW, width=2)
            d.line((x, y - 8, x, y + 8), fill=YELLOW, width=2)
        else:
            label(d, (8, 56), f"qwen: not seen, exit {qwen.get('exit')}", YELLOW)
        if qwen.get("search_side"):
            turned = f"search {qwen['search_side']}, turned {qwen['search_turned']} deg"
            label(d, (8, 72), turned, YELLOW)
    d.rectangle((0, 0, w, 16), fill=(0, 0, 0))
    d.text((4, 2), f"step {row['step']}: {phrase(row.get('instruction'))}", fill=WHITE)
    act = row.get("action", {})
    d.rectangle((0, h - 16, w, h), fill=(0, 0, 0))
    d.text(
        (4, h - 14),
        f"cam {act.get('camera')}  attack {act.get('attack')}  forward {act.get('forward')}"
        f"  inv {act.get('inventory')}",
        fill=WHITE,
    )
    return image


def main() -> None:
    """Script entry point (see the module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("steps")
    parser.add_argument("index", type=int)
    parser.add_argument("out")
    args = parser.parse_args()
    rows = None
    with open(args.steps) as f:
        for line in f:
            record = json.loads(line)
            if record["index"] == args.index and not record["error"]:
                rows = record["steps"]
    if rows is None:
        raise SystemExit(f"trial {args.index} is not in {args.steps}")
    with av.open(args.video) as src, av.open(args.out, mode="w") as dst:
        stream = dst.add_stream("libx264", rate=20)
        stream.pix_fmt = "yuv420p"
        qwen = None
        for i, frame in enumerate(src.decode(video=0)):
            step = min(i // TICKS_PER_STEP, len(rows) - 1)
            row = rows[step]
            if "qwen" in row:
                qwen = row["qwen"]
            image = draw(frame.to_image(), row, qwen)
            stream.width, stream.height = image.size
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
