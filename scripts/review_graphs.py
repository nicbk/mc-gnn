"""Review sheets for annotated clips (E5, stages 1-2): frames beside the graph Qwen wrote.

One PNG per clip, one row per System 2 tick:

- **left:** the frames the belief call saw: the two older ones small, the
  newest at full size with Qwen's object boxes drawn on it, and the
  lettered close-up Qwen saw (the hotbar's, or an open menu's) shrunk into
  its top-right corner;
- **next:** the footage call's frames (now and the next second), small, so
  the commands Qwen wrote from them can be checked against what happened;
- **middle:** the graph, one band per node type (Qwen's "vision" node at the
  top, then task down to commands, and "action" at the bottom, both in
  blue when Qwen routed to them), edges as lines labelled with their type. Belief nodes are
  white; the training commands (Qwen's, from the footage) are green;
  dropped parts of the answers are listed under "problems";
- **right:** the memory Qwen wrote, the commands from footage, the commands
  Qwen chose causally, and what the player did according to the labels.

The checklist the sheets are reviewed against is in
features/system2-graph/e5-design.md ("Staged generation").

    python scripts/review_graphs.py <records.jsonl> <frames.npz> <out_dir>

``frames.npz`` holds ``frames`` ``(N, H, W, 3)`` uint8 with ``clip_ids`` and
``steps`` ``(N,)`` naming each frame (written by the annotation stage).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

THUMB = (320, 180)  # the two older frames, stacked
AHEAD = (213, 120)  # the footage call's three frames, stacked
FULL = (640, 360)  # the newest frame, full size, so slot numbers can be read
GRAPH_W, TEXT_W = 620, 360
ROW_H = 360
BANDS = (
    ("vision",), ("task",), ("subgoal",), ("object",), ("property", "location", "event"),
    ("command",), ("direction", "manner"), ("action",),
)  # fmt: skip
BELIEF, COMMAND, EDGE, TEXT = (235, 235, 235), (120, 230, 120), (150, 150, 150), (230, 230, 230)
CONTROLLER = (110, 200, 255)  # the controller's "vision" and "action" nodes Qwen routes to


def wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap to ``width`` characters."""
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line] if line else lines


def draw_graph(
    d: ImageDraw.ImageDraw, x0: int, y0: int, nodes: list[dict], edges: list[dict]
) -> None:
    """Nodes in type bands, edges as labelled lines."""
    band_h = ROW_H // len(BANDS)
    band_of = {t: b for b, types in enumerate(BANDS) for t in types}
    routed = {e[k] for e in edges for k in ("from", "to")} & {"vision", "action"}
    nodes = [*nodes, *({"id": c, "type": c, "text": c.upper()} for c in sorted(routed))]
    placed = [n for n in nodes if n["type"] in band_of]
    where: dict[str, tuple[float, float]] = {}
    # One column per node, in order, so edges between bands run diagonally and their
    # labels do not pile up on one vertical line.
    for k, n in enumerate(placed):
        x = x0 + (k + 0.5) * GRAPH_W / max(len(placed), 1)
        y = y0 + (band_of[n["type"]] + 0.5) * band_h
        where[n["id"]] = (x, y)
    for e in edges:
        if e["from"] in where and e["to"] in where:
            (xa, ya), (xb, yb) = where[e["from"]], where[e["to"]]
            d.line((xa, ya, xb, yb), fill=EDGE, width=1)
            name = f"{e['type']}: {e['label']}" if e.get("label") else e["type"]
            d.text(((xa + xb) / 2, (ya + yb) / 2), name, fill=(200, 200, 120))
    for n in nodes:
        if n["id"] not in where:
            continue
        x, y = where[n["id"]]
        colour = COMMAND if n["type"] in ("command", "direction", "manner") else BELIEF
        colour = CONTROLLER if n["type"] in ("vision", "action") else colour
        label = n["text"] + (f" [{n['slot']}]" if n.get("slot") is not None else "")
        left, top, right, bottom = d.textbbox((x, y), label, anchor="mm")
        d.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=(30, 30, 30), outline=colour)
        d.text((x, y), label, fill=colour, anchor="mm")


def sheet(rows: list[dict], frames: dict[tuple[int, int], np.ndarray]) -> Image.Image:
    """The review sheet of one clip's ticks."""
    from mcgnn.graphs.slots import Slot, closeup

    width = THUMB[0] + FULL[0] + AHEAD[0] + GRAPH_W + TEXT_W
    image = Image.new("RGB", (width, ROW_H * len(rows)), (15, 15, 15))
    d = ImageDraw.Draw(image)
    for r, row in enumerate(rows):
        y0 = r * ROW_H
        shown = [frames.get((row["clip_index"], s)) for s in row["frame_steps"]]
        for i, frame in enumerate(shown[:-1]):
            if frame is not None:
                image.paste(Image.fromarray(frame).resize(THUMB), (0, y0 + i * THUMB[1]))
        last = shown[-1]
        if last is not None:
            slots = [Slot(label, x, y, size) for label, x, y, size in row.get("slots", [])]
            image.paste(Image.fromarray(last), (THUMB[0], y0))
            if slots:  # the lettered close-up Qwen saw (hotbar or menu), in the top-right
                view = Image.fromarray(closeup(last, slots))
                view.thumbnail((FULL[0] // 2, FULL[1] - 20))
                image.paste(view, (THUMB[0] + FULL[0] - view.width, y0 + 20))
            for n in row["belief"]["nodes"]:
                if n.get("box"):
                    x1, y1, x2, y2 = n["box"]
                    box = (THUMB[0] + x1, y0 + y1, THUMB[0] + x2, y0 + y2)
                    d.rectangle(box, outline=(255, 220, 0), width=2)
                    d.text((box[0], box[3] + 1), n["text"], fill=(255, 220, 0))
        d.text(
            (THUMB[0] + 4, y0 + 4), f"step {row['step']} (frames {row['frame_steps']})", fill=TEXT
        )
        ax = THUMB[0] + FULL[0]
        for i, s in enumerate(row["future_steps"]):
            frame = frames.get((row["clip_index"], s))
            if frame is not None:
                image.paste(Image.fromarray(frame).resize(AHEAD), (ax, y0 + i * AHEAD[1]))
            d.text((ax + 4, y0 + i * AHEAD[1] + 4), f"step {s}", fill=TEXT)
        nodes = row["belief"]["nodes"] + row["written"]["nodes"]
        edges = row["belief"]["edges"] + row["written"]["edges"]
        draw_graph(d, ax + AHEAD[0], y0, nodes, edges)
        lines = ["memory: " + (row["memory_out"] or "(none written; the previous one is kept)")]
        lines += ["Qwen from footage: " + "; ".join(row["written_phrases"] or ["(nothing)"])]
        lines += ["Qwen chose: " + "; ".join(row["chosen_phrases"] or ["(nothing)"])]
        if row["chosen"]["problems"] or not row["chosen_valid"]:
            lines += ["choice problems: " + "; ".join(row["chosen"]["problems"] or ["INVALID"])]
        if row.get("labelled", True):
            lines += ["labels: " + "; ".join(row["label_phrases"] or ["(nothing)"])]
        else:
            lines += ["labels: none (a simulator rollout has no action labels)"]
        problems = row["belief"]["problems"] + row["written"]["problems"]
        valid = row["belief_valid"] and row["written_valid"]
        lines += [
            f"problems ({'valid' if valid else 'INVALID'}): " + "; ".join(problems or ["none"])
        ]
        text = [w for line in lines for w in wrap(line, 56)]
        tx = ax + AHEAD[0] + GRAPH_W + 6
        for k, line in enumerate(text[: ROW_H // 12]):
            d.text((tx, y0 + 2 + 12 * k), line, fill=TEXT)
        d.line((0, y0 + ROW_H - 1, width, y0 + ROW_H - 1), fill=(60, 60, 60))
    return image


def main() -> None:
    """Script entry point (see the module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("records")
    parser.add_argument("frames")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    with np.load(args.frames) as z:
        clip_ids = [str(c) for c in z["clip_ids"]]
        index = {c: i for i, c in enumerate(dict.fromkeys(clip_ids))}
        frames = {
            (index[c], int(s)): f for c, s, f in zip(clip_ids, z["steps"], z["frames"], strict=True)
        }
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for line in Path(args.records).read_text().splitlines():
        row = json.loads(line)
        row["clip_index"] = index.get(row["clip_id"], -1)
        by_clip[row["clip_id"]].append(row)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for clip_id, rows in by_clip.items():
        rows.sort(key=lambda r: r["step"])
        sheet(rows, frames).save(out / f"{clip_id}.png")
    print(f"{len(by_clip)} sheets in {out}")


if __name__ == "__main__":
    main()
