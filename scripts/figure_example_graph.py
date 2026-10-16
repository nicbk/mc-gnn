"""Figure: one real System 1 graph from arm B's live evaluation (Qwen's nodes, vision, action).

The tick is arm B's (4 rounds) sheep trial 0 at decision step 20, the tick
before the kill: Qwen's belief graph and chosen commands as the evaluation
stored them (``graphs.jsonl``), assembled exactly as System 1 reads them
(``graphs.assemble``), and the frame Qwen saw last at that tick (video frame
4 × step: the video holds one frame per game tick, from the first). Every edge
in the figure is an edge of the assembled graph; Qwen wrote the solid ones,
System 1 adds the dashed ones. Node positions are this tick's own layout
(checked against the graph, so a different tick fails instead of being drawn
wrongly).

    uv run python scripts/figure_example_graph.py <evalB4 dir> <out dir>

``<evalB4 dir>`` holds the evaluation's ``graphs.jsonl`` and
``videos/kill_entity-sheep-00.mp4`` (Volume ``results/<eval key>``). Writes
``example_graph.svg``; render it to PNG or PDF with any browser.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
from pathlib import Path

from mcgnn.graphs.assemble import COLS, PATCHES, ROWS, assemble
from mcgnn.graphs.schema import Graph
from mcgnn.graphs.slots import Slot

TRIAL, STEP, TICKS_PER_STEP = 0, 20, 4
# Categorical slots 1-3 of the reference palette (dataviz skill, light mode) and neutral ink.
VISION, BELIEF, COMMAND = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, EDGE, ADDED = "#0b0b0b", "#52514e", "#52514e", "#8a8984"
W, H = 1420, 600
BOX_W, BOX_H = 150, 50
IMG = (24, 220, 320, 180)  # the frame: x, y, width, height (half of 640 x 360)
# This tick's layout: node index -> centre. Checked against the nodes' texts below.
LAYOUT = {
    0: (460, 150), 1: (700, 150), 2: (900, 300), 3: (900, 470), 4: (480, 300),
    5: (1120, 230), 6: (1120, 110), 7: (1120, 375),
}  # fmt: skip
EXPECTED = ["kill sheep", "attack", "sheep", "diamond sword", "centered", "walk", "forward",
            "attack"]  # fmt: skip
ACTION = (1335, 300)
# Curved edges: (from, to) -> control point; other edges are straight.
CURVES = {
    (0, 5): (860, 40), (1, 7): (960, 220), (1, 3): (770, 390),
    (1, "action"): (1260, -120), (3, "action"): (1220, 550),
}  # fmt: skip


def tick(eval_dir: Path) -> dict:
    """The stored row of the figure's tick."""
    for line in (eval_dir / "graphs.jsonl").open():
        trial = json.loads(line)
        if trial["event_key"] == "kill_entity:sheep" and trial["index"] == TRIAL:
            return next(r for r in trial["ticks"] if r["step"] == STEP)
    raise LookupError("the figure's tick is not in this evaluation")


def frame_png(eval_dir: Path) -> bytes:
    """The frame Qwen saw last at the tick, as PNG bytes."""
    import av

    want = STEP * TICKS_PER_STEP
    with av.open(str(eval_dir / "videos" / "kill_entity-sheep-00.mp4")) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i == want:
                out = io.BytesIO()
                frame.to_image().save(out, format="PNG")
                return out.getvalue()
    raise LookupError(f"the video has no frame {want}")


def clip(centre: tuple[float, float], toward: tuple[float, float], w: float, h: float):
    """Where the ray from a box's centre toward a point leaves the box."""
    (cx, cy), (tx, ty) = centre, toward
    dx, dy = tx - cx, ty - cy
    if dx == dy == 0:
        return centre
    s = min(w / 2 / abs(dx) if dx else math.inf, h / 2 / abs(dy) if dy else math.inf)
    return cx + dx * s, cy + dy * s


def edge(a, b, label, dashed, ctrl=None, a_size=(BOX_W, BOX_H), b_size=(BOX_W, BOX_H)):
    """An arrow from box ``a`` to box ``b`` (centres), straight or through ``ctrl``."""
    start = clip(a, ctrl or b, *a_size)
    end = clip(b, ctrl or a, *b_size)
    if ctrl:
        path = f"M{start[0]:.1f},{start[1]:.1f} Q{ctrl[0]},{ctrl[1]} {end[0]:.1f},{end[1]:.1f}"
        mx = 0.25 * start[0] + 0.5 * ctrl[0] + 0.25 * end[0]
        my = 0.25 * start[1] + 0.5 * ctrl[1] + 0.25 * end[1]
    else:
        path = f"M{start[0]:.1f},{start[1]:.1f} L{end[0]:.1f},{end[1]:.1f}"
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    color = ADDED if dashed else EDGE
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    marker = "added" if dashed else "qwen"
    style = ' font-style="italic"' if dashed else ""
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.6"{dash} '
        f'marker-end="url(#{marker})"/>\n'
        f'<text x="{mx:.1f}" y="{my + 4:.1f}" text-anchor="middle" font-size="12" fill="{MUTED}"'
        f'{style} class="halo">{label}</text>'
    )


def node(centre, kind, text, color, slot=None):
    """A Qwen node: its type above its text, in its category's colour."""
    x, y = centre[0] - BOX_W / 2, centre[1] - BOX_H / 2
    extra = f"  [slot {slot}]" if slot else ""
    return (
        f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="8" fill="{color}" '
        f'fill-opacity="0.12" stroke="{color}" stroke-width="2"/>\n'
        f'<text x="{centre[0]}" y="{centre[1] - 6}" text-anchor="middle" font-size="11" '
        f'fill="{MUTED}" letter-spacing="0.5">{kind.upper()}{extra}</text>\n'
        f'<text x="{centre[0]}" y="{centre[1] + 13}" text-anchor="middle" font-size="16" '
        f'font-weight="600" fill="{INK}">{text}</text>'
    )


def svg(row: dict, png: bytes) -> str:
    """The figure (module docstring)."""
    beliefs, commands = Graph.from_json(row["belief"]), Graph.from_json(row["written"])
    g = assemble(beliefs, commands, [Slot(*s) for s in row["slots"]], 640, 360)
    texts = [n.text for n in g.nodes]
    if texts != EXPECTED:
        raise ValueError(f"the layout is for {EXPECTED}, the tick has {texts}")
    n_beliefs = len(beliefs.nodes)
    parts: list[str] = []
    # The frame, its 18 x 32 patch grid, and the patches of the slot link (hotbar slot A).
    ix, iy, iw, ih = IMG
    data = base64.b64encode(png).decode()
    parts.append(f'<image x="{ix}" y="{iy}" width="{iw}" height="{ih}" href="data:image/png;'
                 f'base64,{data}"/>')  # fmt: skip
    pw, ph = iw / COLS, ih / ROWS
    grid = [f'<line x1="{ix + c * pw:.1f}" y1="{iy}" x2="{ix + c * pw:.1f}" y2="{iy + ih}"/>'
            for c in range(1, COLS)]  # fmt: skip
    grid += [f'<line x1="{ix}" y1="{iy + r * ph:.1f}" x2="{ix + iw}" y2="{iy + r * ph:.1f}"/>'
             for r in range(1, ROWS)]  # fmt: skip
    parts.append(
        f'<g stroke="#ffffff" stroke-opacity="0.35" stroke-width="0.6">{"".join(grid)}</g>'
    )
    parts.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" '
                 f'stroke="{VISION}" stroke-width="3" rx="2"/>')  # fmt: skip
    parts.append(
        f'<text x="{ix}" y="{iy - 30}" font-size="11" fill="{MUTED}" letter-spacing="0.5">VISION'
        f'</text><text x="{ix}" y="{iy - 12}" font-size="16" font-weight="600" fill="{INK}">'
        f"{PATCHES} DINOv3 patches (18 × 32)</text>"
    )
    # Each screen edge leaves the frame's right side at its own height; the one to the sheep
    # bends over the "centered" node instead of through it.
    vision_from = {2: (ix + iw, iy + 50), 4: (ix + iw, iy + 80), 3: (ix + iw, iy + 150)}
    vision_ctrl = {2: (640, 215)}
    for node_index, patches in g.slots:
        for p in patches:
            r, c = divmod(p, COLS)
            parts.append(f'<rect x="{ix + c * pw:.1f}" y="{iy + r * ph:.1f}" width="{pw:.1f}" '
                         f'height="{ph:.1f}" fill="none" stroke="#ffd400" '
                         f'stroke-width="2"/>')  # fmt: skip
        r, c = divmod(patches[-1], COLS)
        corner = (ix + (c + 1) * pw, iy + (r + 0.5) * ph)
        parts.append(edge(corner, LAYOUT[node_index], "slot", True, a_size=(0, 0)))
    # Qwen's edges among its nodes.
    for a, b, t in g.edges:
        parts.append(edge(LAYOUT[a], LAYOUT[b], t.replace("_", " "), False, CURVES.get((a, b))))
    # The screen's edges Qwen drew ("vision" -> node); a repeated edge is drawn once.
    for b, t in dict.fromkeys(g.vision):
        parts.append(edge(vision_from[b], LAYOUT[b], t, False, vision_ctrl.get(b), a_size=(0, 0)))
    # Edges into the action: Qwen's own ("informs"), and System 1's (controls, readout).
    for a, t in g.action:
        added = t in ("controls", "readout")
        parts.append(edge(LAYOUT[a], ACTION, t, added, CURVES.get((a, "action")),
                          b_size=(130, 60)))  # fmt: skip
    # Every patch reads into the action (System 1's skip connection).
    parts.append(edge((ix + iw / 2, iy + ih), ACTION, "reads (all 576 patches)", True,
                      (760, 720), a_size=(0, 0), b_size=(130, 60)))  # fmt: skip
    # Nodes over edges.
    for i, n in enumerate(g.nodes):
        color = BELIEF if i < n_beliefs else COMMAND
        parts.append(node(LAYOUT[i], n.type, n.text, color, n.slot))
    ax, ay = ACTION
    parts.append(
        f'<rect x="{ax - 65}" y="{ay - 30}" width="130" height="60" rx="30" fill="{INK}"/>'
        f'<text x="{ax}" y="{ay - 4}" text-anchor="middle" font-size="11" fill="#d8d7d2" '
        f'letter-spacing="0.5">ACTION</text><text x="{ax}" y="{ay + 15}" text-anchor="middle" '
        f'font-size="14" font-weight="600" fill="#ffffff">step vector</text>'
    )
    parts.append(legend())
    defs = "".join(
        f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{color}"/></marker>'
        for name, color in (("qwen", EDGE), ("added", ADDED))
    )
    style = (".halo { paint-order: stroke; stroke: #ffffff; stroke-width: 4px; "
             "stroke-linejoin: round; }")  # fmt: skip
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="Inter, Helvetica, Arial, sans-serif"><defs>{defs}</defs>'
        f"<style>{style}</style>"
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>' + "\n".join(parts) + "</svg>\n"
    )


def legend() -> str:
    """Node categories and edge styles, bottom left."""
    x, y = 24, 500
    items = [(VISION, "vision (patch nodes)"), (BELIEF, "Qwen belief node"),
             (COMMAND, "Qwen command node"), (INK, "action node")]  # fmt: skip
    out = []
    for i, (color, label) in enumerate(items):
        yy = y + i * 24
        out.append(f'<rect x="{x}" y="{yy - 11}" width="16" height="14" rx="3" fill="{color}" '
                   f'fill-opacity="{1 if color == INK else 0.25}" stroke="{color}" '
                   f'stroke-width="2"/><text x="{x + 24}" y="{yy + 1}" font-size="13" '
                   f'fill="{INK}">{label}</text>')  # fmt: skip
    for i, (dashed, label) in enumerate([(False, "edge Qwen wrote"),
                                         (True, "edge System 1 adds")]):  # fmt: skip
        yy = y + i * 24
        color, dash = (ADDED, ' stroke-dasharray="6 4"') if dashed else (EDGE, "")
        out.append(f'<line x1="{x + 190}" y1="{yy - 4}" x2="{x + 230}" y2="{yy - 4}" '
                   f'stroke="{color}" stroke-width="1.6"{dash}/><text x="{x + 238}" '
                   f'y="{yy + 1}" font-size="13" fill="{INK}">{label}</text>')  # fmt: skip
    return "\n".join(out)


def main() -> None:
    """Command line (module docstring)."""
    eval_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    row = tick(eval_dir)
    (out_dir / "example_graph.svg").write_text(svg(row, frame_png(eval_dir)))
    print("wrote", out_dir / "example_graph.svg")


if __name__ == "__main__":
    main()
