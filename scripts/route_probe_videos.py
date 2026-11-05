"""Videos of the route probe's planners walking the same test maps, side by side.

    python scripts/route_probe_videos.py train <arm> [--random-rounds]   # once per arm
    python scripts/route_probe_videos.py render

``train`` fits one arm exactly as ``mcgnn.route_probe.run`` did for the
reported runs (seed 0, 200 worlds of width 12, default noise, 2,000 steps) and
caches the model under ``outputs/route_probe/models/`` (the probe's runs did not
keep their models; a retrained model is the same recipe, not the same file).

``render`` draws, for a few test worlds (the reported test sets: seed 1000;
widths 12, 20 and 32), one panel per arm, top down:

- the true terrain: grass shaded by height (lighter is higher), walls dark
  grey, water blue, plank bridges brown (the water under a bridge is not
  drawn), and a black edge wherever two columns differ by 2+ blocks (a climb
  that is impossible);
- the start (green ring), the target (red diamond), and the best route (thin
  white line, the same on every panel);
- the arm's own rollout (``route_probe.rollout.trace``), growing one step per
  frame: yellow line, the agent as a yellow dot, a red cross on a step where it
  tried an impossible move;
- a caption: reached in how many steps and at what cost against the best, or
  failed.

Writes ``outputs/route_probe/videos/world-w<W>-<i>.mp4`` (H.264, 8 frames a
second) and a PNG of each video's last frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from mcgnn.route_probe.observe import Noise
from mcgnn.route_probe.rollout import trace
from mcgnn.route_probe.train import Fitted, fit, make_set, predict
from mcgnn.route_probe.worlds import PLANK, WALL, WATER, World, generate

OUT = Path("outputs/route_probe")
MODELS = OUT / "models"
VIDEOS = OUT / "videos"
PANELS = (
    ("oracle", "oracle (true costs)"),
    ("bellman", "bellman: costs + Bellman-Ford GNN"),
    ("costs_dijkstra", "learned costs + Dijkstra"),
    ("gnn", "generic GNN"),
    ("gnn-rr", "generic GNN, random rounds"),
    ("transformer", "transformer (no edges)"),
    ("vin", "grid VIN"),
)
WORLDS = ((12, 0), (12, 1), (12, 2), (20, 0), (32, 0))  # (width, index in the test set)
FPS = 8


def train(arm: str, random_rounds: bool) -> None:
    """Fit ``arm`` with the reported recipe and cache it (module docstring)."""
    torch.set_num_threads(1)
    name = arm + ("-rr" if random_rounds else "")
    path = MODELS / f"{name}.pt"
    if path.exists():
        print("exists", path)
        return
    data = make_set(0, 12, 200, "train", Noise())
    fitted = fit(arm, data, 2000, 0, random_rounds)
    MODELS.mkdir(parents=True, exist_ok=True)
    assert fitted.model is not None
    torch.save({"arm": arm, "state": fitted.model.state_dict()}, path)
    print("wrote", path, f"{fitted.seconds / 60:.1f} min")


def _load(name: str) -> Fitted | None:
    """A cached arm (``None`` if it has not been trained yet)."""
    from mcgnn.route_probe.arms import build

    if name == "oracle":
        return Fitted("oracle", None, 0.0, 0.0)
    path = MODELS / f"{name}.pt"
    if not path.exists():
        return None
    saved = torch.load(path)
    model = build(saved["arm"])
    model.load_state_dict(saved["state"])
    return Fitted(saved["arm"], model, 0.0, 0.0)


def _test_world(width: int, index: int) -> tuple[World, object]:
    """The ``index``-th test world of ``width``, exactly as the probe scored it."""
    rng = np.random.default_rng([1000, width, 2])  # make_set's stream for the test sets
    from mcgnn.route_probe.observe import observe

    for i in range(index + 1):
        world = generate(rng, width)
        graph = observe(world, Noise(), rng)
        if i == index:
            return world, graph
    raise AssertionError


def _terrain(world: World, cell: int) -> Image.Image:
    """The top-down map of ``world`` (module docstring)."""
    w = world.width
    image = Image.new("RGB", (w * cell, w * cell))
    draw = ImageDraw.Draw(image)
    top: dict[tuple[int, int], int] = {}
    for i, (x, z) in enumerate(world.col.tolist()):
        if (x, z) not in top or world.y[i] > world.y[top[(x, z)]]:
            top[(x, z)] = i
    for (x, z), i in top.items():
        kind, y = int(world.kind[i]), int(world.y[i])
        if kind == WALL:
            colour = (70, 70, 70)
        elif kind == WATER:
            colour = (60, 110, 200)
        elif kind == PLANK:
            colour = (160, 110, 60)
        else:
            shade = min(1.0, 0.35 + 0.15 * y)
            colour = (int(60 * shade), int(200 * shade), int(60 * shade))
        draw.rectangle([z * cell, x * cell, (z + 1) * cell - 1, (x + 1) * cell - 1], fill=colour)
    for (x, z), i in top.items():  # cliff edges: neighbours 2+ blocks apart
        for dx, dz in ((1, 0), (0, 1)):
            j = top.get((x + dx, z + dz))
            if j is not None and abs(int(world.y[i]) - int(world.y[j])) >= 2:
                if dx:
                    draw.line(
                        [z * cell, (x + 1) * cell, (z + 1) * cell, (x + 1) * cell], (0, 0, 0), 2
                    )
                else:
                    draw.line(
                        [(z + 1) * cell, x * cell, (z + 1) * cell, (x + 1) * cell], (0, 0, 0), 2
                    )
    return image


def _centre(world: World, node: int, cell: int) -> tuple[float, float]:
    x, z = world.col[node]
    return (z + 0.5) * cell, (x + 0.5) * cell


def _best_route(world: World, graph) -> list[int]:
    return [world.start] + [
        s.node for s in trace(graph, predict(Fitted("oracle", None, 0, 0), graph))
    ]


def _panel(world, base, best, steps, upto, cell, caption) -> Image.Image:
    """One arm's panel after ``upto`` of its steps."""
    image = base.copy()
    draw = ImageDraw.Draw(image)
    draw.line([_centre(world, n, cell) for n in best], fill=(255, 255, 255), width=1)
    path = [world.start] + [s.node for s in steps[:upto]]
    if len(path) > 1:
        draw.line([_centre(world, n, cell) for n in path], fill=(255, 220, 0), width=3)
    sx, sz = _centre(world, world.start, cell)
    r = cell * 0.4
    draw.ellipse([sx - r, sz - r, sx + r, sz + r], outline=(0, 255, 0), width=3)
    tx, tz = _centre(world, world.target, cell)
    draw.polygon([(tx, tz - r), (tx + r, tz), (tx, tz + r), (tx - r, tz)], fill=(230, 30, 30))
    ax, az = _centre(world, path[-1], cell)
    draw.ellipse([ax - r / 2, az - r / 2, ax + r / 2, az + r / 2], fill=(255, 220, 0))
    if upto and steps[upto - 1].bumped:
        draw.line([ax - r, az - r, ax + r, az + r], fill=(255, 0, 0), width=3)
        draw.line([ax - r, az + r, ax + r, az - r], fill=(255, 0, 0), width=3)
    framed = Image.new("RGB", (image.width, image.height + 34), (20, 20, 20))
    framed.paste(image, (0, 34))
    ImageDraw.Draw(framed).text((4, 2), caption, fill=(255, 255, 255))
    return framed


def _caption(title: str, world: World, steps, upto: int) -> str:
    paid = sum(s.cost for s in steps[:upto])
    done = upto >= len(steps)
    reached = (steps[-1].node if steps else world.start) == world.target
    status = "walking"
    if done:
        status = "REACHED" if reached else "FAILED"
    best = world.dist[world.start]
    return f"{title}\n{status}: step {upto}/{len(steps)}, cost {paid:.0f} (best {best:.0f})"


def _write_video(frames: list[Image.Image], path: Path) -> None:
    import av

    with av.open(str(path), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS, options={"profile": "baseline"})
        stream.width = frames[0].width - frames[0].width % 2
        stream.height = frames[0].height - frames[0].height % 2
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            array = np.asarray(frame)[: stream.height, : stream.width]
            for packet in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def render() -> None:
    """Draw every world in ``WORLDS`` with every trained arm (module docstring)."""
    arms = [(name, title, _load(name)) for name, title in PANELS]
    missing = [name for name, _, f in arms if f is None]
    if missing:
        print("not trained yet (skipped):", ", ".join(missing))
    arms = [(name, title, f) for name, title, f in arms if f is not None]
    VIDEOS.mkdir(parents=True, exist_ok=True)
    for width, index in WORLDS:
        world, graph = _test_world(width, index)
        cell = 20 if width <= 20 else 14
        base = _terrain(world, cell)
        best = _best_route(world, graph)
        runs = [(title, trace(graph, predict(f, graph))) for _, title, f in arms]
        longest = max(len(s) for _, s in runs)
        frames = []
        for upto in range(longest + FPS):  # one second held at the end
            panels = [
                _panel(world, base, best, steps, min(upto, len(steps)), cell,
                       _caption(title, world, steps, min(upto, len(steps))))
                for title, steps in runs
            ]  # fmt: skip
            cols = 4 if len(panels) > 4 else len(panels)
            rows = -(-len(panels) // cols)
            pw, ph = panels[0].size
            sheet = Image.new(
                "RGB", (cols * pw + (cols - 1) * 6, rows * ph + (rows - 1) * 6), (0, 0, 0)
            )
            for k, panel in enumerate(panels):
                sheet.paste(panel, ((k % cols) * (pw + 6), (k // cols) * (ph + 6)))
            frames.append(sheet)
        stem = f"world-w{width}-{index}"
        _write_video(frames, VIDEOS / f"{stem}.mp4")
        frames[-1].save(VIDEOS / f"{stem}-end.png")
        print("wrote", VIDEOS / f"{stem}.mp4", f"({len(frames)} frames)")


def main() -> None:
    """Parse the command line (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("arm")
    t.add_argument("--random-rounds", action="store_true")
    sub.add_parser("render")
    args = parser.parse_args()
    if args.command == "train":
        train(args.arm, args.random_rounds)
    else:
        render()


if __name__ == "__main__":
    sys.exit(main())
