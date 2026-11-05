"""Videos of VPT's recorded play (``mcgnn.waypoint.rollouts``), with what it pressed.

    python scripts/waypoint_rollout_videos.py

For each recorded data set in ``outputs/waypoint/`` and a few of its episodes,
writes ``outputs/waypoint/videos/<data set>-seed<seed>.mp4``: the 128 × 128
frames VPT saw, enlarged 3×, at the game's 20 frames a second, with a caption
bar: the tick, the keys pressed (forward, attack, jump), **SCRIPTED TURN** on
the ticks where the recorder turned the camera, and the position and yaw.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("outputs/waypoint")
EPISODES = {
    "rollouts-v1": (0, 8, 3),  # rl-from-foundation-2x: typical, the one that walked most, the least
    "rollouts-foundation-model-2x": (0, 2),
    "rollouts-foundation-model-2x-turns": (0, 1, 5),
}
SCALE, BAR, FPS = 3, 44, 20


def _frame(image: np.ndarray, caption: str, scripted: bool) -> np.ndarray:
    big = Image.fromarray(image).resize((128 * SCALE, 128 * SCALE), Image.NEAREST)
    out = Image.new("RGB", (big.width, big.height + BAR), (20, 20, 20))
    out.paste(big, (0, BAR))
    draw = ImageDraw.Draw(out)
    draw.text((4, 3), caption, fill=(255, 255, 255))
    if scripted:
        draw.rectangle(
            [0, BAR, big.width - 1, big.height + BAR - 1], outline=(255, 60, 60), width=4
        )
    return np.asarray(out)


def write(episode: Path, out: Path) -> None:
    """One episode's video (module docstring)."""
    import av

    with np.load(episode) as f:
        frames, pos = f["frames"], f["pos"]
        keys = {k: f[k] for k in ("forward", "attack", "jump")}
        scripted = f["scripted"] if "scripted" in f else np.zeros(len(pos), np.uint8)
    with av.open(str(out), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS, options={"profile": "baseline"})
        stream.width, stream.height = 128 * SCALE, 128 * SCALE + BAR
        stream.pix_fmt = "yuv420p"
        for t in range(len(frames)):
            pressed = " ".join(k for k, v in keys.items() if v[t]) or "-"
            turn = "  SCRIPTED TURN" if scripted[t] else ""
            caption = (
                f"{episode.parent.name} {episode.stem}  t={t / FPS:5.1f}s  keys: {pressed}{turn}\n"
                f"x {pos[t, 0]:.1f}  z {pos[t, 2]:.1f}  yaw {pos[t, 3]:.0f}"
            )
            image = _frame(frames[t], caption, bool(scripted[t]))
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    """Write every video in ``EPISODES`` whose episode file is present."""
    videos = ROOT / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for folder, seeds in EPISODES.items():
        for seed in seeds:
            episode = ROOT / folder / f"seed{seed}.npz"
            if episode.exists():
                write(episode, videos / f"{folder}-seed{seed}.mp4")
                print("wrote", videos / f"{folder}-seed{seed}.mp4")


if __name__ == "__main__":
    main()
