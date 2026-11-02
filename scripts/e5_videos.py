"""Side-by-side rollout videos of two E5 arms on the worlds where one won and the other did not.

    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... python scripts/e5_videos.py B A --task zombie
    python scripts/e5_videos.py B "test 2" --task sheep --which both

Arms are named by their labels in ``e5_compare.LABELS`` (A, B, "test 1",
"test 2"); their evaluation files must already be fetched
(``scripts/e5_compare.py --fetch``). For each chosen world it writes
``outputs/e5/videos/<first>_vs_<second>/<task>-<index>.mp4``: the first arm
on the left, the second on the right, both 640×360 at the game's 20 frames a
second. A panel whose trial was won ends at the kill, so its last frame is
held for the rest of the other panel. Each panel is captioned with what that
arm's policy read at every System 2 tick (``captions``); the right panel
counts ticks. ``overview.png`` puts one row per world: the first arm's last
frame, then the second arm every 5 s.

``--which first-only`` (default) picks the worlds the first arm won and the
second did not; ``both`` and ``second-only`` likewise. An evaluation records
video for its first ``videos_per_task`` trials (B: 6), so a panel without a
recording is a grey card. Needs ``ffmpeg`` with libass (``ass`` filter).
Free: local files and the Volume's videos only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from typing import TYPE_CHECKING, Any

import e5_compare  # this directory is on sys.path when the script runs

from mcgnn.evaluation import compare

if TYPE_CHECKING:
    from pathlib import Path

FPS = 20  # one video frame per 20 Hz game tick (stages.evaluate)
PANEL_W, PANEL_H = 640, 360
TILE_W, TILE_H = 240, 135
OVERVIEW_SECONDS = (3, 8, 13, 18, 23, 29)
MODULES = {
    "qwen_dense": "plain transformer",
    "qwen_transformer": "graph transformer",
    "qwen_gcn": "graph convolution",
}
VIEWS = {"full": "full graph", "phrases": "commands as phrases", "commands": "command subgraph"}
# ASS subtitles: white text on a translucent black box (BorderStyle 3), top-left
# (Alignment 7). "Cap" is a caption, "Head" the yellow panel title above it.
_STYLE_FIELDS = (
    "Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
    "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
_BOX = "0,0,0,100,100,0,0,3,4,0,7,8,8"
ASS_HEADER = "\n".join(
    [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {PANEL_W}",
        f"PlayResY: {PANEL_H}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        f"Format: {_STYLE_FIELDS}",
        f"Style: Cap,DejaVu Sans,13,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,0,{_BOX},34,1",
        f"Style: Head,DejaVu Sans,15,&H0000FFFF,&H00FFFFFF,&H00000000,&H90000000,1,{_BOX},6,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        "",
    ]
)


# ---------------------------------------------------------------------------------------------
# What each arm reads, and its captions
# ---------------------------------------------------------------------------------------------
def arm_reads(arm: str) -> dict[str, Any]:
    """The arm's graph module and view, from the training record it was evaluated with."""
    config = json.loads((e5_compare.arm_dir(arm) / "train_record.json").read_text())["config"]
    evaluation = json.loads((e5_compare.arm_dir(arm) / "record.json").read_text())
    return {
        "fusion": config["fusion"],
        # checkpoints saved before views existed read the full graph
        "view": config.get("graph_view", "full"),
        "ticks_per_step": evaluation["summary"].get("ticks_per_step", 4),
    }


def ass_safe(text: str) -> str:
    """Qwen's text inside an ASS line: braces would start an override tag, backslashes an escape."""
    return text.replace("{", "(").replace("}", ")").replace("\\", "/").replace("\n", " ")


def _ts(seconds: float) -> str:
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def belief_parts(tick: dict[str, Any]) -> tuple[str, str]:
    """(the belief nodes as "type: text", the edges among them) of one System 2 tick."""
    if not tick.get("belief_valid"):
        return "(belief graph invalid this tick)", ""
    belief = tick.get("belief") or {}
    by_id = {n["id"]: n for n in belief.get("nodes", [])}
    nodes = "; ".join(f"{n['type']}: {n['text']}" for n in by_id.values() if n["type"] != "task")
    links, screen = [], 0
    for e in belief.get("edges", []):
        if e["from"] == "vision":
            screen += 1
        elif e["from"] in by_id and e["to"] in by_id:
            links.append(f"{by_id[e['from']]['text']} -{e['type']}-> {by_id[e['to']]['text']}")
    edges = (f"screen->{screen} nodes; " if screen else "") + "; ".join(links)
    return nodes[:220], edges[:220]


def caption(tick: dict[str, Any], reads: dict[str, Any]) -> str:
    r"""What the policy read at this tick, in ASS markup (``\N`` breaks a line).

    Full view: the belief nodes (read without edges by the plain transformer),
    then, for a graph module, the edges in yellow, then the commands. A reduced
    view reads the commands only; Qwen's beliefs are shown greyed as written
    but not read.
    """
    nodes, edges = belief_parts(tick)
    commands = ", ".join(tick.get("written_phrases") or []) or "(none)"
    if reads["view"] == "full":
        plain = reads["fusion"] == "qwen_dense"
        text = f"Nodes{' (no edges)' if plain else ''}: {ass_safe(nodes)}"
        if not plain:
            text += f"\\N{{\\c&H66FFFF&}}Edges: {ass_safe(edges) or '(none)'}{{\\c&HFFFFFF&}}"
        return text + f"\\NCommands: {ass_safe(commands)}"
    return (
        f"Reads commands: {ass_safe(commands)}"
        f"\\N{{\\c&H909090&}}Qwen also wrote (not read): {ass_safe(nodes)}"
    )


def captions(ticks: list[dict[str, Any]], reads: dict[str, Any], header: str, end_s: float) -> str:
    """The whole panel's ASS file: a header line and one caption per System 2 tick.

    Tick ``j`` was answered at step ``ticks[j]["step"]`` and is read until the
    next tick; a step lasts ``ticks_per_step`` frames.
    """
    step_s = reads["ticks_per_step"] / FPS
    lines = [ASS_HEADER, f"Dialogue: 0,{_ts(0)},{_ts(end_s)},Head,,0,0,0,,{ass_safe(header)}\n"]
    for j, tick in enumerate(ticks):
        start = tick["step"] * step_s
        stop = ticks[j + 1]["step"] * step_s if j + 1 < len(ticks) else end_s
        times = f"{_ts(start)},{_ts(min(stop, end_s))}"
        lines.append(f"Dialogue: 0,{times},Cap,,0,0,0,,{caption(tick, reads)}\n")
    return "".join(lines)


# ---------------------------------------------------------------------------------------------
# Files and ffmpeg
# ---------------------------------------------------------------------------------------------
def video_path(arm: str, task: str, index: int) -> Path:
    """Where the trial's recording is kept locally (fetched from the Volume when missing)."""
    return e5_compare.arm_dir(arm) / "videos" / f"kill_entity-{task}-{index:02d}.mp4"


def fetch_video(volume: Any, arm: str, key: str, task: str, index: int) -> Path | None:
    """The trial's recording, downloaded once; None when the evaluation did not record it."""
    local = video_path(arm, task, index)
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = b"".join(volume.read_file(f"results/{key}/videos/{local.name}"))
    except FileNotFoundError:
        return None
    local.write_bytes(data)
    return local


def font_file() -> str:
    """A monospace bold font for the burnt-in labels (fontconfig's match for DejaVu Sans Mono)."""
    return subprocess.run(
        ["fc-match", "-f", "%{file}", "DejaVu Sans Mono:bold"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _drawtext_safe(text: str) -> str:
    """A label inside ffmpeg's drawtext: ``:`` separates options and ``'`` quotes them."""
    return text.replace("\\", "/").replace(":", "\\:").replace("'", "")


def ffmpeg(*args: str) -> None:
    """Run ffmpeg quietly (errors only), overwriting the output; a failure raises."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _label(font: str, text: str, where: str, size: int, colour: str, extra: str = "") -> str:
    """A drawtext filter: ``text`` at ``where`` (``x=..:y=..``) on a translucent black box."""
    return (
        f"drawtext=fontfile={font}:text='{text}':{where}:fontsize={size}:fontcolor={colour}"
        f":box=1:boxcolor=black@0.6:boxborderw=6{extra}"
    )


def panel_filter(
    index: int, video: Path | None, ass: Path, end_s: float, kill_s: float | None, counter: bool
) -> str:
    """One panel's filter chain: the video held to ``end_s`` (or a grey card), captions, marks."""
    font = font_file()
    centre = "x=(w-tw)/2:y=h/2"
    if video is None:
        card = f"color=c=0x303030:s={PANEL_W}x{PANEL_H}:r={FPS}:d={end_s},format=yuv420p"
        chain = f"{card}," + _label(font, "no video recorded for this trial", centre, 20, "white")
    else:  # hold the last frame until the longer panel ends
        chain = (
            f"[{index}:v]tpad=stop_mode=clone:stop_duration={end_s}"
            f",trim=duration={end_s},setpts=PTS-STARTPTS"
        )
    chain += f",ass={ass}"
    if kill_s is not None:
        held = f":enable='gte(t,{kill_s:.2f})'"
        chain += "," + _label(font, "KILLED - last frame held", centre + "+20", 22, "yellow", held)
    if counter:  # the game tick, from the video time
        ticks = f"tick %{{eif\\:t*{FPS}\\:d}}"
        chain += "," + _label(font, ticks, "x=w-tw-8:y=h-60", 16, "white")
    return chain


def header(label: str, reads: dict[str, Any], trial: compare.Trial) -> str:
    """The panel title: arm, module, view, and how the trial ended."""
    ending = (
        f"{trial.task} killed at tick {trial.steps}"
        if trial.success
        else f"no kill in {trial.steps} ticks"
    )
    return f"{label} ({MODULES[reads['fusion']]}, {VIEWS[reads['view']]}) - {ending}"


def compose(
    pair: tuple[str, str], task: str, index: int, videos: list[Path | None], out: Path
) -> None:
    """Write the side-by-side clip of one world."""
    trials = [compare.load_trials(e5_compare.arm_dir(a))[(task, index)] for a in pair]
    reads = [arm_reads(a) for a in pair]
    durations = [t.steps / FPS + 0.05 for t in trials]
    end_s = max(durations)
    inputs, filters = [], []
    n_inputs = 0
    for side, (arm, trial, r, video) in enumerate(zip(pair, trials, reads, videos, strict=True)):
        ticks = compare.load_per_trial(e5_compare.arm_dir(arm), "graphs.jsonl", "ticks")[
            (task, index)
        ]
        ass = out.with_name(f"{out.stem}-{side}.ass")
        ass.write_text(captions(ticks, r, header(e5_compare.LABELS[arm], r, trial), end_s))
        if video is not None:
            inputs += ["-i", str(video)]
        kill = trial.steps / FPS if trial.success else None
        filters.append(
            panel_filter(n_inputs, video, ass, end_s, kill, counter=side == 1) + f"[p{side}]"
        )
        n_inputs += video is not None
    graph = ";".join(filters) + ";[p0][p1]hstack=inputs=2[v]"
    h264 = ("-c:v", "libx264", "-crf", "25", "-preset", "veryfast", "-pix_fmt", "yuv420p")
    ffmpeg(
        *inputs, "-filter_complex", graph, "-map", "[v]", *h264, "-movflags", "+faststart", str(out)
    )


def duration(video: Path) -> float:
    """The video's length in seconds (ffprobe)."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(probe.stdout)


def tile(src: Path | None, at: float | None, label: str, out: Path) -> None:
    """A ``TILE_W``×``TILE_H`` PNG: the frame at ``at`` seconds (None: the last), or a grey card.

    A won trial's video ends at the kill, so a time past its end takes the
    last frame, as the clips hold it. ffmpeg writes nothing, and still exits
    0, when asked for a frame past the end; the check below turns that into
    an error here rather than a missing tile later.
    """
    text = _label(font_file(), _drawtext_safe(label), "x=4:y=4", 13, "yellow")
    if src is None:
        args = ["-f", "lavfi", "-i", f"color=c=0x222222:s={TILE_W}x{TILE_H},format=rgb24"]
    elif at is None or at >= duration(src) - 0.1:
        args = ["-sseof", "-0.1", "-i", str(src)]
    else:
        args = ["-ss", str(at), "-i", str(src)]
    frame = f"scale={TILE_W}:{TILE_H},format=rgb24,{text}"
    out.unlink(missing_ok=True)
    ffmpeg(*args, "-frames:v", "1", "-update", "1", "-vf", frame, str(out))
    if not out.exists():
        raise RuntimeError(f"ffmpeg wrote no frame for {out} (from {src} at {at} s)")


def overview(
    pair: tuple[str, str], task: str, worlds: list[tuple[int, list[Path | None]]], out: Path
) -> None:
    """One row per world: the first arm's last frame, then the second arm every 5 s."""
    first, second = (e5_compare.LABELS[a] for a in pair)
    rows = []
    for index, (left, right) in worlds:
        tiles = []
        tile(
            left,
            None,
            f"{first} #{index} {'end' if left else '(no video)'}",
            out.with_name(f"tile-{index}-0.png"),
        )
        tiles.append(out.with_name(f"tile-{index}-0.png"))
        for c, s in enumerate(OVERVIEW_SECONDS, start=1):
            path = out.with_name(f"tile-{index}-{c}.png")
            tile(right, s, f"{second} tick {s * FPS}", path)
            tiles.append(path)
        row = out.with_name(f"row-{index}.png")
        inputs = [x for p in tiles for x in ("-i", str(p))]
        ffmpeg(*inputs, "-filter_complex", f"hstack=inputs={len(tiles)}", "-update", "1", str(row))
        rows.append(row)
    inputs = [x for p in rows for x in ("-i", str(p))]
    stack = f"vstack=inputs={len(rows)}" if len(rows) > 1 else "null"
    ffmpeg(*inputs, "-filter_complex", stack, "-update", "1", str(out))
    for p in out.parent.glob("tile-*.png"):
        p.unlink()
    for p in out.parent.glob("row-*.png"):
        p.unlink()


def main() -> None:
    """Choose the worlds, fetch their recordings, and write the clips and the overview."""
    import modal

    from mcgnn.modal_e5 import E5_EVALUATED

    by_label = {label: arm for arm, label in e5_compare.LABELS.items()}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", choices=list(by_label), help="left panel")
    parser.add_argument("second", choices=list(by_label), help="right panel")
    parser.add_argument("--task", choices=e5_compare.TASKS, required=True)
    parser.add_argument(
        "--which", choices=("first-only", "second-only", "both"), default="first-only"
    )
    args = parser.parse_args()
    pair = (by_label[args.first], by_label[args.second])
    trials = [compare.load_trials(e5_compare.arm_dir(a)) for a in pair]
    if args.which == "both":
        worlds = sorted(
            i
            for (t, i) in trials[0]
            if t == args.task and trials[0][(t, i)].success and trials[1][(t, i)].success
        )
    else:
        x, y = trials if args.which == "first-only" else trials[::-1]
        worlds = compare.discordant(x, y, args.task)
    out_dir = e5_compare.DATA / "videos" / f"{args.first}_vs_{args.second}".replace(" ", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name("mcgnn-data")
    made = []
    for index in worlds:
        videos = [fetch_video(volume, a, E5_EVALUATED[a], args.task, index) for a in pair]
        if all(v is None for v in videos):
            print("SKIP", args.task, index, "(no recording in either arm)")
            continue
        out = out_dir / f"{args.task}-{index:02d}.mp4"
        compose(pair, args.task, index, videos, out)
        made.append((index, videos))
        print(
            "WROTE",
            out,
            "(missing:",
            [e5_compare.LABELS[a] for a, v in zip(pair, videos, strict=True) if v is None]
            or "none",
            ")",
        )
    if made:
        overview(pair, args.task, made, out_dir / f"overview-{args.task}-{args.which}.png")
        print("WROTE", out_dir / f"overview-{args.task}-{args.which}.png")


if __name__ == "__main__":
    main()
