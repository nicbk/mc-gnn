"""GIFs of trained crafting policies acting in the simulator, from the stored v6 evaluation videos.

For the final report (2026-12-11). The v6 evaluation (``mcgnn.crafting.run_eval``) recorded a
captioned MP4 of the first trials of some segments: trials ``k < 2`` of every held-out recipe on
the empty grid (group ``held``), and trial ``k = 0`` of every held-out recipe from the shifted
start (group ``held_shift``). Each video shows every tick with the run label, the recipe, the
current decision as an arrow, and the outcome banner (``evaluate._Writer``). This script turns
four of those videos into GIFs. Nothing is re-simulated, and no paid compute is used.

**Trials** (``TRIALS``; each must exist with the stated outcome, or the script stops):

1. **Arm 1** (``gps_plain``, plain GPS without position), diamond pickaxe, held-out empty grid,
   fold 0 seed 0, ``k = 0``. Arm 1 crafts nothing in any condition (0/222). This trial ends
   STUCK, its most common ending on the held-out empty grid (61 of 95).
2. **Arm 2** (``gps_slot_ids``, GPS + slot IDs), golden helmet, held-out shifted start, fold 1
   seed 0, ``k = 0``. Fails STUCK, arm 2's most common failure there (61 of 99), after 9
   decisions (its failures' median: 7).
3. **Arm 3** (``gps_gine``, GPS + GINE), the **same trial** as 2: same fold, seed, recipe and
   ``k``, so the same layout, shifted placement and pre-placed first item. Crafts it.
4. **Arm 3** (``gps_gine``), diamond pickaxe, held-out empty grid, fold 0 seed 0, ``k = 0``: the
   same trial as 1. The diamond pickaxe is in no fold's training data (no dataset episode).
   Arm 3 crafted 72 of its 75 trials; this one takes 8 decisions, the most common count among
   them (58 of 72).

Why the golden helmet for 2 and 3: among the 17 shifted-start trials with a video where arm 2
fails and arm 3 succeeds at the same fold and seed, the golden helmet's gap between the two
arms (arm 2 8/20, arm 3 13/20: +0.25) is the closest to their gap over all held-out shifted
trials (+0.22 in ``report.json``; +0.21 pooled, 101/200 against 142/200). Fold 1 seed 4's
golden-helmet trial was rejected because arm 2 fails it in a rare way: it takes the 9 gold
nuggets the lone pre-placed ingot makes (4 of arm 2's 99 shifted failures start that way).

Each trial's facts (outcome, decisions, shifted placement) are read from the stored
``trials.jsonl``, and the arm's pooled rate for that recipe and condition over all its runs is
printed with them. Trial ``k`` is identified by its layout seed (``run_eval.EVAL_SEED``, plus
``SHIFT_SEED`` for shifted trials), the same seed for every arm and run.

**Inputs** (all free): the trial records ``outputs/crafting/eval/v6/<run>/<group>/trials.jsonl``
and ``args.json``, fetched earlier from the Modal Volume, and the videos
``/crafting/eval/v6/<run>/<group>/<recipe>_<k>.mp4`` on the Volume ``mcgnn-data``. The videos are
downloaded once to ``outputs/crafting/rollout_videos`` (``modal volume get``, a free read).

**Output:** ``features/relational-crafting/report/media/rollout-arm<n>-<recipe>-<group>.gif``
and a still PNG of each GIF's last frame (the outcome). See that folder's ``README.md``.

Usage (Pillow is not a project dependency, so it is added for this run only)::

    uv run --extra train --with pillow python scripts/crafting_rollout_gifs.py

with ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET`` set if a video still has to be fetched.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

from mcgnn.crafting.run_eval import EVAL_SEED, SHIFT_SEED

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "outputs/crafting/eval/v6"  # local copies of trials.jsonl and args.json
VIDEOS = ROOT / "outputs/crafting/rollout_videos"  # downloaded MP4s (git-ignored)
OUT = ROOT / "features/relational-crafting/report/media"
VOLUME, VOLUME_DIR = "mcgnn-data", "/crafting/eval/v6"

# The source videos are 640×360 at 20 fps. The crop keeps the caption (top left), the GUI
# (x 233-407, y 97-262) and the outcome banner (x 200-440, y 300-340), and drops the empty
# right half of the frame. The ×2 nearest-neighbour upscale keeps the small captions readable.
CROP = (0, 0, 448, 348)  # (x0, y0, x1, y1) in source pixels
SCALE = 2
TICK_STEP = 2  # every 2nd frame at 100 ms each: 10 fps, real time
FRAME_MS, END_MS = 100, 2500  # the last frame (outcome banner) is held 2.5 s
HEADER_H = 56  # px above the video: the arm and the condition
BACKGROUND, TEXT, DIM = (24, 24, 28), (240, 240, 240), (170, 170, 180)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ARM_NAMES = {
    "gps_plain": "Arm 1 · plain GPS (no position)",
    "gps_slot_ids": "Arm 2 · GPS + slot IDs",
    "gps_gine": "Arm 3 · GPS + GINE",
}
GROUP_NAMES = {
    "held": "held-out recipe, empty grid",
    "held_shift": "held-out recipe, shifted start: recipe moved on the grid, first item pre-placed",
}
ENDINGS = ("success", "stopped", "stuck", "limit")


@dataclass(frozen=True)
class Trial:
    """One recorded evaluation trial to render, and the outcome it must have."""

    arm_number: int
    arm: str  # run-name prefix, e.g. "gps_gine"
    fold: int
    seed: int  # training seed of the run
    group: str  # "held" or "held_shift"
    recipe: str
    k: int  # trial index within the recipe; the video exists for k < the segment's "videos"
    ending: str  # expected: one of ENDINGS

    @property
    def run(self) -> str:
        """The run's name, as on the Volume: ``<arm>_f<fold>_s<seed>``."""
        return f"{self.arm}_f{self.fold}_s{self.seed}"

    @property
    def layout_seed(self) -> int:
        """The trial's layout seed, as ``run_eval.trial_setup`` derives it."""
        return EVAL_SEED + (SHIFT_SEED if self.group.endswith("shift") else 0) + self.k

    @property
    def name(self) -> str:
        """The output file's stem: ``rollout-arm<n>-<recipe>-<group>``."""
        recipe, group = self.recipe.replace("_", "-"), self.group.replace("_", "-")
        return f"rollout-arm{self.arm_number}-{recipe}-{group}"


TRIALS = (
    Trial(1, "gps_plain", 0, 0, "held", "diamond_pickaxe", 0, "stuck"),
    Trial(2, "gps_slot_ids", 1, 0, "held_shift", "golden_helmet", 0, "stuck"),
    Trial(3, "gps_gine", 1, 0, "held_shift", "golden_helmet", 0, "success"),
    Trial(3, "gps_gine", 0, 0, "held", "diamond_pickaxe", 0, "success"),
)


def ending(row: dict) -> str:
    """How a trial ended: success, stopped (the policy chose stop), stuck, or limit (14)."""
    if row["success"]:
        return "success"
    if row["stopped"]:
        return "stopped"
    return "stuck" if row["stuck"] else "limit"


def read_rows(run: str, group: str) -> list[dict]:
    """The stored trial records of one run's group."""
    with open(RECORDS / run / group / "trials.jsonl") as f:
        return [json.loads(line) for line in f]


def trial_record(t: Trial) -> dict:
    """The stored record of trial ``t``; stops if it is missing, unrecorded on video, or differs."""
    args = json.loads((RECORDS / t.run / "args.json").read_text())
    (segment,) = [s for s in args["segments"] if s["group"] == t.group]
    assert t.k < segment.get("videos", 1), f"{t.run} {t.group}: no video for k={t.k}"
    (row,) = [
        r
        for r in read_rows(t.run, t.group)
        if r["recipe"] == t.recipe and r["seed"] == t.layout_seed
    ]
    assert ending(row) == t.ending, f"{t.name}: expected {t.ending}, recorded {ending(row)}"
    return row


def pooled_rate(arm: str, group: str, recipe: str | None = None) -> tuple[int, int]:
    """(successes, trials) of ``arm`` in ``group`` over all its runs; one recipe if given."""
    wins = total = 0
    for path in sorted(RECORDS.glob(f"{arm}_f*_s*/{group}/trials.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if recipe is None or row["recipe"] == recipe:
                wins += row["success"]
                total += 1
    return wins, total


def fetch_video(t: Trial) -> Path:
    """The trial's MP4, downloaded once from the Modal Volume (a free read)."""
    rel = Path(t.run) / t.group / f"{t.recipe}_{t.k}.mp4"
    local = VIDEOS / rel
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["modal", "volume", "get", VOLUME, f"{VOLUME_DIR}/{rel}", str(local)]
        subprocess.run(cmd, check=True)
    return local


def header(t: Trial, width: int) -> Image.Image:
    """The band above the video: which arm, and which evaluation condition."""
    band = Image.new("RGB", (width, HEADER_H), BACKGROUND)
    draw = ImageDraw.Draw(band)
    draw.text((10, 7), ARM_NAMES[t.arm], font=ImageFont.truetype(BOLD, 18), fill=TEXT)
    sub = f"{t.recipe.replace('_', ' ')} · {GROUP_NAMES[t.group]}"
    draw.text((10, 32), sub, font=ImageFont.truetype(FONT, 13), fill=DIM)
    return band


def render(t: Trial) -> Path:
    """Write ``OUT/<name>.gif`` and ``OUT/<name>-end.png``; return the GIF's path."""
    with av.open(str(fetch_video(t))) as container:
        source = [f.to_image() for f in container.decode(video=0)]  # PIL RGB, 640×360
    w, h = (CROP[2] - CROP[0]) * SCALE, (CROP[3] - CROP[1]) * SCALE
    band = header(t, w)
    keep = list(range(0, len(source), TICK_STEP))
    if keep[-1] != len(source) - 1:
        keep.append(len(source) - 1)  # always end on the last frame: the outcome banner
    images = []
    for i in keep:
        canvas = Image.new("RGB", (w, HEADER_H + h), BACKGROUND)
        canvas.paste(band, (0, 0))
        canvas.paste(source[i].crop(CROP).resize((w, h), Image.Resampling.NEAREST), (0, HEADER_H))
        images.append(canvas)
    durations = [FRAME_MS] * len(images)
    durations[-1] = END_MS
    OUT.mkdir(parents=True, exist_ok=True)
    images[-1].save(OUT / f"{t.name}-end.png")
    # One palette per frame without dithering keeps the pixel art and text crisp.
    frames_p = [
        im.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for im in images
    ]
    path = OUT / f"{t.name}.gif"
    frames_p[0].save(
        path, save_all=True, append_images=frames_p[1:], duration=durations, loop=0, optimize=True
    )
    return path


def main() -> None:
    """Check every trial's record, render it, and print its facts."""
    rows = {t: trial_record(t) for t in TRIALS}
    # Trials 2 and 3 are the same trial for two arms, and so are 1 and 4.
    for a, b in ((TRIALS[1], TRIALS[2]), (TRIALS[0], TRIALS[3])):
        ra, rb = rows[a], rows[b]
        assert (a.fold, a.seed, a.group, a.recipe, a.k) == (b.fold, b.seed, b.group, b.recipe, b.k)
        assert (ra["transform"], ra["prefix"]) == (rb["transform"], rb["prefix"])
    for t, row in rows.items():
        path = render(t)
        recipe_wins, recipe_n = pooled_rate(t.arm, t.group, t.recipe)
        group_wins, group_n = pooled_rate(t.arm, t.group)
        print(
            f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB\n"
            f"  {t.run} {t.group} {t.recipe} k={t.k} (layout seed {t.layout_seed}): "
            f"{ending(row)} after {len(row['decisions'])} decisions; "
            f"transform {row['transform']}, set-up {row['prefix']}\n"
            f"  {t.arm} pooled over its runs: {t.recipe} {recipe_wins}/{recipe_n}, "
            f"all {t.group} {group_wins}/{group_n}"
        )


if __name__ == "__main__":
    main()
