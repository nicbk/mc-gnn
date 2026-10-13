"""E2b: can Qwen3.5 find a described object, and does Iterative Narrowing help?

Experiment E2b of features/system2-graph. E2 (``scripts/modal_qwen_probe.py``)
asked Qwen to plan *and* point, and scored it against noisy truths: tracker
masks for sheep, the human's next click for menus. E2b separates grounding
from planning. Qwen is told *what* to point at (a referring expression, as in
ScreenSpot) and is scored against truths that do not depend on our tracker:

- **sheep** (query "a sheep"): frames of the 77 SAM 2 calibration clips
  (``scripts/modal_target_check.py``), on steps where SAM 2's pixel mask of the
  attacked sheep is not empty. Hit: the point is within ``SHEEP_RADIUS_PX`` of
  the mask (``sheep_10px``); also reported: inside it (``sheep_in_mask``). A
  point on a *different* sheep counts as a miss, so this is a lower bound.
- **result slot** (query "the crafting table in the crafting result slot"):
  ``craft_item:crafting_table`` clips. The last click with a menu open before
  the craft event (frame 87) takes the crafted table from the result slot,
  so its cursor position is the slot (checked by eye on 8 clips, 2026-10-12).
  Frames are the 2 s before that click on which the slot visibly holds an
  item (``result_slot_frames``) and the cursor is not yet on it (no
  "Crafting Table" tooltip). Hit: within ``SLOT_RADIUS_PX`` of the click
  (``slot_8px``, inside the 16 px slot); also reported within 20 px.

Each frame gets the first prediction on the whole frame (``GROUND_PROMPT``)
and ``NARROW_ROUNDS`` rounds of Iterative Narrowing (Nguyen, arXiv
2411.13591; ``mcgnn.system2.Pointer.ground``). Every round is scored, so
round 0 against the last round is the narrowing comparison, with the same
prompt, frames and model. E2's next-click score stays the separate
"planning" number.

Pass (fixed before the run), on the last round: ``sheep_10px`` ≥ 0.80 and
``slot_8px`` ≥ 0.60.

Steps, all outputs on the ``mcgnn-data`` Volume:

1. ``prepare`` (CPU): samples and decodes the frames and writes them with
   their truths to ``/vol/checks/grounding-probe/frames-<key>.npz``.
2. ``ground`` (one L4 per model, in parallel): writes
   ``/vol/checks/grounding-probe/<frames key>/<model>-<key>/results.json`` and
   ``examples/*.png``.

Keys hash the inputs, this script, its two sibling scripts and
``mcgnn.system2``, so a relaunch returns the stored result. Hard stops: 15 min
(CPU), 25 min (each L4); ``retries=0``. Launch from the repository root (the
outputs are then downloaded to ``outputs/grounding_probe/``):

    uv run modal run scripts/modal_grounding_probe.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal
import numpy as np
import numpy.typing as npt

# The sibling scripts are imported for their tested helpers (frame decoding, the
# spread sample, the Volume's sources). Locally they sit beside this file; in the
# container they are copied beside it (image below).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_qwen_probe as e2
import modal_target_check as calib

from mcgnn import costs, runs
from mcgnn.modal_app import VOLUME_MOUNT, Resources, hf_secret, volume

HERE = Path(__file__).resolve().parent
image = e2.probe_image.add_local_file(
    HERE / "modal_qwen_probe.py", "/root/modal_qwen_probe.py"
).add_local_file(HERE / "modal_target_check.py", "/root/modal_target_check.py")
app = modal.App("mcgnn-grounding-probe", image=image)

# -- What is measured (part of the cache keys) ------------------------------------------------
MODELS = e2.MODELS  # the same pinned Qwen3.5-4B and 9B
SHEEP, SLOT = "sheep", "result_slot"
TASKS = (SHEEP, SLOT)
QUERIES = {SHEEP: "a sheep", SLOT: "the crafting table in the crafting result slot"}
CRAFT_EVENT = "craft_item:crafting_table"
# The SAM 2 calibration run whose masks are the sheep truth (features/system2-graph/
# status.md, 2026-10-12). Its results.json is checked against CALIBRATION_EXPECTS.
CALIBRATION_KEY = "f59324c35e7ede1b"
CALIBRATION_EXPECTS = {"event": "kill_entity:sheep", "sam_revision": calib.SAM_REVISION}
MIN_MASK_PX = 40  # sheep frames: SAM's mask has at least this many pixels
FRAMES_PER_TASK = 150
SEED = 0  # the frame sample; each task draws from its own generator
BATCH = 8
LOOKBACK_FRAMES = 40  # result-slot frames: at most 2 s (20 Hz) before the click
SLOT_BOX_PX = 2  # the slot check looks at a (2k+1)^2 box around the click
SLOT_GREY = 139  # an empty inventory slot's inner colour (RGB 139, 139, 139)
SLOT_GREY_TOL = 6
EMPTY_SLOT_SHARE = 0.5  # the slot holds an item if fewer of the box's pixels are slot grey
CURSOR_CLEAR_PX = 24.0  # the cursor (and its tooltip) is this far from the slot
SHEEP_RADIUS_PX = 10.0  # half a 20 px patch
SLOT_RADIUS_PX = 8.0  # half a 16 px slot
PASS = {"sheep_10px": 0.80, "slot_8px": 0.60}
N_EXAMPLES = 8  # annotated images per task and model

# -- Resources ---------------------------------------------------------------------------------
PREP_RES = Resources(cpu=8.0, memory_mb=16 * 1024)
PROBE_RES = e2.PROBE_RES  # L4, 4 CPU, 32 GiB
OUT_ROOT = Path(VOLUME_MOUNT) / "checks" / "grounding-probe"
CALIB_DIR = Path(VOLUME_MOUNT) / "checks" / "target-check" / CALIBRATION_KEY
LOCAL_OUT = Path("outputs") / "grounding_probe"
READERS = 16  # parallel small-file reads (Volume I/O rules)


def _scripts_sha256() -> str:
    """This script and the two it imports, hashed together."""
    h = hashlib.sha256()
    for name in ("modal_grounding_probe.py", "modal_qwen_probe.py", "modal_target_check.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


# ============================================================================================
# Truths (pure functions, tested locally)
# ============================================================================================
def last_menu_click(
    actions: npt.NDArray[np.floating], state: npt.NDArray[np.floating]
) -> tuple[int, float, float] | None:
    """``(frame, x, y)`` of the last click with a menu open at or before the event frame."""
    from mcgnn.targets.hindsight import EVENT_FRAME, menu_clicks

    before = [c for c in menu_clicks(actions, state) if c[0] <= EVENT_FRAME]
    return before[-1] if before else None


def slot_grey_share(frame: npt.NDArray[np.uint8], x: float, y: float) -> float:
    """Share of the box around ``(x, y)`` that is empty-slot grey (1.0 = an empty slot).

    Args:
        frame: ``(360, 640, 3)`` uint8 RGB.
        x: the slot's x in frame pixels.
        y: the slot's y in frame pixels.
    """
    cx, cy, k = round(x), round(y), SLOT_BOX_PX
    box = frame[max(cy - k, 0) : cy + k + 1, max(cx - k, 0) : cx + k + 1].reshape(-1, 3)
    grey = np.abs(box.astype(np.int16) - SLOT_GREY).max(1) <= SLOT_GREY_TOL
    return float(grey.mean())


def result_slot_frames(
    state: npt.NDArray[np.floating], click: tuple[int, float, float], grey: dict[int, float]
) -> list[int]:
    """Frames on which the result slot shows the crafted item and the cursor is elsewhere.

    Walks back from the frame before the click while the menu is open and the
    slot holds an item (``grey[f] < EMPTY_SLOT_SHARE``), at most
    ``LOOKBACK_FRAMES``. Only this unbroken run counts: earlier "non-empty"
    readings may be the same pixel under a different layout (the recipe book
    shifts the inventory sideways). Of the run, frames with the cursor at
    least ``CURSOR_CLEAR_PX`` from the slot are kept.

    Args:
        state: ``(T, 6)`` GameWAM state (cursor x, y in columns 2, 3; menu open in 5).
        click: the result-slot click, ``(frame, x, y)``.
        grey: ``slot_grey_share`` of each frame in the look-back window.

    Returns:
        Frame indices, ascending.
    """
    from mcgnn.targets.hindsight import CURSOR_X, CURSOR_Y, GUI_OPEN

    f0, x, y = click
    kept = []
    for f in range(f0 - 1, max(f0 - 1 - LOOKBACK_FRAMES, -1), -1):
        if state[f, GUI_OPEN] < 0.5 or grey[f] >= EMPTY_SLOT_SHARE:
            break
        if np.hypot(state[f, CURSOR_X] - x, state[f, CURSOR_Y] - y) >= CURSOR_CLEAR_PX:
            kept.append(f)
    return sorted(kept)


def sheep_steps(
    pixels_packed: npt.NDArray[np.uint8], step_offsets: npt.NDArray[np.int64], clip: int
) -> list[int]:
    """Steps of calibration clip ``clip`` whose SAM mask has at least ``MIN_MASK_PX`` pixels."""
    rows = pixels_packed[int(step_offsets[clip]) : int(step_offsets[clip + 1])]
    counts = np.unpackbits(rows, axis=-1).reshape(len(rows), -1).sum(1)
    return np.flatnonzero(counts >= MIN_MASK_PX).tolist()


def score_point(
    task: str,
    point: tuple[float, float] | None,
    mask: npt.NDArray[np.bool_] | None,
    click: tuple[float, float] | None,
) -> dict[str, Any]:
    """One prediction against its truth.

    Args:
        task: ``SHEEP`` or ``SLOT``.
        point: the predicted ``(x, y)`` frame pixels, or None (no valid answer).
        mask: sheep: SAM's ``(360, 640)`` bool mask.
        click: result slot: the true ``(x, y)``.

    Returns:
        Sheep: ``sheep_in_mask``, ``sheep_10px``, ``dist_px`` (to the nearest
        mask pixel, 0 inside). Slot: ``slot_8px``, ``slot_20px``, ``dist_px``.
        Misses with ``dist_px`` None when there is no point.
    """
    if task == SHEEP:
        assert mask is not None
        if point is None:
            return {"sheep_in_mask": False, "sheep_10px": False, "dist_px": None}
        h, w = mask.shape
        px, py = min(int(point[0]), w - 1), min(int(point[1]), h - 1)
        ys, xs = np.nonzero(mask)
        dist = float(np.hypot(xs + 0.5 - point[0], ys + 0.5 - point[1]).min())
        inside = bool(mask[py, px])
        dist = 0.0 if inside else dist
        return {"sheep_in_mask": inside, "sheep_10px": dist <= SHEEP_RADIUS_PX, "dist_px": dist}
    assert click is not None
    if point is None:
        return {"slot_8px": False, "slot_20px": False, "dist_px": None}
    dist = float(np.hypot(point[0] - click[0], point[1] - click[1]))
    return {"slot_8px": dist <= SLOT_RADIUS_PX, "slot_20px": dist <= 20.0, "dist_px": dist}


def summarise(records: list[dict[str, Any]], rounds: int) -> dict[str, Any]:
    """Per task and round: hit rates (Wilson 95%) and the median distance; pass on the last round.

    Args:
        records: per frame, ``task`` and ``rounds``: a list of ``rounds + 1``
            ``score_point`` dicts.
        rounds: narrowing rounds (the last round index is ``rounds``).
    """
    metrics = {SHEEP: ("sheep_10px", "sheep_in_mask"), SLOT: ("slot_8px", "slot_20px")}
    out: dict[str, Any] = {}
    for task in TASKS:
        rs = [r for r in records if r["task"] == task]
        out[task] = [
            {
                **{m: e2._rate([r["rounds"][k][m] for r in rs]) for m in metrics[task]},
                "median_dist_px": e2._median([r["rounds"][k]["dist_px"] for r in rs]),
                "no_point": e2._rate([r["rounds"][k]["dist_px"] is None for r in rs]),
            }
            for k in range(rounds + 1)
        ]
    observed = {
        "sheep_10px": out[SHEEP][-1]["sheep_10px"]["rate"],
        "slot_8px": out[SLOT][-1]["slot_8px"]["rate"],
    }
    passed = {k: v is not None and v >= PASS[k] for k, v in observed.items()}
    return {"tasks": out, "pass": {**passed, "all": all(passed.values())}, "observed": observed}


# ============================================================================================
# Step 1: frames and truths (CPU)
# ============================================================================================
def _frames_config(sources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "calibration_key": CALIBRATION_KEY,
        "extract_keys": [s["extract_key"] for s in sources],
        "queries": QUERIES,
        "craft_event": CRAFT_EVENT,
        "min_mask_px": MIN_MASK_PX,
        "frames_per_task": FRAMES_PER_TASK,
        "seed": SEED,
        "slot_rule": [
            LOOKBACK_FRAMES,
            SLOT_BOX_PX,
            SLOT_GREY,
            SLOT_GREY_TOL,
            EMPTY_SLOT_SHARE,
            CURSOR_CLEAR_PX,
        ],
        "scripts_sha256": _scripts_sha256(),
    }


def _raw_reader(sources: list[dict[str, Any]], clips: list[tuple[int, int, str]]) -> Any:
    """A function ``(source, clip_id) -> (parquet bytes, video bytes)`` for the given clips.

    Args:
        sources: ``modal_target_check.load_sources()``.
        clips: ``(source, shard, clip_id)`` of every clip to be read.
    """
    from mcgnn.stages.pack import pack_paths, read_index

    # Extract shard k was encoded from packs k, k + n_shards, … (as the extract stage).
    pack_ids = sorted(
        {
            (src, p)
            for src, shard, _ in clips
            for p in range(shard, sources[src]["n_packs"], sources[src]["n_shards"])
        }
    )
    with ThreadPoolExecutor(READERS) as pool:
        indexes = list(pool.map(lambda sp: read_index(sources[sp[0]]["pack_dir"], sp[1]), pack_ids))
    where = {
        (src, str(e["row"]["clip_id"])): (pack, e)
        for (src, pack), entries in zip(pack_ids, indexes, strict=True)
        for e in entries
    }

    def read(src: int, clip_id: str) -> tuple[bytes, bytes]:
        pack, entry = where[(src, clip_id)]
        out = []
        with open(pack_paths(sources[src]["pack_dir"], pack)["bin"], "rb") as f:
            for offset, length in (entry["parquet"], entry["video"]):
                f.seek(offset)
                out.append(f.read(length))
        return out[0], out[1]

    return read


def _check_calibration() -> dict[str, Any]:
    """The calibration run's config, after checking it is the run the truth expects."""
    config = json.loads((CALIB_DIR / "results.json").read_text())["config"]
    for k, v in CALIBRATION_EXPECTS.items():
        if config.get(k) != v:
            raise RuntimeError(f"calibration {CALIBRATION_KEY}: {k} = {config.get(k)!r}, not {v!r}")
    return config


@app.function(
    volumes={VOLUME_MOUNT: volume},
    cpu=PREP_RES.cpu,
    memory=PREP_RES.memory_mb,
    timeout=15 * 60,
    retries=0,
    scaledown_window=2,
)
def prepare() -> dict[str, Any]:
    """Sample, decode and store the frames and truths; return the sample's metadata."""
    from mcgnn.stages.targets import _clip_arrays

    started = time.time()
    sources = calib.load_sources()
    config = _frames_config(sources)
    key = runs.cache_key("grounding_frames", config, config["scripts_sha256"])[:16]
    path, meta_path = OUT_ROOT / f"frames-{key}.npz", OUT_ROOT / f"frames-{key}.json"
    if meta_path.exists():  # written last
        return json.loads(meta_path.read_text())
    calib_config = _check_calibration()
    source_index = {s["name"]: i for i, s in enumerate(sources)}
    ticks = {s["ticks"] for s in sources}
    assert len(ticks) == 1, ticks
    tick = ticks.pop()

    # -- Sheep: calibration clips (train then val, as sam_masks.npz) -------------------------
    sam = e2._read_npz(CALIB_DIR / "sam_masks.npz")
    meta_keys = ("clip_ids", "source", "shard", "n_steps")
    exports = [e2._read_npz(CALIB_DIR / f"tokens-{s}.npz", meta_keys) for s in calib.SPLITS]
    clip_meta = [
        (str(c), source_index[str(src)], int(sh), int(n))
        for z in exports
        for c, src, sh, n in zip(z["clip_ids"], z["source"], z["shard"], z["n_steps"], strict=True)
    ]
    assert [m[0] for m in clip_meta] == [str(c) for c in sam["clip_ids"]], "clip order differs"
    sam_steps = np.diff(sam["step_offsets"])
    assert sam_steps.tolist() == [m[3] for m in clip_meta], "SAM steps differ from the export"
    sheep_cands = [
        (i, steps)
        for i in range(len(clip_meta))
        if (steps := sheep_steps(sam["pixels_packed"], sam["step_offsets"], i))
    ]
    sheep_pick = e2.spread_sample(sheep_cands, FRAMES_PER_TASK, np.random.default_rng([SEED, 0]))

    # -- Result slot: every crafting_table clip of both extractions ---------------------------
    craft_clips = sorted(
        (src, shard, str(c))
        for src, s in enumerate(sources)
        for shard, z in s["labels"].items()
        for c, event in zip(z["clip_ids"], z["events"], strict=True)
        if str(event) == CRAFT_EVENT
    )
    sheep_clips = sorted(
        {(clip_meta[i][1], clip_meta[i][2], clip_meta[i][0]) for i, _ in sheep_pick}
    )
    read = _raw_reader(sources, craft_clips + sheep_clips)

    def slot_candidates(
        clip: tuple[int, int, str],
    ) -> tuple[list[int], tuple[int, float, float]] | None:
        parquet, video = read(clip[0], clip[2])
        actions, state = _clip_arrays(parquet)
        click = last_menu_click(actions, state)
        if click is None or click[0] < 1:
            return None
        window = list(range(max(click[0] - 1 - LOOKBACK_FRAMES, 0), click[0]))
        frames = e2.decode_frames(video, window)
        grey = {
            f: slot_grey_share(img, click[1], click[2])
            for f, img in zip(window, frames, strict=True)
        }
        kept = result_slot_frames(state, click, grey)
        return (kept, click) if kept else None

    with ThreadPoolExecutor(int(PREP_RES.cpu)) as pool:
        found = list(pool.map(slot_candidates, craft_clips))
    slot_cands = [(i, f[0]) for i, f in enumerate(found) if f is not None]
    slot_pick = e2.spread_sample(slot_cands, FRAMES_PER_TASK, np.random.default_rng([SEED, 1]))

    # -- Decode the chosen frames ---------------------------------------------------------------
    def decode_clip(job: tuple[int, str, list[int]]) -> list[npt.NDArray[np.uint8]]:
        src, clip_id, idx = job
        return e2.decode_frames(read(src, clip_id)[1], idx)

    jobs, rows = [], []  # one decode job per clip; rows: (task, clip, frame, mask, click)
    for i in sorted({i for i, _ in sheep_pick}):
        cid, src, _, _ = clip_meta[i]
        steps = [s for j, s in sheep_pick if j == i]
        jobs.append((src, cid, [s * tick for s in steps]))
        off = int(sam["step_offsets"][i])
        rows += [(SHEEP, cid, s * tick, off + s, None) for s in steps]
    for i in sorted({i for i, _ in slot_pick}):
        src, _, cid = craft_clips[i]
        idx = [f for j, f in slot_pick if j == i]
        jobs.append((src, cid, idx))
        click = found[i][1]  # type: ignore[index]  # not None: a candidate
        rows += [(SLOT, cid, f, -1, (click[1], click[2])) for f in idx]
    with ThreadPoolExecutor(int(PREP_RES.cpu)) as pool:
        decoded = [img for imgs in pool.map(decode_clip, jobs) for img in imgs]
    assert len(decoded) == len(rows)

    n = len(rows)
    empty_mask = np.zeros_like(sam["pixels_packed"][0])
    arrays = {
        "frames": np.stack(decoded),  # (N, 360, 640, 3) uint8
        "task": np.array([r[0] for r in rows]),
        "clip_id": np.array([r[1] for r in rows]),
        "frame_index": np.array([r[2] for r in rows], dtype=np.int64),  # 20 Hz frame in the clip
        "mask_packed": np.stack(
            [sam["pixels_packed"][r[3]] if r[3] >= 0 else empty_mask for r in rows]
        ),
        "click": np.array([r[4] if r[4] else (np.nan, np.nan) for r in rows], dtype=np.float32),
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp()) / "frames.npz"  # built locally, copied as one large file
    np.savez(local, **arrays)
    shutil.copyfile(local, path.with_suffix(".partial"))
    os.replace(path.with_suffix(".partial"), path)
    seconds = time.time() - started
    meta = {
        "key": key,
        "path": str(path),
        "config": config,
        "calibration_config": calib_config,
        "n_frames": {t: int((arrays["task"] == t).sum()) for t in TASKS},
        "n_clips_sampled": {
            SHEEP: len({i for i, _ in sheep_pick}),
            SLOT: len({i for i, _ in slot_pick}),
        },
        "n_clips_available": {SHEEP: len(sheep_cands), SLOT: len(slot_cands)},
        "n_craft_clips": len(craft_clips),
        "n_rows": n,
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(seconds, None, PREP_RES.cpu, PREP_RES.memory_mb / 1024),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    volume.commit()
    return meta


# ============================================================================================
# Step 2: grounding (one L4 per model)
# ============================================================================================
def render_example(
    frame: npt.NDArray[np.uint8], record: dict[str, Any], mask: Any, model: str
) -> bytes:
    """A PNG (2× scale): truth in green, first point as a red ring, last round as a yellow cross."""
    from PIL import Image, ImageDraw

    s = 2
    img = Image.fromarray(frame).resize((frame.shape[1] * s, frame.shape[0] * s), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    if record["task"] == SHEEP:
        tint = np.zeros((*mask.shape, 4), np.uint8)
        tint[mask] = (40, 220, 60, 110)
        img = Image.alpha_composite(
            img.convert("RGBA"), Image.fromarray(tint).resize(img.size, Image.NEAREST)
        ).convert("RGB")
        draw = ImageDraw.Draw(img)
    else:
        x, y = record["click"]
        r = SLOT_RADIUS_PX
        box = (s * (x - r), s * (y - r), s * (x + r), s * (y + r))
        draw.ellipse(box, outline=(40, 220, 60), width=3)
    first, last = record["points"][0], record["points"][-1]
    if first is not None:
        x, y = first
        draw.ellipse((s * x - 8, s * y - 8, s * x + 8, s * y + 8), outline=(240, 40, 40), width=3)
    if last is not None:
        x, y = last
        draw.line((s * x - 9, s * y, s * x + 9, s * y), fill=(250, 220, 0), width=3)
        draw.line((s * x, s * y - 9, s * x, s * y + 9), fill=(250, 220, 0), width=3)
    lines = [
        f"{model}  {record['task']}  {record['clip_id']}  frame {record['frame_index']}",
        "dist px by round: "
        + ", ".join(
            "none" if r["dist_px"] is None else f"{r['dist_px']:.1f}" for r in record["rounds"]
        ),
        "green: truth   red ring: first point   yellow cross: after narrowing",
    ]
    canvas = Image.new("RGB", (img.width, img.height + 16 * len(lines) + 8), (20, 20, 20))
    canvas.paste(img, (0, 0))
    text = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        text.text((8, img.height + 4 + 16 * i), line, fill=(235, 235, 235))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _probe_config(name: str, frames_key: str) -> dict[str, Any]:
    from mcgnn import system2

    repo, revision = MODELS[name]
    return {
        "model": name,
        "repo": repo,
        "revision": revision,
        "frames_key": frames_key,
        "narrow_rounds": system2.NARROW_ROUNDS,
        "batch": BATCH,
        "max_new_tokens": system2.MAX_NEW_TOKENS,
        "pass": PASS,
        "radii_px": [SHEEP_RADIUS_PX, SLOT_RADIUS_PX],
        "scripts_sha256": _scripts_sha256(),
        "system2_code": runs.stage_code_hash("mcgnn.system2"),
        "gpu": PROBE_RES.gpu,
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    gpu=PROBE_RES.gpu,
    cpu=PROBE_RES.cpu,
    memory=PROBE_RES.memory_mb,
    timeout=25 * 60,
    retries=0,
    scaledown_window=2,
)
def ground(name: str, frames_meta: dict[str, Any]) -> dict[str, Any]:
    """Run one model over the frames; return (and store) ``results.json``'s content."""
    import torch

    from mcgnn import system2
    from mcgnn.modal_app import _environment

    started = time.time()
    config = _probe_config(name, frames_meta["key"])
    key = runs.cache_key("grounding_probe", config, config["scripts_sha256"], frames_meta["key"])[
        :12
    ]
    out = OUT_ROOT / frames_meta["key"] / f"{name}-{key}"
    if (out / "results.json").exists():
        return json.loads((out / "results.json").read_text())
    attempts = out / "attempts.json"  # a restart after a kill stops here instead of paying again
    if attempts.exists():
        raise RuntimeError(f"an earlier attempt did not finish ({attempts.read_text()}); see logs")
    out.mkdir(parents=True, exist_ok=True)
    attempts.write_text(json.dumps({"started": started}))
    volume.commit()

    torch.backends.cuda.matmul.allow_tf32 = False  # stated, not inherited
    data = e2._read_npz(Path(frames_meta["path"]))
    frames, tasks = data["frames"], [str(t) for t in data["task"]]
    weights = e2._weights(config["repo"], config["revision"])
    t0 = time.time()
    pointer = system2.Pointer(config["repo"], config["revision"], "cuda", weights_dir=str(weights))
    load_seconds = time.time() - t0
    pointer.ground(list(frames[:BATCH]), [QUERIES[tasks[0]]] * BATCH, rounds=1)  # warm-up

    t0 = time.time()
    points: list[Any] = [None] * len(frames)
    rounds = config["narrow_rounds"]
    for task in TASKS:  # batches of one task: equal prompt lengths
        idx = [i for i in range(len(tasks)) if tasks[i] == task]
        for b in range(0, len(idx), BATCH):
            chunk = idx[b : b + BATCH]
            res = pointer.ground([frames[i] for i in chunk], [QUERIES[task]] * len(chunk), rounds)
            for i, p in zip(chunk, res, strict=True):
                points[i] = p
    ground_seconds = time.time() - t0

    def mask_of(i: int) -> npt.NDArray[np.bool_]:
        return np.unpackbits(data["mask_packed"][i], axis=-1).astype(np.bool_)

    records = []
    for i, task in enumerate(tasks):
        click = tuple(float(v) for v in data["click"][i]) if task == SLOT else None
        mask = mask_of(i) if task == SHEEP else None
        records.append(
            {
                "index": i,
                "task": task,
                "clip_id": str(data["clip_id"][i]),
                "frame_index": int(data["frame_index"][i]),
                "click": click,
                "points": [list(p) if p is not None else None for p in points[i]],
                "rounds": [score_point(task, p, mask, click) for p in points[i]],
            }
        )
    summary = summarise(records, rounds)

    (out / "examples").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    for task in TASKS:
        idx = [r["index"] for r in records if r["task"] == task]
        for i in sorted(rng.choice(idx, min(N_EXAMPLES, len(idx)), replace=False).tolist()):
            png = render_example(frames[i], records[i], mask_of(i) if task == SHEEP else None, name)
            (out / "examples" / f"{task}-{i:03d}.png").write_bytes(png)

    seconds = time.time() - started
    result = {
        "key": key,
        "out_dir": str(out),
        "config": config,
        "frames": {
            k: frames_meta[k] for k in ("key", "n_frames", "n_clips_sampled", "n_clips_available")
        },
        "prompt": system2.GROUND_PROMPT,
        "queries": QUERIES,
        "linear_attention": pointer.linear_attention,
        **summary,
        "latency": {
            "ground_s_per_frame": round(ground_seconds / len(frames), 3),
            "load_seconds": round(load_seconds, 1),
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        },
        "environment": _environment(),
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, PROBE_RES.gpu, PROBE_RES.cpu, PROBE_RES.memory_mb / 1024
        ),
        "per_frame": records,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, default=e2._jsonable))
    volume.commit()
    return result


# ============================================================================================
# Local entry point
# ============================================================================================
def summary_lines(result: dict[str, Any]) -> list[str]:
    """The verdict first, then each round's numbers, for the terminal."""

    def rate(r: dict[str, Any]) -> str:
        return (
            "n/a"
            if r["rate"] is None
            else f"{r['rate']:.2f} [{r['wilson95'][0]:.2f}, {r['wilson95'][1]:.2f}]"
        )

    verdict = "PASS" if result["pass"]["all"] else "FAIL"
    lines = [
        f"\n{result['config']['model']}  {verdict}  (pass on the last round: sheep ≤10 px "
        f"≥ {PASS['sheep_10px']}, slot ≤8 px ≥ {PASS['slot_8px']})"
    ]
    for k, (sheep, slot) in enumerate(
        zip(result["tasks"][SHEEP], result["tasks"][SLOT], strict=True)
    ):
        lines.append(
            f"  round {k}: sheep ≤10 px {rate(sheep['sheep_10px'])}, "
            f"in mask {rate(sheep['sheep_in_mask'])}, "
            f"median {sheep['median_dist_px']} px | slot ≤8 px {rate(slot['slot_8px'])}, "
            f"≤20 px {rate(slot['slot_20px'])}, median {slot['median_dist_px']} px"
        )
    lat = result["latency"]
    lines.append(
        f"  {lat['ground_s_per_frame']} s/frame for all rounds (batch {BATCH}); "
        f"{result['linear_attention']}; {result['seconds']} s, cost ≈ ${result['cost_usd_est']}"
    )
    return lines


@app.local_entrypoint()
def main(models: str = ",".join(MODELS)) -> None:
    """Prepare the frames, run each model in parallel, print the verdicts, download outputs."""
    names = [m for m in models.split(",") if m]
    if unknown := set(names) - set(MODELS):
        raise SystemExit(f"unknown models {sorted(unknown)}; choose from {sorted(MODELS)}")
    meta = prepare.remote()
    print(f"frames {meta['key']}: {meta['n_frames']} from {meta['n_clips_sampled']} clips "
          f"(available {meta['n_clips_available']}; cost ≈ ${meta['cost_usd_est']})")  # fmt: skip
    if min(meta["n_frames"].values()) < 50:  # gate: too few truth frames to judge either task
        raise SystemExit(f"too few frames {meta['n_frames']}; not launching the GPUs")
    for result in ground.starmap([(n, meta) for n in names]):
        print("\n".join(summary_lines(result)))
        remote_dir = str(Path(result["out_dir"]).relative_to(VOLUME_MOUNT))
        local_dir = LOCAL_OUT / Path(remote_dir).relative_to("checks/grounding-probe")
        files = e2.download(remote_dir, local_dir)
        print(f"  downloaded {len(files)} files to {local_dir}/")
