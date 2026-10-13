"""E2: can Qwen3.5 point at Minecraft targets? (features/system2-graph/acceptance.md).

System 2 (``mcgnn.system2``) is shown one held-out frame at a System 2 tick
(every ``TargetConfig().period_steps`` steps) and the task, and answers in
JSON with the entity to act on and the next menu clicks. Its points are
scored against the hindsight targets of the targets stage (E0):

- **sheep** (``kill_entity:sheep``), on ticks where the hindsight target is
  visible: the point lies in the target's hindsight patch mask dilated by one
  patch. Pass: at least 70% of frames.
- **menus** (``craft_item:crafting_table``), on ticks with a menu open and
  a next click known: the first predicted click is within 20 px (one slot)
  of the true next click. Pass: at least 60% of frames.
- **JSON**: the answer parses and fits the schema on at least 98% of frames.

Also reported: latency per call (batch of 8, batch of 1), input and output
tokens per call, and peak GPU memory, for E3's cost. An invalid answer or a
missing point counts as a miss.

Two arms, one L4 container each, in parallel: ``Qwen/Qwen3.5-4B`` (the main
arm) and ``Qwen/Qwen3.5-9B``. The L4 is the GPU evaluation (E3) runs on
(``mcgnn.modal_app.EVAL_RES``), so its latencies are the ones E3 will see,
and it costs a third of an A100 per second. The 9B's bf16 weights (19.3 GB,
18.0 GiB) fit its 22.5 GiB with about 3 GiB to spare at batch 8 (prompts are
about 460 tokens, 220 of them image tokens).

Steps and outputs, all on the ``mcgnn-data`` Volume:

1. ``prepare_frames`` (CPU): samples the frames, seeded and spread over
   held-out clips of the base extraction, and writes them with their targets
   to ``/vol/checks/qwen-probe/frames-<key>.npz`` (one large file).
2. ``probe`` (one L4 per model): weights cached under ``/vol/hf-cache/``;
   writes ``/vol/checks/qwen-probe/<frames key>/<model>-<key>/results.json``
   and ``examples/*.png`` (predicted points against the truth).

Every key hashes the inputs, this script and ``mcgnn.system2``, so a
relaunch returns the stored result instead of paying again. Hard stops:
15 min (CPU) and 25 min (each L4), ``retries=0``. Launch, from the repository
root (the local entrypoint then downloads the outputs to
``outputs/qwen_probe/``):

    uv run modal run scripts/modal_qwen_probe.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal
import numpy as np
import numpy.typing as npt

from mcgnn import costs, runs
from mcgnn.modal_app import VOLUME_MOUNT, Resources, base_image, hf_secret, volume

# fla-core's Triton kernels run Qwen3.5's Gated DeltaNet layers; without them
# transformers uses a reference PyTorch path it warns is much slower, which
# would overstate E3's latency. Triton compiles a small C launcher at run time,
# hence the compiler. causal-conv1d (the other optional kernel) needs a CUDA
# build and only replaces a small depthwise convolution, so it is left out.
probe_image = (
    base_image.apt_install("build-essential")
    .pip_install("fla-core==0.5.2")
    .add_local_python_source("mcgnn")
)
app = modal.App("mcgnn-qwen-probe", image=probe_image)

# -- What is measured (part of the cache keys) ------------------------------------------------
MODELS = {  # arm name → (Hub repository, pinned commit; checked 2026-10-12)
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}
# E2b: the same models with Iterative Narrowing (mcgnn.system2.Pointer.narrow):
# arm "<model>+in" refines the entity and the first click in NARROW_ROUNDS rounds.
NARROWED = {f"{name}+in": name for name in list(MODELS)}
SHEEP, CRAFT = "kill_entity:sheep", "craft_item:crafting_table"
TASKS = (SHEEP, CRAFT)
FRAMES_PER_TASK = 150
SEED = 0  # the frame sample; each task draws from its own generator
BATCH = 8  # frames per call in the main pass
LATENCY_FRAMES_PER_TASK = 8  # frames also run one at a time, for the batch-1 latency
N_EXAMPLES = 10  # annotated images per task: up to half hits, the rest misses
CLICK_RADIUS_PX = 20.0  # one inventory slot
PASS = {"sheep_in_mask": 0.70, "menu_first_click_20px": 0.60, "json_valid": 0.98}

# -- Resources ---------------------------------------------------------------------------------
PREP_RES = Resources(cpu=8.0, memory_mb=16 * 1024)
PROBE_RES = Resources(cpu=4.0, memory_mb=32 * 1024, gpu="L4")
OUT_ROOT = Path(VOLUME_MOUNT) / "checks" / "qwen-probe"
HF_DIR = Path(VOLUME_MOUNT) / "hf-cache"
LOCAL_OUT = Path("outputs") / "qwen_probe"
READERS = 16  # parallel small-file reads (Volume I/O rules)


def _script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ============================================================================================
# Frame sample (pure functions, tested locally on synthetic shards)
# ============================================================================================
def unpack_patch_masks(packed: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Bit-packed masks as the targets stage stores them, ``(..., 72)`` → ``(..., 576)`` bool."""
    from mcgnn.features.encoders import TOKENS_PER_STEP

    return np.unpackbits(packed, axis=-1, count=TOKENS_PER_STEP).astype(np.bool_)


def tick_candidates(
    labels: dict[str, npt.NDArray[Any]], targets: dict[str, npt.NDArray[Any]], period: int
) -> dict[str, list[tuple[str, int, list[int]]]]:
    """Per task, the held-out clips of one shard and their usable System 2 ticks.

    Args:
        labels: one extract shard's labels (``clip_ids``, ``events``,
            ``is_val``, ``starts``, ``n_steps``).
        targets: the same shard's targets (``kind`` ``(N, K)``,
            ``hind_visible`` ``(N,)``), row-aligned with its steps.
        period: System 2's period in steps (ticks are steps ``s % period == 0``).

    Returns:
        ``{task: [(clip_id, start_row, [tick steps]), ...]}``: sheep ticks where
        the hindsight target is visible; crafting ticks where slot 0 holds a
        menu click (a menu is open and the next click is known).
    """
    from mcgnn.targets.tracker import KIND_GUI

    out: dict[str, list[tuple[str, int, list[int]]]] = {t: [] for t in TASKS}
    for clip, event, is_val, start, n in zip(
        labels["clip_ids"],
        labels["events"],
        labels["is_val"],
        labels["starts"],
        labels["n_steps"],
        strict=True,
    ):
        event, start, n = str(event), int(start), int(n)
        if not bool(is_val) or event not in out:
            continue
        ticks = np.arange(0, n, period)
        if event == SHEEP:
            usable = targets["hind_visible"][start + ticks]
        else:
            usable = targets["kind"][start + ticks, 0] == KIND_GUI
        steps = ticks[usable].tolist()
        if steps:
            out[event].append((str(clip), start, steps))
    return out


def spread_sample(
    candidates: list[tuple[Any, list[int]]], n: int, rng: np.random.Generator
) -> list[tuple[Any, int]]:
    """``n`` (clip, step) pairs spread over clips: one random unused step per clip per round.

    Args:
        candidates: ``(clip, usable steps)`` pairs, in a fixed order.
        n: pairs wanted (fewer if the candidates run out).
        rng: this sample's own generator.

    Returns:
        The chosen pairs, sorted by clip order then step.
    """
    order = rng.permutation(len(candidates))
    pools = {int(i): list(rng.permutation(candidates[i][1])) for i in order}
    chosen: list[tuple[int, int]] = []
    while len(chosen) < n and any(pools.values()):
        for i in order:
            if len(chosen) == n:
                break
            if pools[int(i)]:
                chosen.append((int(i), int(pools[int(i)].pop())))
    chosen.sort()
    return [(candidates[i][0], s) for i, s in chosen]


def frame_targets(
    targets: dict[str, npt.NDArray[Any]], row: int, task: str
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]:
    """The truth for one sampled step (row of its shard's targets).

    Returns:
        ``hind_mask`` ``(576,)`` bool (sheep; empty for menus) and ``clicks``
        ``(K, 2)`` float32 px of the next menu clicks in order, NaN where a
        slot holds no click (menus; all NaN for sheep).
    """
    from mcgnn.targets.geometry import FRAME_H, FRAME_W
    from mcgnn.targets.tracker import KIND_GUI

    k = targets["kind"].shape[1]
    clicks = np.full((k, 2), np.nan, dtype=np.float32)
    if task == SHEEP:
        return unpack_patch_masks(targets["hind_mask"][row]), clicks
    for slot in range(k):
        if targets["kind"][row, slot] == KIND_GUI:
            sx, sy = targets["screen"][row, slot]  # [-1, 1], set from the click's pixel
            clicks[slot] = ((sx + 1) / 2 * FRAME_W, (sy + 1) / 2 * FRAME_H)
    return unpack_patch_masks(np.zeros_like(targets["hind_mask"][row])), clicks


def decode_frames(video: bytes, frame_indices: list[int]) -> list[npt.NDArray[np.uint8]]:
    """The given 20 Hz frames of one clip, ``(360, 640, 3)`` uint8 RGB each, in that order.

    Decodes as ``mcgnn.stages.extract`` does (FFmpeg on one thread) and stops
    after the last frame wanted.
    """
    import av

    from mcgnn.targets.geometry import FRAME_H, FRAME_W

    wanted, last = set(frame_indices), max(frame_indices)
    got: dict[int, npt.NDArray[np.uint8]] = {}
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"  # FFmpeg's default threading leaked threads (extract stage)
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                got[i] = frame.to_ndarray(format="rgb24")
            if i >= last:
                break
    if missing := wanted - set(got):
        raise ValueError(f"video ends before frames {sorted(missing)[:3]}")
    for f in got.values():
        assert f.shape == (FRAME_H, FRAME_W, 3), f.shape
    return [got[i] for i in frame_indices]


def _decode_job(job: tuple[bytes, list[int]]) -> list[npt.NDArray[np.uint8]]:
    return decode_frames(*job)


# ============================================================================================
# Metrics (pure; tested locally on synthetic answers)
# ============================================================================================
def dilate_patches(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """``(576,)`` bool → the mask grown by one patch in all 8 directions (as the tracker does)."""
    from mcgnn.features.encoders import COLS, ROWS

    padded = np.pad(mask.reshape(ROWS, COLS), 1)
    grown = np.zeros((ROWS, COLS), dtype=np.bool_)
    for dr in range(3):
        for dc in range(3):
            grown |= padded[dr : dr + ROWS, dc : dc + COLS]
    return grown.reshape(-1)


def score_frame(record: dict[str, Any]) -> dict[str, Any]:
    """Per-frame scores of one answer against its truth.

    Args:
        record: ``task``; ``valid``; ``entity`` ``[x, y]`` px or None;
            ``clicks`` list of ``[x, y]`` px; ``hind_mask`` ``(576,)`` bool
            (sheep); ``true_clicks`` ``(K, 2)`` px, NaN-padded (menus).

    Returns:
        Sheep: ``in_mask`` (dilated by one patch), ``in_mask_strict``,
        ``dist_to_centroid_px``. Menus: ``first_click_20px``,
        ``first_click_one_patch`` (Chebyshev patch distance ≤ 1),
        ``first_click_error_px``, ``first_click_any_20px`` (within 20 px of
        any of the true next clicks). Distances are None without a point.
    """
    from mcgnn.features.encoders import COLS
    from mcgnn.targets.geometry import patch_centres, patch_of_point

    if record["task"] == SHEEP:
        mask = np.asarray(record["hind_mask"], dtype=np.bool_)
        point = record["entity"] if record["valid"] else None
        if point is None:
            return {"in_mask": False, "in_mask_strict": False, "dist_to_centroid_px": None}
        patch = patch_of_point(*point)
        centre = patch_centres()[mask].mean(0)
        return {
            "in_mask": bool(dilate_patches(mask)[patch]),
            "in_mask_strict": bool(mask[patch]),
            "dist_to_centroid_px": float(np.hypot(point[0] - centre[0], point[1] - centre[1])),
        }
    true = np.asarray(record["true_clicks"], dtype=np.float64)
    true = true[~np.isnan(true).any(1)]
    clicks = record["clicks"] if record["valid"] else []
    if not clicks:
        return {
            "first_click_20px": False,
            "first_click_one_patch": False,
            "first_click_any_20px": False,
            "first_click_error_px": None,
        }
    x, y = clicks[0]
    errors = np.hypot(true[:, 0] - x, true[:, 1] - y)  # (n_true,) px
    pr, pc = divmod(patch_of_point(x, y), COLS)
    tr, tc = divmod(patch_of_point(*true[0]), COLS)
    return {
        "first_click_20px": bool(errors[0] <= CLICK_RADIUS_PX),
        "first_click_one_patch": max(abs(pr - tr), abs(pc - tc)) <= 1,
        "first_click_any_20px": bool((errors <= CLICK_RADIUS_PX).any()),
        "first_click_error_px": float(errors[0]),
    }


def _rate(flags: list[bool]) -> dict[str, Any]:
    from mcgnn.evaluation.stats import wilson_interval

    n, k = len(flags), int(sum(flags))
    if n == 0:
        return {"rate": None, "n": 0}
    lo, hi = wilson_interval(k, n)
    return {"rate": round(k / n, 4), "k": k, "n": n, "wilson95": [round(lo, 4), round(hi, 4)]}


def _median(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return round(float(np.median(kept)), 2) if kept else None


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Metrics per task and overall, and pass/fail against ``PASS``.

    Args:
        records: per-frame dicts with ``task``, ``valid``, ``entity``,
            ``clicks``, ``n_output_tokens``, ``n_input_tokens``, ``truncated``
            and the ``score_frame`` fields.
    """
    tasks: dict[str, Any] = {}
    for task in TASKS:
        rs = [r for r in records if r["task"] == task]
        common = {
            "json_valid": _rate([r["valid"] for r in rs]),
            "truncated": _rate([r["truncated"] for r in rs]),
            "no_entity": _rate([r["valid"] and r["entity"] is None for r in rs]),
            "no_clicks": _rate([r["valid"] and not r["clicks"] for r in rs]),
            "output_tokens_mean": round(float(np.mean([r["n_output_tokens"] for r in rs])), 1)
            if rs
            else None,
            "input_tokens_mean": round(float(np.mean([r["n_input_tokens"] for r in rs])), 1)
            if rs
            else None,
        }
        if task == SHEEP:
            tasks[task] = {
                "in_mask": _rate([r["in_mask"] for r in rs]),
                "in_mask_strict": _rate([r["in_mask_strict"] for r in rs]),
                "median_dist_to_centroid_px": _median([r["dist_to_centroid_px"] for r in rs]),
                **common,
            }
        else:
            tasks[task] = {
                "first_click_20px": _rate([r["first_click_20px"] for r in rs]),
                "first_click_one_patch": _rate([r["first_click_one_patch"] for r in rs]),
                "first_click_any_20px": _rate([r["first_click_any_20px"] for r in rs]),
                "median_first_click_error_px": _median([r["first_click_error_px"] for r in rs]),
                **common,
            }
    valid = _rate([r["valid"] for r in records])
    observed = {
        "sheep_in_mask": tasks[SHEEP]["in_mask"]["rate"],
        "menu_first_click_20px": tasks[CRAFT]["first_click_20px"]["rate"],
        "json_valid": valid["rate"],
    }
    passed = {k: v is not None and v >= PASS[k] for k, v in observed.items()}
    return {
        "tasks": tasks,
        "json_valid": valid,
        "pass": {**passed, "all": all(passed.values())},
        "observed": observed,
        "thresholds": PASS,
    }


# ============================================================================================
# Annotated examples
# ============================================================================================
def choose_examples(records: list[dict[str, Any]], n: int, seed: int) -> list[int]:
    """Indices of up to ``n`` frames per task: up to half hits, the rest misses (seeded)."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for task in TASKS:
        key = "in_mask" if task == SHEEP else "first_click_20px"
        idx = [i for i, r in enumerate(records) if r["task"] == task]
        hits = [i for i in idx if records[i][key]]
        misses = [i for i in idx if not records[i][key]]
        take_hits = min(len(hits), max(n // 2, n - len(misses)))
        take_misses = min(len(misses), n - take_hits)
        chosen += sorted(rng.choice(hits, take_hits, replace=False).tolist()) if take_hits else []
        chosen += (
            sorted(rng.choice(misses, take_misses, replace=False).tolist()) if take_misses else []
        )
    return chosen


def _px(value: float | None) -> str:
    return "none" if value is None else f"{value:.1f} px"


def render_example(frame: npt.NDArray[np.uint8], record: dict[str, Any], model: str) -> bytes:
    """A PNG of the frame (2× scale) with the truth in green and the prediction in red.

    Sheep: hindsight mask patches filled, dilated border outlined; predicted
    point as a red ring. Menus: true next clicks as numbered green rings (the
    first with its 20 px radius), predicted clicks as numbered red rings. A
    caption gives the scores and the model's raw answer.
    """
    from PIL import Image, ImageDraw

    from mcgnn.features.encoders import COLS
    from mcgnn.targets.geometry import PATCH_PX

    scale = 2
    img = Image.fromarray(frame).resize(
        (frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST
    )
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def box(p: int) -> tuple[float, float, float, float]:
        r, c = divmod(p, COLS)
        return (
            c * PATCH_PX * scale,
            r * PATCH_PX * scale,
            (c + 1) * PATCH_PX * scale - 1,
            (r + 1) * PATCH_PX * scale - 1,
        )

    def ring(x: float, y: float, radius: float, colour: tuple[int, ...], label: str = "") -> None:
        x, y = x * scale, y * scale
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=colour, width=3)
        if label:
            draw.text((x + radius + 2, y - radius - 2), label, fill=colour)

    green, red = (40, 220, 60, 255), (240, 40, 40, 255)
    if record["task"] == SHEEP:
        mask = np.asarray(record["hind_mask"], dtype=np.bool_)
        for p in np.flatnonzero(dilate_patches(mask) & ~mask):
            draw.rectangle(box(int(p)), outline=(40, 220, 60, 160), width=1)
        for p in np.flatnonzero(mask):
            draw.rectangle(box(int(p)), fill=(40, 220, 60, 90))
        if record["valid"] and record["entity"] is not None:
            ring(*record["entity"], 8, red)
        verdict = (
            f"in mask (+-1 patch): {record['in_mask']}  "
            f"dist to centroid: {_px(record['dist_to_centroid_px'])}"
        )
    else:
        for i, (x, y) in enumerate(np.asarray(record["true_clicks"])):
            if not np.isnan(x):
                ring(x, y, CLICK_RADIUS_PX * scale if i == 0 else 6, green, str(i + 1))
        for i, (x, y) in enumerate(record["clicks"] if record["valid"] else []):
            ring(x, y, 6, red, str(i + 1))
        verdict = (
            f"first click <= 20 px: {record['first_click_20px']}  "
            f"error: {_px(record['first_click_error_px'])}"
        )
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    caption = [
        f"{model}  {record['task']}  {record['clip_id']}  step {record['step']}",
        verdict,
        f"answer: {record['text'][:150]}",
        "green: truth (hindsight mask / next clicks)   red: Qwen",
    ]
    canvas = Image.new("RGB", (img.width, img.height + 16 * len(caption) + 8), (20, 20, 20))
    canvas.paste(img, (0, 0))
    text = ImageDraw.Draw(canvas)
    for i, line in enumerate(caption):
        text.text((8, img.height + 4 + 16 * i), line, fill=(235, 235, 235))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


# ============================================================================================
# Step 1: the frame sample (CPU)
# ============================================================================================
def _read_npz(path: Path, names: tuple[str, ...] | None = None) -> dict[str, npt.NDArray[Any]]:
    with np.load(path) as z:
        return {k: z[k] for k in (names or tuple(z.files))}


def _frames_config() -> dict[str, Any]:
    """Everything that determines the frame sample; hashed into its key."""
    from mcgnn.configs.targets import TargetConfig
    from mcgnn.modal_s2 import data_keys

    keys = data_keys()
    return {
        "extract_key": keys["extracts"][
            0
        ],  # the gate's base extraction (held-out sheep and crafting clips)
        "targets_key": keys["targets"][0],
        "tasks": list(TASKS),
        "frames_per_task": FRAMES_PER_TASK,
        "seed": SEED,
        "period_steps": TargetConfig().period_steps,
        "script_sha256": _script_sha256(),
    }


@app.function(
    volumes={VOLUME_MOUNT: volume},
    cpu=PREP_RES.cpu,
    memory=PREP_RES.memory_mb,
    timeout=15 * 60,
    retries=0,
    scaledown_window=2,
)
def prepare_frames() -> dict[str, Any]:
    """Sample, decode and store the probe's frames; return the sample's metadata."""
    from mcgnn.modal_app import _result_dir
    from mcgnn.stages.extract import shard_paths
    from mcgnn.stages.pack import pack_paths, read_index
    from mcgnn.stages.targets import targets_path

    started = time.time()
    config = _frames_config()
    key = runs.cache_key(
        "qwen_probe_frames", config, config["script_sha256"], config["targets_key"]
    )[:16]
    path, meta_path = OUT_ROOT / f"frames-{key}.npz", OUT_ROOT / f"frames-{key}.json"
    if meta_path.exists():  # written last
        return json.loads(meta_path.read_text())

    extract_dir, targets_dir = (
        _result_dir(config["extract_key"]),
        _result_dir(config["targets_key"]),
    )
    extract_record = runs.read_record(extract_dir)
    if extract_record is None:
        raise FileNotFoundError(f"no extract record for {config['extract_key']}")
    targets_record = runs.read_record(targets_dir)
    if targets_record is None or targets_record["upstream"] != config["extract_key"]:
        raise FileNotFoundError(f"no targets record for {config['targets_key']}: run E0 first")
    pack_dir = _result_dir(str(extract_record["upstream"]))
    pack_record = runs.read_record(pack_dir)
    assert pack_record is not None
    n_shards = int(extract_record["config"]["n_shards"])
    n_packs = int(pack_record["config"]["n_packs"])
    ticks = int(extract_record["config"]["ticks_per_step"])

    # Labels and targets of every shard (a few large files each).
    fields = ("kind", "screen", "hind_mask", "hind_visible")
    with ThreadPoolExecutor(READERS) as pool:
        labels = list(
            pool.map(lambda k: _read_npz(shard_paths(extract_dir, k)["labels"]), range(n_shards))
        )
        targets = list(
            pool.map(lambda k: _read_npz(targets_path(targets_dir, k), fields), range(n_shards))
        )

    # The sample: per task, its own generator; candidates in shard, then label order.
    picks: list[dict[str, Any]] = []
    per_task_clips: dict[str, int] = {}
    shard_candidates = [
        tick_candidates(labels[k], targets[k], config["period_steps"]) for k in range(n_shards)
    ]
    for t_index, task in enumerate(TASKS):
        cands = [
            ((k, clip, start), steps)
            for k in range(n_shards)
            for clip, start, steps in shard_candidates[k][task]
        ]
        per_task_clips[task] = len(cands)
        rng = np.random.default_rng([SEED, t_index])
        for (shard, clip, start), step in spread_sample(cands, FRAMES_PER_TASK, rng):
            hind, clicks = frame_targets(targets[shard], start + step, task)
            picks.append(
                {
                    "task": task,
                    "shard": shard,
                    "clip_id": clip,
                    "step": step,
                    "hind_mask": hind,
                    "clicks": clicks,
                }
            )

    # Where each clip's video is: shard k was encoded from packs k, k + n_shards, …
    shards = sorted({p["shard"] for p in picks})
    pack_ids = [j for k in shards for j in range(k, n_packs, n_shards)]
    with ThreadPoolExecutor(READERS) as pool:
        indexes = list(pool.map(lambda j: read_index(pack_dir, j), pack_ids))
    where = {
        str(e["row"]["clip_id"]): (j, e["video"])
        for j, entries in zip(pack_ids, indexes, strict=True)
        for e in entries
    }

    def read_video(clip: str) -> bytes:
        pack, (offset, length) = where[clip]
        with open(pack_paths(pack_dir, pack)["bin"], "rb") as f:
            f.seek(offset)
            return f.read(length)

    clips = sorted({p["clip_id"] for p in picks})
    with ThreadPoolExecutor(READERS) as pool:
        videos = list(pool.map(read_video, clips))
    jobs = [
        (v, sorted({p["step"] * ticks for p in picks if p["clip_id"] == c}))
        for c, v in zip(clips, videos, strict=True)
    ]
    # Threads, not processes: functions of a script module do not pickle reliably
    # into worker processes. At worst the decoding is serial: a few hundred short
    # clips, each decoded only up to its last sampled frame, take about a minute.
    with ThreadPoolExecutor(int(PREP_RES.cpu)) as pool:
        decoded = list(pool.map(_decode_job, jobs))
    frame_of = {
        (c, f): img
        for c, (_, idx), imgs in zip(clips, jobs, decoded, strict=True)
        for f, img in zip(idx, imgs, strict=True)
    }

    arrays = {
        "frames": np.stack(
            [frame_of[(p["clip_id"], p["step"] * ticks)] for p in picks]
        ),  # (N, 360, 640, 3) uint8
        "task": np.array([p["task"] for p in picks]),
        "clip_id": np.array([p["clip_id"] for p in picks]),
        "shard": np.array([p["shard"] for p in picks], dtype=np.int64),
        "step": np.array([p["step"] for p in picks], dtype=np.int64),
        "hind_mask": np.stack([p["hind_mask"] for p in picks]),  # (N, 576) bool
        "true_clicks": np.stack([p["clicks"] for p in picks]),  # (N, K, 2) px, NaN-padded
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
        "n_frames": {t: int((arrays["task"] == t).sum()) for t in TASKS},
        "n_clips_sampled": {t: len({p["clip_id"] for p in picks if p["task"] == t}) for t in TASKS},
        "n_clips_available": per_task_clips,
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(seconds, None, PREP_RES.cpu, PREP_RES.memory_mb / 1024),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    volume.commit()
    return meta


# ============================================================================================
# Step 2: the probe (one L4 per model)
# ============================================================================================
def _weights(repo: str, revision: str) -> Path:
    """A local snapshot of ``repo`` at ``revision`` on the Volume, downloaded once."""
    from huggingface_hub import snapshot_download

    target = HF_DIR / f"{repo.replace('/', '--')}--{revision}"
    done = target / ".complete"
    if not done.exists():
        snapshot_download(repo, revision=revision, local_dir=target)
        done.write_text(json.dumps({"repo": repo, "revision": revision, "at": time.time()}))
        volume.commit()
    return target


def _timed_generate(
    pointer: Any, frames: list[npt.NDArray[np.uint8]], tasks: list[str]
) -> tuple[list[Any], float]:
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = pointer.generate(frames, tasks)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def _probe_config(name: str, frames_key: str) -> dict[str, Any]:
    from mcgnn import system2

    repo, revision = MODELS[NARROWED.get(name, name)]
    return {
        "model": name,
        "narrow_rounds": system2.NARROW_ROUNDS if name in NARROWED else 0,
        "repo": repo,
        "revision": revision,
        "frames_key": frames_key,
        "batch": BATCH,
        "latency_frames_per_task": LATENCY_FRAMES_PER_TASK,
        "max_new_tokens": system2.MAX_NEW_TOKENS,
        "n_examples": N_EXAMPLES,
        "script_sha256": _script_sha256(),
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
def probe(name: str, frames_meta: dict[str, Any]) -> dict[str, Any]:
    """Run one model over the frame sample; return (and store) ``results.json``'s content."""
    import torch

    from mcgnn import system2
    from mcgnn.modal_app import _environment

    started = time.time()
    config = _probe_config(name, frames_meta["key"])
    key = runs.cache_key("qwen_probe", config, config["script_sha256"], frames_meta["key"])[:12]
    out = OUT_ROOT / frames_meta["key"] / f"{name}-{key}"
    if (out / "results.json").exists():
        return json.loads((out / "results.json").read_text())
    # Modal restarts a killed container even with retries=0; a restart stops here
    # instead of paying again (delete the directory to rerun on purpose).
    attempts = out / "attempts.json"
    if attempts.exists():
        raise RuntimeError(f"an earlier attempt did not finish ({attempts.read_text()}); see logs")
    out.mkdir(parents=True, exist_ok=True)
    attempts.write_text(json.dumps({"started": started}))
    volume.commit()

    # Stated rather than inherited: the model runs in bf16, and float32 matmuls
    # (if any) at full precision.
    torch.backends.cuda.matmul.allow_tf32 = False
    data = _read_npz(Path(frames_meta["path"]))
    frames, tasks = data["frames"], [str(t) for t in data["task"]]
    weights = _weights(config["repo"], config["revision"])
    load_started = time.time()
    pointer = system2.Pointer(config["repo"], config["revision"], "cuda", weights_dir=str(weights))
    load_seconds = time.time() - load_started

    # Warm-up (Triton compilation and autotuning), not timed: one call of each batch size.
    pointer.generate(list(frames[:1]), tasks[:1])
    pointer.generate(list(frames[:BATCH]), tasks[:BATCH])
    torch.cuda.reset_peak_memory_stats()

    # Main pass: batches of BATCH frames of one task (equal prompt lengths, no padding).
    gens: list[Any] = [None] * len(frames)
    batch_seconds: list[tuple[int, float]] = []
    for task in TASKS:
        idx = [i for i in range(len(tasks)) if tasks[i] == task]
        for b in range(0, len(idx), BATCH):
            chunk = idx[b : b + BATCH]
            res, sec = _timed_generate(pointer, [frames[i] for i in chunk], [task] * len(chunk))
            batch_seconds.append((len(chunk), sec))
            for i, g in zip(chunk, res, strict=True):
                gens[i] = g

    narrow_seconds = 0.0
    if config["narrow_rounds"]:  # E2b: refine the answers in place, timed separately
        started_narrow = time.time()
        for task in TASKS:
            idx = [i for i in range(len(tasks)) if tasks[i] == task]
            for b in range(0, len(idx), BATCH):
                chunk = idx[b : b + BATCH]
                pointer.narrow(
                    [frames[i] for i in chunk], [task] * len(chunk), [gens[i] for i in chunk],
                    config["narrow_rounds"],
                )  # fmt: skip
        narrow_seconds = time.time() - started_narrow

    # Batch-1 latency, on the first frames of each task; also checks batch invariance.
    single: list[float] = []
    same_text: list[bool] = []
    for task in TASKS:
        for i in [i for i in range(len(tasks)) if tasks[i] == task][:LATENCY_FRAMES_PER_TASK]:
            res, sec = _timed_generate(pointer, [frames[i]], [task])
            single.append(sec)
            same_text.append(res[0].text == gens[i].text)

    records = []
    for i, g in enumerate(gens):
        rec = {
            "index": i,
            "task": tasks[i],
            "clip_id": str(data["clip_id"][i]),
            "step": int(data["step"][i]),
            "text": g.text,
            "valid": g.answer.valid,
            "error": g.answer.error,
            "entity": list(g.answer.entity) if g.answer.entity else None,
            "entity_label": g.answer.entity_label,
            "clicks": [list(c) for c in g.answer.clicks],
            "clamped": g.answer.clamped,
            "n_input_tokens": g.n_input_tokens,
            "n_output_tokens": g.n_output_tokens,
            "truncated": g.truncated,
            "hind_mask": data["hind_mask"][i],
            "true_clicks": data["true_clicks"][i],
        }
        rec.update(score_frame(rec))
        records.append(rec)
    summary = summarise(records)

    full = [s for n, s in batch_seconds if n == BATCH]
    latency = {
        "batch": BATCH,
        "batch_call_s_median": round(float(np.median(full)), 3) if full else None,
        "batch_s_per_frame": round(sum(s for _, s in batch_seconds) / len(frames), 3),
        "single_call_s_median": round(float(np.median(single)), 3),
        "single_call_s_p90": round(float(np.percentile(single, 90)), 3),
        "single_vs_batch_same_text": _rate(same_text),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "load_seconds": round(load_seconds, 1),
        "narrow_s_per_frame": round(narrow_seconds / len(frames), 3),
    }

    examples = choose_examples(records, N_EXAMPLES, SEED)
    (out / "examples").mkdir(exist_ok=True)
    for i in examples:
        r = records[i]
        fname = f"{'sheep' if r['task'] == SHEEP else 'menu'}-{i:03d}.png"
        (out / "examples" / fname).write_bytes(render_example(frames[i], r, name))

    seconds = time.time() - started
    result = {
        "key": key,
        "out_dir": str(out),
        "config": config,
        "frames": {
            k: frames_meta[k] for k in ("key", "n_frames", "n_clips_sampled", "n_clips_available")
        },
        "model": {
            "class": type(pointer.model).__name__,
            "linear_attention": pointer.linear_attention,
            "prompt": system2.PROMPT,
            "answer_prefix": system2.ANSWER_PREFIX,
        },
        **summary,
        "latency": latency,
        "environment": {**_environment(), "fla_core": _package("fla-core")},
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, PROBE_RES.gpu, PROBE_RES.cpu, PROBE_RES.memory_mb / 1024
        ),
        "per_frame": [
            {k: v for k, v in r.items() if k not in ("hind_mask", "true_clicks")} for r in records
        ],
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, default=_jsonable))
    volume.commit()
    return result


def _package(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


# ============================================================================================
# Local entry point
# ============================================================================================
def summary_lines(result: dict[str, Any]) -> list[str]:
    """The verdict first, then the supporting numbers, for the terminal."""
    sheep, menu = result["tasks"][SHEEP], result["tasks"][CRAFT]
    lat, passed = result["latency"], result["pass"]

    def rate(r: dict[str, Any]) -> str:
        if r["rate"] is None:
            return "n/a"
        lo, hi = r["wilson95"]
        return f"{r['rate']:.2f} [{lo:.2f}, {hi:.2f}] n={r['n']}"

    def check(name: str, label: str, r: dict[str, Any]) -> str:
        return f"  {label:<24}{rate(r)}  (≥{PASS[name]})  {'ok' if passed[name] else 'FAIL'}"

    return [
        f"\n{result['config']['model']}  {'PASS' if passed['all'] else 'FAIL'}"
        f"   (linear attention: {result['model']['linear_attention']})",
        check("sheep_in_mask", "sheep in mask ±1 patch", sheep["in_mask"]),
        check("menu_first_click_20px", "menu 1st click ≤20 px", menu["first_click_20px"]),
        check("json_valid", "JSON valid", result["json_valid"]),
        f"  sheep: strict {rate(sheep['in_mask_strict'])}; "
        f"median dist to centroid {sheep['median_dist_to_centroid_px']} px; "
        f"no entity {rate(sheep['no_entity'])}",
        f"  menu: ±1 patch {rate(menu['first_click_one_patch'])}; "
        f"any next click {rate(menu['first_click_any_20px'])}; "
        f"median error {menu['median_first_click_error_px']} px; "
        f"no clicks {rate(menu['no_clicks'])}",
        f"  latency: batch {lat['batch']} {lat['batch_call_s_median']} s/call "
        f"({lat['batch_s_per_frame']} s/frame); batch 1 {lat['single_call_s_median']} s "
        f"(p90 {lat['single_call_s_p90']})",
        f"  tokens/call (sheep/menu): in {sheep['input_tokens_mean']}/{menu['input_tokens_mean']}, "
        f"out {sheep['output_tokens_mean']}/{menu['output_tokens_mean']}; "
        f"peak GPU {lat['peak_gpu_memory_gib']} GiB",
        f"  {result['seconds']} s, cost ≈ ${result['cost_usd_est']}",
    ]


def download(remote_dir: str, local_dir: Path) -> list[Path]:
    """Copy ``results.json`` and the example images from the Volume (path relative to its root)."""
    written = []
    for entry in volume.listdir(remote_dir, recursive=True):
        if not entry.path.endswith((".json", ".png")) or entry.path.endswith("attempts.json"):
            continue
        local = local_dir / Path(entry.path).relative_to(remote_dir)
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
        written.append(local)
    return written


@app.local_entrypoint()
def main(models: str = ",".join(MODELS)) -> None:
    """Prepare the frames, probe each model in parallel, print the verdicts, download outputs.

    Args:
        models: comma-separated arm names (default: every arm in ``MODELS``).
    """
    names = [m for m in models.split(",") if m]
    if unknown := set(names) - set(MODELS) - set(NARROWED):
        known = sorted([*MODELS, *NARROWED])
        raise SystemExit(f"unknown models {sorted(unknown)}; choose from {known}")
    meta = prepare_frames.remote()
    print(
        f"frames {meta['key']}: {meta['n_frames']} from {meta['n_clips_sampled']} held-out clips"
        f" (cost ≈ ${meta['cost_usd_est']})"
    )
    for result in probe.starmap([(n, meta) for n in names]):
        print("\n".join(summary_lines(result)))
        remote_dir = str(Path(result["out_dir"]).relative_to(VOLUME_MOUNT))
        local_dir = LOCAL_OUT / Path(remote_dir).relative_to("checks/qwen-probe")
        files = download(remote_dir, local_dir)
        print(f"  downloaded {len(files)} files to {local_dir}/")
    remote = f"checks/qwen-probe/{meta['key']}"
    print(f"\n  if disconnected: modal volume get mcgnn-data {remote} {LOCAL_OUT}/")
