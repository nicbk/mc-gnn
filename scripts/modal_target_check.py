"""E0 check of the hindsight targets against SAM 2, and an export for tuning the tracker.

Experiment E0 of features/system2-graph (acceptance.md). A seeded sample of
``kill_entity:sheep`` clips, 40 from training players (``split = "train"``,
for tuning the tracker locally) and 40 held out (``split = "val"``, for the
pass check), gets:

1. **SAM 2.1 masks**, the reference: a positive point on the crosshair
   (320, 180) of the hit step's frame (the last attack press at or before the
   event frame, from the clip's own actions, as ``mcgnn.targets.hindsight``
   computes it), propagated forward to the end and, from a fresh start,
   backward to step 0 over the clip's 5 Hz step frames (as
   ``hindsight_masks`` runs two independent trackers out from the hit step).
   It does not need the targets stage's output.
2. **A token export** for local tuning: each clip's DINOv3 tokens exactly as
   the extract stage stored them (int8 rows and fp16 scales), per-step camera
   degrees, the GameWAM actions and state, the hit step, and the step frames
   at 320×180.
3. **The comparison** with the stored tracker targets, only when a targets
   record exists. Pass criterion (fixed before the run), on the held-out
   clips: on steps where SAM 2's patch mask is non-empty, the hindsight mask's
   centroid patch lies inside SAM 2's mask dilated by one patch on at least
   80% of them (a step without a tracked target counts as a miss). Also
   reported, per clip and pooled per split: patch IoU, how often the tracker
   has the target at all, visibility agreement, the same centroid check for
   the *delivered* target (slot 0, what the policy sees), and the share of
   steps where slot 0 is visible, off-screen with a bearing, or unknown.

Outputs, under ``/vol/checks/target-check/<key>/`` (``<key>`` hashes the
sample sizes, the extract keys, SAM's revision and this script, so a relaunch
returns the stored result instead of paying again; the comparison is not part
of the key, so recomputed targets are compared locally from the files):

- ``tokens-train.npz``, ``tokens-val.npz``: the export (``build_export``);
- ``sam_masks.npz``: SAM 2's per-step patch coverage, object scores and
  pixel masks, clips in the same order as ``tokens-train`` then
  ``tokens-val`` (``clip_ids`` and ``split`` stored in every file);
- ``results.json``: config, per-clip records, comparison (if any), cost;
- ``videos/*.mp4``: overlays of 8 held-out clips for review.

One L4 container, 30 min hard stop, ``retries=0``. Launch, from the
repository root (the local entrypoint then downloads everything to
``outputs/target_check/<key>/``; about 1-2 GB):

    uv run modal run scripts/modal_target_check.py [--n-train 40 --n-val 40]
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
from typing import TYPE_CHECKING, Any

import modal
import numpy as np
import numpy.typing as npt

from mcgnn import costs, runs
from mcgnn.modal_app import VOLUME_MOUNT, Resources, hf_secret, image, volume

if TYPE_CHECKING:
    import torch

app = modal.App("mcgnn-target-check", image=image)

# -- What is checked (part of the cache key) -------------------------------------------------
EVENT = "kill_entity:sheep"
SPLITS = ("train", "val")  # training players (tuning), held-out players (pass check)
N_TRAIN, N_VAL = 40, 40  # default clips per split
N_VIDEOS = 8  # held-out clips: half the worst by the pass metric, half the first others
SEED = 0  # the clip sample; each split draws from its own generator
# SAM 2.1 Hiera-S in Hugging Face format (config.json: architectures = Sam2VideoModel),
# Apache-2.0, not gated. Revision = the repo's commit of 2025-08-15.
SAM_REPO = "facebook/sam2.1-hiera-small"
SAM_REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
CROSSHAIR_PX = (320.0, 180.0)  # (x, y) in the 640×360 frame
# SAM is prompted with four positive points on the crosshair's diagonals, not at
# its centre: a point on the centre segments the white "+" overlay itself
# (a 48-pixel mask; found 2026-10-12 after 10 of 12 clips came back empty).
PROMPT_OFFSET_PX = 6.0
PROMPT_POINTS = [
    [CROSSHAIR_PX[0] + dx * PROMPT_OFFSET_PX, CROSSHAIR_PX[1] + dy * PROMPT_OFFSET_PX]
    for dx in (-1, 1)
    for dy in (-1, 1)
]
PATCH_MIN_FRACTION = 0.25  # a patch is in SAM's mask if at least this share of its pixels are
PASS_THRESHOLD = 0.80

# -- Frame and token geometry (mcgnn.targets.geometry) ---------------------------------------
FRAME_H, FRAME_W = 360, 640
ROWS, COLS, PATCH = 18, 32, 20  # token grid; each token covers PATCH × PATCH px
N_PATCHES = ROWS * COLS  # 576
EXPORT_SHRINK = 2  # exported step frames are 320×180
VIDEO_SCALE = 2  # overlay videos are 1280×720
VIDEO_FPS = 5  # one frame per decision step

RES = Resources(cpu=4.0, memory_mb=24 * 1024, gpu="L4")
TIMEOUT_S = 30 * 60
OUT_ROOT = Path(VOLUME_MOUNT) / "checks" / "target-check"
LOCAL_OUT = Path("outputs") / "target_check"
INDEX_READERS = 16  # parallel small-file reads (Volume I/O rules)


# ============================================================================================
# Masks and metrics (pure numpy; tested in tests/test_target_check.py)
# ============================================================================================
def unpack_patch_masks(packed: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Bit-packed masks as the targets stage stores them, ``(..., 72)`` → ``(..., 576)`` bool."""
    return np.unpackbits(packed, axis=-1, count=N_PATCHES).astype(np.bool_)


def patch_coverage(pixels: npt.NDArray[np.bool_]) -> npt.NDArray[np.float32]:
    """Share of each token's pixels inside a pixel mask.

    Args:
        pixels: ``(360, 640)`` bool mask of the 640×360 frame.

    Returns:
        ``(576,)`` float32 in [0, 1]; patch ``row * 32 + col`` covers
        x ∈ [20·col, 20·col + 20), y ∈ [20·row, 20·row + 20).
    """
    assert pixels.shape == (FRAME_H, FRAME_W), pixels.shape
    blocks = pixels.reshape(ROWS, PATCH, COLS, PATCH).astype(np.float32)
    return blocks.mean(axis=(1, 3)).reshape(N_PATCHES)


def dilate_patches(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """``(576,)`` bool → the mask grown by one patch in all 8 directions (as the tracker does)."""
    grid = mask.reshape(ROWS, COLS)
    padded = np.pad(grid, 1)
    grown = np.zeros_like(grid)
    for dr in range(3):
        for dc in range(3):
            grown |= padded[dr : dr + ROWS, dc : dc + COLS]
    return grown.reshape(N_PATCHES)


def centroid_patch(mask: npt.NDArray[np.bool_]) -> int:
    """Token containing the mean of the mask's patch centres (the tracker's ``centroid``).

    Args:
        mask: ``(576,)`` bool, not empty.

    Returns:
        Patch index ``row * 32 + col`` of the centroid pixel.
    """
    rows, cols = np.divmod(np.flatnonzero(mask), COLS)
    x = float(((cols + 0.5) * PATCH).mean())
    y = float(((rows + 0.5) * PATCH).mean())
    return int(y // PATCH) * COLS + int(x // PATCH)


def centroid_hits(
    tracked: npt.NDArray[np.bool_], reference: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Per step: is the tracked mask's centroid patch inside the reference mask (+1 patch)?

    Args:
        tracked: ``(S, 576)`` bool tracker masks.
        reference: ``(S, 576)`` bool SAM 2 patch masks.

    Returns:
        ``(S,)`` bool; False where either mask is empty.
    """
    hits = np.zeros(len(tracked), dtype=np.bool_)
    for s in range(len(tracked)):
        if tracked[s].any() and reference[s].any():
            hits[s] = bool(dilate_patches(reference[s])[centroid_patch(tracked[s])])
    return hits


def patch_iou(a: npt.NDArray[np.bool_], b: npt.NDArray[np.bool_]) -> npt.NDArray[np.float32]:
    """Per-step IoU of two ``(S, 576)`` bool masks; 1 where both are empty."""
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0).astype(np.float32)


def clip_metrics(
    hind: npt.NDArray[np.bool_],
    delivered: npt.NDArray[np.bool_],
    sam: npt.NDArray[np.bool_],
    slot0_visible: npt.NDArray[np.bool_],
    slot0_has_bearing: npt.NDArray[np.bool_],
) -> dict[str, int | float]:
    """Step counts of one clip (fractions are derived from them in ``pooled``).

    Args:
        hind: ``(S, 576)`` tracker hindsight masks (``hind_mask``).
        delivered: ``(S, 576)`` slot 0 masks (``mask[:, 0]``), what the policy sees.
        sam: ``(S, 576)`` SAM 2 patch masks.
        slot0_visible: ``(S,)`` ``visible[:, 0]``.
        slot0_has_bearing: ``(S,)`` ``has_bearing[:, 0]``.

    Returns:
        Counts over the clip's steps; ``sam_steps`` (SAM sees the target) is
        the denominator of the centroid, presence and IoU measures.
    """
    sees = sam.any(1)
    hind_on, delivered_on = hind.any(1), delivered.any(1)
    return {
        "steps": len(sam),
        "sam_steps": int(sees.sum()),
        "hind_centroid_in": int((centroid_hits(hind, sam) & sees).sum()),
        "hind_present": int((hind_on & sees).sum()),
        "hind_iou_sum": float(patch_iou(hind, sam)[sees].sum()),
        "delivered_centroid_in": int((centroid_hits(delivered, sam) & sees).sum()),
        "delivered_present": int((delivered_on & sees).sum()),
        "delivered_iou_sum": float(patch_iou(delivered, sam)[sees].sum()),
        "visibility_agree": int((hind_on == sees).sum()),
        "both_empty": int((~hind_on & ~sees).sum()),
        "hind_only": int((hind_on & ~sees).sum()),
        "sam_only": int((~hind_on & sees).sum()),
        "slot0_visible": int(slot0_visible.sum()),
        "slot0_offscreen_bearing": int((~slot0_visible & slot0_has_bearing).sum()),
        "slot0_unknown": int((~slot0_visible & ~slot0_has_bearing).sum()),
    }


def fractions(counts: dict[str, Any]) -> dict[str, float | None]:
    """The reported fractions from (per-clip or summed) step counts; None if undefined."""

    def ratio(num: float, den: float) -> float | None:
        return round(num / den, 4) if den else None

    sam_steps, steps = counts["sam_steps"], counts["steps"]
    return {
        "hind_centroid_in_mask": ratio(counts["hind_centroid_in"], sam_steps),
        "hind_present": ratio(counts["hind_present"], sam_steps),
        "hind_iou": ratio(counts["hind_iou_sum"], sam_steps),
        "delivered_centroid_in_mask": ratio(counts["delivered_centroid_in"], sam_steps),
        "delivered_present": ratio(counts["delivered_present"], sam_steps),
        "delivered_iou": ratio(counts["delivered_iou_sum"], sam_steps),
        "visibility_agreement": ratio(counts["visibility_agree"], steps),
        "sam_visible": ratio(sam_steps, steps),
        "slot0_visible": ratio(counts["slot0_visible"], steps),
        "slot0_offscreen_bearing": ratio(counts["slot0_offscreen_bearing"], steps),
        "slot0_unknown": ratio(counts["slot0_unknown"], steps),
    }


def pooled(per_clip: list[dict[str, Any]]) -> dict[str, Any]:
    """Overall result: counts summed over clips (the pass metric pools steps), plus spread.

    Args:
        per_clip: one entry per clip with a ``counts`` dict from ``clip_metrics``.

    Returns:
        ``counts``, ``fractions``, the spread of the per-clip pass metric,
        and ``pass`` (pooled centroid-in-mask ≥ ``PASS_THRESHOLD``).
    """
    keys = per_clip[0]["counts"].keys()
    total = {k: sum(c["counts"][k] for c in per_clip) for k in keys}
    overall = fractions(total)
    per = [c["fractions"]["hind_centroid_in_mask"] for c in per_clip]
    per = [p for p in per if p is not None]
    spread = (
        {
            "n_clips_with_sam_steps": len(per),
            "min": round(float(np.min(per)), 4),
            "q25": round(float(np.quantile(per, 0.25)), 4),
            "median": round(float(np.median(per)), 4),
            "mean": round(float(np.mean(per)), 4),
        }
        if per
        else {"n_clips_with_sam_steps": 0}
    )
    metric = overall["hind_centroid_in_mask"]
    return {
        "counts": total,
        "fractions": overall,
        "per_clip_hind_centroid_in_mask": spread,
        "pass_threshold": PASS_THRESHOLD,
        "pass": metric is not None and metric >= PASS_THRESHOLD,
    }


def choose_video_clips(per_clip: list[dict[str, Any]], n: int) -> list[tuple[int, str]]:
    """Which clips get overlay videos: the ``n // 2`` worst by the pass metric, then the rest.

    Args:
        per_clip: entries in clip order, with ``fractions`` (``hind_centroid_in_mask``)
            where the clip's targets were compared; without any, the first ``n``.
        n: number of videos.

    Returns:
        ``(index into per_clip, "worst" | "sample")``; "sample" ones are the
        first remaining clips in clip order, so the choice is deterministic.
    """
    metric = [(c.get("fractions") or {}).get("hind_centroid_in_mask") for c in per_clip]
    scored = [(m, i) for i, m in enumerate(metric) if m is not None]
    worst = [i for _, i in sorted(scored)[: n // 2]]
    rest = [i for i in range(len(per_clip)) if i not in worst][: n - len(worst)]
    return [(i, "worst") for i in worst] + [(i, "sample") for i in rest]


# ============================================================================================
# Overlay rendering (numpy + OpenCV for lines and text)
# ============================================================================================
GREEN, RED, BLUE, WHITE = (40, 220, 40), (255, 40, 40), (40, 110, 255), (255, 255, 255)


def upscale(image: npt.NDArray[Any], scale: int) -> npt.NDArray[Any]:
    """Nearest-neighbour upscale of an ``(H, W, ...)`` array by an integer factor."""
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def patch_pixels(mask: npt.NDArray[np.bool_], scale: int) -> npt.NDArray[np.bool_]:
    """``(576,)`` patch mask → ``(360·scale, 640·scale)`` pixel mask."""
    return upscale(mask.reshape(ROWS, COLS), PATCH * scale)


def outline(mask: npt.NDArray[np.bool_], thickness: int) -> npt.NDArray[np.bool_]:
    """Inner boundary of a ``(H, W)`` bool mask, ``thickness`` px wide."""
    inner = mask.copy()
    for _ in range(thickness):
        padded = np.pad(inner, 1)
        inner = inner & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~inner


def bearing_arrow(
    pitch: float, yaw: float, centre: tuple[int, int], length: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Arrow from the screen centre toward a bearing, in output pixels.

    Args:
        pitch: degrees; positive = the target is below (look down to centre it).
        yaw: degrees; positive = the target is to the right.
        centre: ``(x, y)`` arrow start.
        length: arrow length in pixels.

    Returns:
        ``(start, end)`` integer ``(x, y)`` points.
    """
    from mcgnn.targets.geometry import point_of_bearing

    x, y = point_of_bearing(pitch, yaw)  # 640×360 px, possibly far off-screen
    dx, dy = x - FRAME_W / 2, y - FRAME_H / 2
    norm = max(float(np.hypot(dx, dy)), 1e-6)
    end = (round(centre[0] + length * dx / norm), round(centre[1] + length * dy / norm))
    return centre, end


def render_step(
    frame: npt.NDArray[np.uint8],
    hind: npt.NDArray[np.bool_],
    sam_pixels: npt.NDArray[np.bool_],
    delivered: npt.NDArray[np.bool_],
    slot0: dict[str, Any] | None,
    header: str,
    status: str,
    scale: int = VIDEO_SCALE,
) -> npt.NDArray[np.uint8]:
    """One overlay frame for human review.

    Tracker hindsight mask tinted green, SAM 2 mask outlined red, the delivered
    target (slot 0) outlined blue; when slot 0 is off-screen with a bearing, a
    blue arrow toward it and "off-screen, age N".

    Args:
        frame: ``(360, 640, 3)`` uint8 RGB.
        hind: ``(576,)`` bool hindsight mask.
        sam_pixels: ``(360, 640)`` bool SAM 2 mask.
        delivered: ``(576,)`` bool slot 0 mask.
        slot0: ``visible`` (bool), ``has_bearing`` (bool), ``bearing``
            ([pitch, yaw] degrees), ``age`` (steps since seen); None when
            there are no stored targets (only SAM 2 is drawn).
        header: text for the top line (clip and step).
        status: text for the second line (this step's check).
        scale: integer upscale factor.

    Returns:
        ``(360·scale, 640·scale, 3)`` uint8 RGB.
    """
    import cv2

    out = upscale(frame, scale).astype(np.float32)
    tint = patch_pixels(hind, scale)
    out[tint] = 0.55 * out[tint] + 0.45 * np.array(GREEN, dtype=np.float32)
    out = out.astype(np.uint8)
    out[outline(upscale(sam_pixels, scale), 2 * scale)] = RED
    out[outline(patch_pixels(delivered, scale), 2 * scale)] = BLUE
    out = np.ascontiguousarray(out)

    w, h = FRAME_W * scale, FRAME_H * scale
    font, size, bold = cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, 1 + scale // 2
    out[: 38 * scale] = (out[: 38 * scale] * 0.35).astype(np.uint8)  # dark band for text
    cv2.putText(out, header, (6 * scale, 15 * scale), font, size, WHITE, 1, cv2.LINE_AA)
    cv2.putText(out, status, (6 * scale, 32 * scale), font, size, WHITE, 1, cv2.LINE_AA)
    x = w - 230 * scale
    legend = [("hindsight", GREEN), ("SAM 2", RED), ("delivered", BLUE)]
    for text, colour in legend if slot0 is not None else legend[1:2]:
        cv2.putText(out, text, (x, 32 * scale), font, size, colour, bold, cv2.LINE_AA)
        x += 78 * scale
    if slot0 is not None and not slot0["visible"]:
        if slot0["has_bearing"]:
            pitch, yaw = (float(v) for v in slot0["bearing"])
            start, end = bearing_arrow(pitch, yaw, (w // 2, h // 2), 70 * scale)
            # A black underlay keeps the arrow visible against the (blue) sky.
            cv2.arrowedLine(out, start, end, (0, 0, 0), 4 * scale, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(out, start, end, BLUE, 2 * scale, cv2.LINE_AA, tipLength=0.25)
            text = f"off-screen, age {int(slot0['age'])} (pitch {pitch:+.0f}, yaw {yaw:+.0f})"
        else:
            text = "delivered target: unknown"
        out[h - 20 * scale :] = (out[h - 20 * scale :] * 0.35).astype(np.uint8)
        cv2.putText(out, text, (6 * scale, h - 6 * scale), font, size, BLUE, bold, cv2.LINE_AA)
    return out


def write_mp4(path: Path, frames: npt.NDArray[np.uint8], fps: int = VIDEO_FPS) -> None:
    """Write ``(T, H, W, 3)`` uint8 RGB frames (H, W even) as H.264 (PyAV's libx264)."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames.shape[1], frames.shape[2]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def render_clip(clip: dict[str, Any], sam_pixels: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    """All overlay frames of one clip, ``(S, 720, 1280, 3)`` uint8 (see ``render_step``).

    Args:
        clip: ``clip_id``, ``hit_step``, ``frames`` ``(S, 360, 640, 3)`` and,
            if the targets stage's output exists, ``targets`` (as
            ``load_clip_data`` adds them); without it only SAM 2 is drawn.
        sam_pixels: ``(S, 360, 640)`` bool SAM 2 masks.
    """
    n = len(clip["frames"])
    t = clip.get("targets")
    sam = np.stack([patch_coverage(p) >= PATCH_MIN_FRACTION for p in sam_pixels])
    hits = centroid_hits(t["hind"], sam) if t is not None else None
    empty = np.zeros(N_PATCHES, dtype=np.bool_)
    frames = []
    for s in range(n):
        marks = (" [hit]" if s == clip["hit_step"] else "") + (" [S2]" if s % 5 == 0 else "")
        header = f"{clip['clip_id'][:48]}  step {s}/{n - 1}{marks}"
        if t is None or hits is None:
            status = "SAM 2: target" if sam[s].any() else "SAM 2: no target"
            layers = (empty, empty, None)
        else:
            if not sam[s].any():
                status = "SAM 2: no target"
            elif not t["hind"][s].any():
                status = "hindsight: no target (miss)"
            else:
                status = f"hindsight centroid in SAM 2: {'yes' if hits[s] else 'NO'}"
            slot0 = {
                "visible": bool(t["visible"][s, 0]),
                "has_bearing": bool(t["has_bearing"][s, 0]),
                "bearing": t["bearing"][s, 0],
                "age": int(t["age"][s, 0]),
            }
            layers = (t["hind"][s], t["delivered"][s], slot0)
        hind, delivered, slot0 = layers
        frames.append(
            render_step(clip["frames"][s], hind, sam_pixels[s], delivered, slot0, header, status)
        )
    return np.stack(frames)


# ============================================================================================
# Clip data: selection, decoding, the token export
# ============================================================================================
def decode_step_frames(video: bytes, ticks: int, n_steps: int) -> npt.NDArray[np.uint8]:
    """The frame starting each decision step, as the extract stage chose them.

    Args:
        video: the clip's MP4 bytes (20 Hz, 640×360).
        ticks: frames per decision step (4).
        n_steps: decision steps the extract stage kept for this clip.

    Returns:
        ``(n_steps, 360, 640, 3)`` uint8 RGB; step ``s`` is frame ``s * ticks``.
    """
    import av

    kept: list[npt.NDArray[np.uint8]] = []
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"  # as in mcgnn.stages.extract (FFmpeg threads leaked)
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i % ticks == 0:
                kept.append(frame.to_ndarray(format="rgb24"))
            if len(kept) == n_steps:
                break
    if len(kept) < n_steps:
        raise ValueError(f"video has {len(kept)} step frames, the extract kept {n_steps}")
    frames = np.stack(kept)
    assert frames.shape[1:] == (FRAME_H, FRAME_W, 3), frames.shape
    return frames


def downsample_frames(frames: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """``(S, 360, 640, 3)`` uint8 → ``(S, 180, 320, 3)`` uint8, each pixel a 2×2 mean."""
    s, h, w, c = frames.shape
    k = EXPORT_SHRINK
    blocks = frames.reshape(s, h // k, k, w // k, k, c).astype(np.float32)
    return np.rint(blocks.mean(axis=(2, 4))).astype(np.uint8)


def clip_hit_step(actions: npt.NDArray[np.floating], ticks: int, n_steps: int) -> int:
    """The step whose frame has the target under the crosshair, from the clip's actions.

    The last attack-press onset at or before the event frame (87), as a
    step, exactly as ``mcgnn.targets.hindsight.clip_targets`` seeds its tracker.

    Args:
        actions: ``(T, 22)`` GameWAM action vectors (attack = column 9).
        ticks: frames per decision step (4).
        n_steps: decision steps of the clip.
    """
    from mcgnn.targets.hindsight import hit_frame

    return min(hit_frame(actions) // ticks, n_steps - 1)


def _read_npz(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def select_clips(
    sources: list[dict[str, Any]], counts: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    """A seeded sample of ``EVENT`` clips per split, base extract first.

    Args:
        sources: per extract, ``labels`` (shard → labels arrays).
        counts: clips wanted per split (``"train"``: training players,
            ``"val"``: held-out players). The base extract (sources[0]) is
            used alone if it has enough, otherwise the next source fills in.
        seed: seed of the sample; each split has its own generator, so
            changing one split's count does not change the other's clips.

    Returns:
        Clip dicts (``split``, ``source``, ``shard``, ``clip_id``, ``start``,
        ``n_steps``): the train clips, then the val clips, each sorted by
        source then clip id. Sets ``src["n_candidates"][split]``.
    """
    chosen: list[dict[str, Any]] = []
    for split_index, split in enumerate(SPLITS):
        rng = np.random.default_rng([seed, split_index])
        held_out = split == "val"
        taken = 0
        for src_index, src in enumerate(sources):
            candidates = []
            for shard, z in sorted(src["labels"].items()):
                for clip_id, event, is_val, start, steps in zip(
                    z["clip_ids"], z["events"], z["is_val"], z["starts"], z["n_steps"], strict=True
                ):
                    if bool(is_val) == held_out and str(event) == EVENT:
                        candidates.append(
                            {
                                "split": split,
                                "source": src_index,
                                "shard": shard,
                                "clip_id": str(clip_id),
                                "start": int(start),
                                "n_steps": int(steps),
                            }
                        )
            candidates.sort(key=lambda c: c["clip_id"])
            src.setdefault("n_candidates", {})[split] = len(candidates)
            want = min(counts[split] - taken, len(candidates))
            if want > 0:
                picked = sorted(rng.choice(len(candidates), size=want, replace=False).tolist())
                chosen += [candidates[i] for i in picked]
                taken += want
    return chosen


def build_export(clips: list[dict[str, Any]], ticks: int) -> dict[str, npt.NDArray[Any]]:
    """The token export of some clips, concatenated in their order.

    Args:
        clips: dicts with ``clip_id``, ``split``, ``source_name``, ``shard``,
            ``start``, ``n_steps`` (S), ``hit_step``, ``hit_step_targets``
            (-1 if no targets), ``features`` ``(S, 576, D)`` int8, ``scales``
            ``(S, 576)`` fp16, ``camera`` ``(S, 2)``, ``frames_small``
            ``(S, 180, 320, 3)`` uint8, ``actions`` ``(T, 22)``, ``state`` ``(T, 6)``.
        ticks: frames per decision step.

    Returns:
        Per clip: ``clip_ids``, ``split``, ``source``, ``shard``, ``start`` (row
        in the extract shard), ``n_steps``, ``hit_step``, ``hit_step_targets``.
        Per step (clip ``i`` is rows ``step_offsets[i]:step_offsets[i + 1]``):
        ``features`` int8 and ``scales`` fp16 exactly as stored (dequantise
        with ``mcgnn.features.quantize.dequantize``), ``camera`` ``(N, 2)``
        [pitch, yaw] degrees turned during the step (sum of its ticks),
        ``frames`` ``(N, 180, 320, 3)`` uint8. Per 20 Hz frame (clip ``i`` is
        rows ``frame_offsets[i]:frame_offsets[i + 1]``): ``actions`` and ``state``.
    """
    for c in clips:
        assert c["features"].dtype == np.int8, c["features"].dtype
        assert c["scales"].dtype == np.float16, c["scales"].dtype
        assert len(c["features"]) == len(c["scales"]) == len(c["camera"]) == c["n_steps"]
    n_steps = np.array([c["n_steps"] for c in clips], dtype=np.int64)
    n_frames = np.array([len(c["actions"]) for c in clips], dtype=np.int64)
    return {
        "clip_ids": np.array([c["clip_id"] for c in clips]),
        "split": np.array([c["split"] for c in clips]),
        "source": np.array([c["source_name"] for c in clips]),
        "shard": np.array([c["shard"] for c in clips], dtype=np.int64),
        "start": np.array([c["start"] for c in clips], dtype=np.int64),
        "n_steps": n_steps,
        "step_offsets": np.concatenate([[0], np.cumsum(n_steps)]),
        "frame_offsets": np.concatenate([[0], np.cumsum(n_frames)]),
        "hit_step": np.array([c["hit_step"] for c in clips], dtype=np.int64),
        "hit_step_targets": np.array([c["hit_step_targets"] for c in clips], dtype=np.int64),
        "ticks_per_step": np.array(ticks),
        "features": np.concatenate([c["features"] for c in clips]),
        "scales": np.concatenate([c["scales"] for c in clips]),
        "camera": np.concatenate([c["camera"] for c in clips]).astype(np.float32),
        "frames": np.concatenate([c["frames_small"] for c in clips]),
        "actions": np.concatenate([c["actions"] for c in clips]).astype(np.float32),
        "state": np.concatenate([c["state"] for c in clips]).astype(np.float32),
    }


def build_sam_export(
    clips: list[dict[str, Any]],
    pixels: list[npt.NDArray[np.bool_]],
    scores: list[npt.NDArray[np.float32]],
) -> dict[str, npt.NDArray[Any]]:
    """SAM 2's masks of all clips, in clip order (train then val, as the token exports).

    Args:
        clips: dicts with ``clip_id``, ``split``, ``n_steps``, ``hit_step``.
        pixels: per clip, ``(S, 360, 640)`` bool masks.
        scores: per clip, ``(S,)`` object-presence logits.

    Returns:
        ``clip_ids``, ``split``, ``n_steps``, ``step_offsets``, ``hit_step``;
        per step ``coverage`` ``(N, 576)`` fp16 (share of each token's pixels in
        the mask; ``>= PATCH_MIN_FRACTION`` is the patch mask), ``object_score``
        ``(N,)`` and ``pixels_packed`` ``(N, 360, 80)`` (``np.unpackbits(...,
        axis=-1)`` restores ``(N, 360, 640)``).
    """
    n_steps = np.array([c["n_steps"] for c in clips], dtype=np.int64)
    every = np.concatenate(pixels)
    return {
        "clip_ids": np.array([c["clip_id"] for c in clips]),
        "split": np.array([c["split"] for c in clips]),
        "n_steps": n_steps,
        "step_offsets": np.concatenate([[0], np.cumsum(n_steps)]),
        "hit_step": np.array([c["hit_step"] for c in clips], dtype=np.int64),
        "patch_min_fraction": np.array(PATCH_MIN_FRACTION),
        "coverage": np.stack([patch_coverage(p) for p in every]).astype(np.float16),
        "object_score": np.concatenate(scores).astype(np.float32),
        "pixels_packed": np.packbits(every, axis=-1),
    }


def save_npz(path: Path, arrays: dict[str, npt.NDArray[Any]]) -> int:
    """Write a compressed npz on local disk, then copy it to ``path`` as one large file.

    Returns:
        The file's size in bytes.
    """
    work = tempfile.mkdtemp(prefix="target-check-")
    try:
        local = os.path.join(work, path.name)
        np.savez_compressed(local, **arrays)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        shutil.copyfile(local, partial)
        os.replace(partial, path)
        return path.stat().st_size
    finally:
        shutil.rmtree(work, ignore_errors=True)


def write_exports(out: Path, clips: list[dict[str, Any]], ticks: int) -> dict[str, int]:
    """Write ``tokens-<split>.npz`` for each split with clips; return their sizes in bytes.

    Moves the clips' tokens into the files (removes ``features`` and
    ``scales`` from the clip dicts, which are about 14 MB per clip).
    """
    by_split = {s: [c for c in clips if c["split"] == s] for s in SPLITS}

    def write(split: str) -> int:
        mine = by_split[split]
        return save_npz(out / f"tokens-{split}.npz", build_export(mine, ticks)) if mine else 0

    with ThreadPoolExecutor(len(SPLITS)) as pool:  # zlib releases the GIL while compressing
        sizes = dict(zip(SPLITS, pool.map(write, SPLITS), strict=True))
    for clip in clips:
        del clip["features"], clip["scales"]
    return sizes


# ============================================================================================
# Data on the Volume
# ============================================================================================
def load_sources() -> list[dict[str, Any]]:
    """Keys, records and per-shard labels of both cached extractions (targets optional)."""
    from mcgnn.modal_app import _result_dir
    from mcgnn.modal_s2 import data_keys
    from mcgnn.stages.extract import shard_paths

    def read_labels(extract_dir: Path, n_shards: int) -> list[dict[str, npt.NDArray[Any]]]:
        paths = [shard_paths(extract_dir, k)["labels"] for k in range(n_shards)]
        with ThreadPoolExecutor(INDEX_READERS) as pool:
            return list(pool.map(_read_npz, paths))

    keys = data_keys()
    sources = []
    for i, name in enumerate(("base", "added")):
        extract_dir = _result_dir(keys["extracts"][i])
        targets_dir = _result_dir(keys["targets"][i])
        extract_record = runs.read_record(extract_dir)
        if extract_record is None:
            raise FileNotFoundError(f"no extract record for {keys['extracts'][i]}")
        targets_record = runs.read_record(targets_dir)
        pack_key = str(extract_record["upstream"])
        if pack_key != keys["packs"][i]:
            raise RuntimeError(
                f"extract {name} was made from pack {pack_key}, not {keys['packs'][i]}"
            )
        pack_record = runs.read_record(_result_dir(pack_key))
        assert pack_record is not None
        n_shards = int(extract_record["config"]["n_shards"])
        sources.append(
            {
                "name": name,
                "extract_key": keys["extracts"][i],
                "extract_dir": extract_dir,
                "targets_key": keys["targets"][i],
                "targets_dir": targets_dir if targets_record is not None else None,
                "pack_key": pack_key,
                "pack_dir": _result_dir(pack_key),
                "n_shards": n_shards,
                "n_packs": int(pack_record["config"]["n_packs"]),
                "ticks": int(extract_record["config"]["ticks_per_step"]),
                "labels": dict(enumerate(read_labels(extract_dir, n_shards))),
                "targets_summary": {
                    k: v
                    for k, v in (targets_record or {}).get("summary", {}).items()
                    if k.startswith(("bearing_slope", "world_"))
                },
            }
        )
    return sources


def read_tokens(
    extract_dir: Path, shard: int, start: int, n_steps: int
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float16]]:
    """One clip's stored tokens: ``(S, 576, D)`` int8 and ``(S, 576)`` fp16 scales.

    The shard files are 10-21 GB; memory-mapping reads only the clip's rows.
    """
    from mcgnn.stages.extract import shard_paths

    paths = shard_paths(extract_dir, shard)
    rows = slice(start, start + n_steps)
    features = np.load(paths["features"], mmap_mode="r")
    scales = np.load(paths["scales"], mmap_mode="r")
    return np.ascontiguousarray(features[rows]), np.ascontiguousarray(scales[rows])


def load_clip_data(sources: list[dict[str, Any]], clips: list[dict[str, Any]]) -> None:
    """Add each clip's raw data, tokens and (if stored) targets to its dict, in place.

    Adds ``source_name``; ``actions`` ``(T, 22)`` and ``state`` ``(T, 6)``;
    ``camera`` ``(S, 2)`` degrees per step; ``hit_step`` (from the actions);
    ``frames`` ``(S, 360, 640, 3)`` and ``frames_small`` ``(S, 180, 320, 3)``
    uint8; ``features`` / ``scales`` as stored; and, where the targets stage's
    output exists, ``hit_step_targets`` and ``targets``: ``hind`` /
    ``delivered`` ``(S, 576)`` bool, ``visible`` / ``has_bearing`` ``(S, 3)``
    bool, ``bearing`` ``(S, 3, 2)`` degrees, ``age`` ``(S, 3)``
    (``hit_step_targets`` is -1 without it).
    """
    from mcgnn.stages.pack import pack_paths, read_index
    from mcgnn.stages.targets import _clip_arrays, targets_path
    from mcgnn.targets.tracker import step_camera

    shards = sorted({(c["source"], c["shard"]) for c in clips})
    with_targets = [st for st in shards if sources[st[0]]["targets_dir"] is not None]
    with ThreadPoolExecutor(INDEX_READERS) as pool:
        loaded = pool.map(
            lambda st: _read_npz(targets_path(sources[st[0]]["targets_dir"], st[1])), with_targets
        )
        targets = dict(zip(with_targets, loaded, strict=True))

    # Where each clip's files are: extract shard k was encoded from packs k, k + n_shards, …
    pack_ids = sorted(
        {
            (src, p)
            for src, shard in shards
            for p in range(shard, sources[src]["n_packs"], sources[src]["n_shards"])
        }
    )
    with ThreadPoolExecutor(INDEX_READERS) as pool:
        indexes = pool.map(lambda sp: read_index(sources[sp[0]]["pack_dir"], sp[1]), pack_ids)
        where = {
            (src, str(e["row"]["clip_id"])): (pack, e)
            for (src, pack), entries in zip(pack_ids, indexes, strict=True)
            for e in entries
        }

    def read_raw(clip: dict[str, Any]) -> tuple[bytes, bytes]:
        """``(parquet, video)`` bytes: two byte ranges of one large pack file."""
        pack, entry = where[(clip["source"], clip["clip_id"])]
        out = []
        with open(pack_paths(sources[clip["source"]]["pack_dir"], pack)["bin"], "rb") as f:
            for offset, length in (entry["parquet"], entry["video"]):
                f.seek(offset)
                out.append(f.read(length))
        return out[0], out[1]

    def tokens(clip: dict[str, Any]) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float16]]:
        src = sources[clip["source"]]
        return read_tokens(src["extract_dir"], clip["shard"], clip["start"], clip["n_steps"])

    def prepare(clip: dict[str, Any], raw: tuple[bytes, bytes]) -> None:
        src = sources[clip["source"]]
        actions, state = _clip_arrays(raw[0])  # (T, 22), (T, 6) float32
        n, ticks = clip["n_steps"], src["ticks"]
        clip["source_name"] = src["name"]
        clip["actions"], clip["state"] = actions, state
        clip["camera"] = step_camera(actions, ticks, n)
        clip["hit_step"] = clip_hit_step(actions, ticks, n)
        clip["frames"] = decode_step_frames(raw[1], ticks, n)
        clip["frames_small"] = downsample_frames(clip["frames"])
        clip["hit_step_targets"] = -1
        z = targets.get((clip["source"], clip["shard"]))
        if z is None:
            return
        rows = slice(clip["start"], clip["start"] + n)
        index = int(np.flatnonzero(src["labels"][clip["shard"]]["clip_ids"] == clip["clip_id"])[0])
        clip["hit_step_targets"] = int(z["hit_step"][index])
        clip["targets"] = {
            "hind": unpack_patch_masks(z["hind_mask"][rows]),
            "delivered": unpack_patch_masks(z["mask"][rows, 0]),
            "visible": z["visible"][rows],
            "has_bearing": z["has_bearing"][rows],
            "bearing": z["bearing"][rows],
            "age": z["age"][rows],
        }

    with ThreadPoolExecutor(INDEX_READERS) as pool:
        raws = list(pool.map(read_raw, clips))
        for clip, (features, scales) in zip(clips, pool.map(tokens, clips), strict=True):
            clip["features"], clip["scales"] = features, scales
    with ThreadPoolExecutor(int(RES.cpu)) as pool:  # decoding; each FFmpeg on one thread
        list(pool.map(prepare, clips, raws))


# ============================================================================================
# SAM 2
# ============================================================================================
def load_sam(device: torch.device) -> tuple[Any, Any]:
    """SAM 2.1 video model and processor (transformers' ``Sam2VideoModel``), in eval mode."""
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    model = Sam2VideoModel.from_pretrained(SAM_REPO, revision=SAM_REVISION).to(device).eval()
    processor = Sam2VideoProcessor.from_pretrained(SAM_REPO, revision=SAM_REVISION)
    return model, processor


def sam_track(
    model: Any, processor: Any, frames: npt.NDArray[np.uint8], hit_step: int, device: torch.device
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]:
    """SAM 2 masks of the object under the crosshair at ``hit_step``, tracked both ways.

    The point prompt goes on ``hit_step``'s frame; propagation runs forward to
    the end and, from a fresh start (the cached image features are kept),
    backward to step 0, like the two trackers of ``hindsight_masks``.

    Args:
        model: ``Sam2VideoModel`` on ``device``.
        processor: its ``Sam2VideoProcessor``.
        frames: ``(S, 360, 640, 3)`` uint8 RGB step frames (5 Hz).
        hit_step: the frame to prompt.
        device: where inference runs.

    Returns:
        ``pixels`` ``(S, 360, 640)`` bool masks and ``scores`` ``(S,)`` float32
        object-presence logits (SAM 2 outputs an empty mask when ≤ 0).
    """
    import torch

    n = len(frames)
    pixels = np.zeros((n, FRAME_H, FRAME_W), dtype=np.bool_)
    scores = np.full(n, np.nan, dtype=np.float32)
    session = processor.init_video_session(
        video=list(frames),
        inference_device=device,
        max_vision_features_cache_size=n,  # each frame's image features computed once
        dtype=torch.float32,
    )
    for reverse in (False, True):
        session.reset_tracking_data()
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=hit_step,
            obj_ids=1,
            input_points=[[PROMPT_POINTS]],  # (image, object, point, xy) in frame px
            input_labels=[[[1] * len(PROMPT_POINTS)]],  # all positive
        )
        model(inference_session=session, frame_idx=hit_step)  # the prompted frame
        for out in model.propagate_in_video_iterator(
            session, start_frame_idx=hit_step, reverse=reverse
        ):
            masks = processor.post_process_masks(
                [out.pred_masks], original_sizes=[[FRAME_H, FRAME_W]], binarize=True
            )[0]  # (objects, 1, 360, 640) bool, logits > 0
            pixels[out.frame_idx] = masks[0, 0].cpu().numpy()
            scores[out.frame_idx] = float(out.object_score_logits.reshape(-1)[0])
    return pixels, scores


def clip_record(clip: dict[str, Any], sam: npt.NDArray[np.bool_]) -> dict[str, Any]:
    """One clip's entry in ``results.json``; the comparison only if its targets exist.

    Args:
        clip: as ``load_clip_data`` leaves it.
        sam: ``(S, 576)`` bool SAM 2 patch masks.
    """
    sees = sam.any(1)
    record: dict[str, Any] = {
        "clip_id": clip["clip_id"],
        "split": clip["split"],
        "source": clip["source_name"],
        "n_steps": clip["n_steps"],
        "hit_step": clip["hit_step"],
        "hit_step_targets": clip["hit_step_targets"] if "targets" in clip else None,
        "sam_patches_at_hit": int(sam[clip["hit_step"]].sum()),
        "sam_visible_steps": int(sees.sum()),
        "sam_mean_patches_when_visible": round(float(sam.sum(1)[sees].mean()), 1)
        if sees.any()
        else 0.0,
    }
    if "targets" in clip:
        t = clip["targets"]
        counts = clip_metrics(
            t["hind"], t["delivered"], sam, t["visible"][:, 0], t["has_bearing"][:, 0]
        )
        record["counts"], record["fractions"] = counts, fractions(counts)
    return record


# ============================================================================================
# The Modal function
# ============================================================================================
def _check_config(sources: list[dict[str, Any]], n_train: int, n_val: int) -> dict[str, Any]:
    """Everything that determines the outputs; hashed into the output directory's key."""
    return {
        "event": EVENT,
        "n_train": n_train,
        "n_val": n_val,
        "n_videos": N_VIDEOS,
        "seed": SEED,
        "sam_repo": SAM_REPO,
        "sam_revision": SAM_REVISION,
        "crosshair_px": list(CROSSHAIR_PX),
        "patch_min_fraction": PATCH_MIN_FRACTION,
        "export_shrink": EXPORT_SHRINK,
        "extract_keys": [s["extract_key"] for s in sources],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def compare(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled comparison per split, over the clips whose targets exist (empty if none)."""
    out = {}
    for split in SPLITS:
        mine = [r for r in records if r["split"] == split and "counts" in r]
        if mine:
            out[split] = {"n_clips": len(mine), **pooled(mine)}
    return out


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],  # SAM 2.1 is not gated; the token only raises Hub rate limits
    gpu=RES.gpu,
    cpu=RES.cpu,
    memory=RES.memory_mb,
    timeout=TIMEOUT_S,
    retries=0,
    scaledown_window=2,
)
def target_check(n_train: int = N_TRAIN, n_val: int = N_VAL) -> dict[str, Any]:
    """Export tokens, run SAM 2, compare; return (and store) ``results.json``'s content."""
    import torch

    from mcgnn.modal_app import _environment

    started = time.time()
    sources = load_sources()
    config = _check_config(sources, n_train, n_val)
    key = runs.cache_key("target_check", config, config["script_sha256"])[:16]
    out = OUT_ROOT / key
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

    # 1. Clips, their raw data and tokens; the token export (CPU only).
    seconds: dict[str, float] = {}
    t0 = time.time()
    clips = select_clips(sources, {"train": n_train, "val": n_val}, SEED)
    load_clip_data(sources, clips)
    seconds["load"] = time.time() - t0
    print(f"loaded {len(clips)} clips in {seconds['load']:.0f}s", flush=True)
    t0 = time.time()
    ticks = {s["ticks"] for s in sources}
    assert len(ticks) == 1, ticks
    sizes = write_exports(out, clips, ticks.pop())
    volume.commit()
    seconds["export"] = time.time() - t0
    print(f"exported tokens {sizes} bytes in {seconds['export']:.0f}s", flush=True)

    # 2. SAM 2 on every clip.
    torch.backends.cuda.matmul.allow_tf32 = False  # stated, not inherited: full fp32
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    t0 = time.time()
    model, processor = load_sam(device)
    records, sam_pixels, sam_scores = [], [], []
    for i, clip in enumerate(clips):
        pixels, scores = sam_track(model, processor, clip["frames"], clip["hit_step"], device)
        sam = np.stack([patch_coverage(p) >= PATCH_MIN_FRACTION for p in pixels])
        records.append(clip_record(clip, sam))
        sam_pixels.append(pixels)
        sam_scores.append(scores)
        print(f"[{i + 1}/{len(clips)}] {json.dumps(records[-1])[:300]}", flush=True)
    seconds["sam"] = time.time() - t0
    t0 = time.time()
    sizes["sam_masks"] = save_npz(
        out / "sam_masks.npz", build_sam_export(clips, sam_pixels, sam_scores)
    )
    volume.commit()

    # 3. Overlay videos of held-out clips.
    val = [i for i, c in enumerate(clips) if c["split"] == "val"]
    videos = []
    for j, reason in choose_video_clips([records[i] for i in val], N_VIDEOS):
        i = val[j]
        name = f"{reason}-{j:02d}-{clips[i]['clip_id'][:60]}.mp4".replace("/", "_")
        write_mp4(out / "videos" / name, render_clip(clips[i], sam_pixels[i]))
        videos.append({"file": f"videos/{name}", "clip_id": clips[i]["clip_id"], "reason": reason})
    seconds["write"] = time.time() - t0

    comparison = compare(records)
    total = time.time() - started
    result = {
        "key": key,
        "out_dir": str(out),
        "config": config,
        "pass": comparison["val"]["pass"] if "val" in comparison else None,
        "comparison": comparison,
        "n_clips": {s: sum(c["split"] == s for c in clips) for s in SPLITS},
        "n_candidates": {s["name"]: s.get("n_candidates", {}) for s in sources},
        "targets_keys": {s["name"]: s["targets_key"] for s in sources},
        "targets_available": {s["name"]: s["targets_dir"] is not None for s in sources},
        "targets_record_summary": {s["name"]: s["targets_summary"] for s in sources},
        "hit_step_mismatches": sum(
            r["hit_step_targets"] is not None and r["hit_step_targets"] != r["hit_step"]
            for r in records
        ),
        "files": {f"{name}": size for name, size in sizes.items()},
        "per_clip": records,
        "videos": videos,
        "environment": _environment(),
        "seconds": {**{k: round(v, 1) for k, v in seconds.items()}, "total": round(total, 1)},
        "resources": {"gpu": RES.gpu, "cpu": RES.cpu, "memory_mb": RES.memory_mb},
        "cost_usd_est": costs.estimate_cost(total, RES.gpu, RES.cpu, RES.memory_mb / 1024),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


# ============================================================================================
# Local entrypoint
# ============================================================================================
def summary_lines(result: dict[str, Any]) -> list[str]:
    """A short, readable summary: the verdict first, then the per-clip table."""
    comparison = result["comparison"]
    if "val" in comparison:
        v = comparison["val"]
        f = v["fractions"]
        verdict = "PASS" if v["pass"] else "FAIL"
        lines = [
            f"E0 target check: {verdict}  held-out hindsight centroid in SAM 2 mask = "
            f"{f['hind_centroid_in_mask']} (threshold {v['pass_threshold']}, "
            f"{v['counts']['sam_steps']} SAM-visible steps, {v['n_clips']} clips)"
        ]
    else:
        lines = ["E0 target check: no stored targets to compare (SAM masks and export written)"]
    for split, v in comparison.items():
        f = v["fractions"]
        lines += [
            f"  {split}: hindsight centroid in mask {f['hind_centroid_in_mask']}, "
            f"delivered {f['delivered_centroid_in_mask']}, present {f['hind_present']}, "
            f"IoU {f['hind_iou']}, visibility agreement {f['visibility_agreement']}",
            f"  {split}: slot 0 visible {f['slot0_visible']}, off-screen with bearing "
            f"{f['slot0_offscreen_bearing']}, unknown {f['slot0_unknown']}; per clip "
            f"{v['per_clip_hind_centroid_in_mask']}",
        ]
    lines += [
        f"  clips {result['n_clips']} (candidates {result['n_candidates']}); "
        f"hit-step mismatches with stored targets: {result['hit_step_mismatches']}",
        "",
        f"  {'clip':<48} {'split':<5} {'hit':>3} {'sam':>4} {'hind':>6} {'deliv':>6} {'iou':>5}",
    ]
    for r in result["per_clip"]:
        fr = r.get("fractions") or {}
        lines.append(
            f"  {r['clip_id'][:48]:<48} {r['split']:<5} {r['hit_step']:>3} "
            f"{r['sam_visible_steps']:>4} {fr.get('hind_centroid_in_mask', '-')!s:>6} "
            f"{fr.get('delivered_centroid_in_mask', '-')!s:>6} {fr.get('hind_iou', '-')!s:>5}"
        )
    lines.append(f"\n  seconds {result['seconds']}  cost ≈ ${result['cost_usd_est']}")
    return lines


def download(remote_dir: str, local_dir: Path) -> list[Path]:
    """Copy the results, exports and videos from the Volume (path relative to its root)."""
    written = []
    for entry in volume.listdir(remote_dir, recursive=True):
        if not entry.path.endswith((".json", ".mp4", ".npz")) or entry.path.endswith(
            "attempts.json"
        ):
            continue
        local = local_dir / Path(entry.path).relative_to(remote_dir)
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
        print(f"  {local} ({local.stat().st_size / 1e6:.1f} MB)", flush=True)
        written.append(local)
    return written


@app.local_entrypoint()
def main(n_train: int = N_TRAIN, n_val: int = N_VAL) -> None:
    """Run the check (or fetch its stored result), print a summary, download the outputs."""
    result = target_check.remote(n_train, n_val)
    print("\n".join(summary_lines(result)))
    remote_dir = str(Path(result["out_dir"]).relative_to(VOLUME_MOUNT))
    local_dir = LOCAL_OUT / result["key"]
    print(f"\ndownloading to {local_dir}/ …")
    files = download(remote_dir, local_dir)
    print(f"downloaded {len(files)} files")
