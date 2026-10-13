"""Checks with known answers for scripts/modal_target_check.py (no Volume, no SAM 2)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from mcgnn.targets.geometry import patch_of_point
from mcgnn.targets.tracker import _dilate, centroid

_SPEC = importlib.util.spec_from_file_location(
    "modal_target_check", Path(__file__).parents[1] / "scripts" / "modal_target_check.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
tc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tc)


def _mask(*patches: int) -> np.ndarray:
    m = np.zeros(576, dtype=bool)
    m[list(patches)] = True
    return m


def _rc(row: int, col: int) -> int:
    return row * 32 + col


def test_unpack_matches_targets_stage_packing():
    masks = np.random.default_rng(0).random((5, 3, 576)) < 0.1
    assert np.array_equal(tc.unpack_patch_masks(np.packbits(masks, axis=-1)), masks)


def test_patch_coverage_counts_pixels_per_token():
    pixels = np.zeros((360, 640), dtype=bool)
    pixels[60:80, 100:120] = True  # exactly token (3, 5)
    pixels[60:70, 120:130] = True  # a quarter of token (3, 6)
    pixels[0:5, 0:5] = True  # 1/16 of token (0, 0)
    cover = tc.patch_coverage(pixels)
    assert cover[_rc(3, 5)] == 1.0
    assert cover[_rc(3, 6)] == 0.25
    assert cover[0] == pytest.approx(1 / 16)
    grid = cover >= tc.PATCH_MIN_FRACTION
    assert set(np.flatnonzero(grid)) == {_rc(3, 5), _rc(3, 6)}


def test_dilation_and_centroid_match_the_tracker():
    rng = np.random.default_rng(1)
    for _ in range(50):
        m = rng.random(576) < rng.uniform(0.005, 0.2)
        if not m.any():
            continue
        t = torch.from_numpy(m)
        assert np.array_equal(tc.dilate_patches(m), _dilate(t).numpy())
        assert tc.centroid_patch(m) == patch_of_point(*centroid(t))


def test_centroid_hits_allow_one_patch_of_slack():
    tracked = np.stack([_mask(_rc(5, 5)), _mask(_rc(5, 5)), _mask(), _mask(_rc(5, 5))])
    reference = np.stack([_mask(_rc(5, 5)), _mask(_rc(6, 6)), _mask(_rc(5, 5)), _mask(_rc(7, 5))])
    assert tc.centroid_hits(tracked, reference).tolist() == [True, True, False, False]


def test_centroid_of_a_ring_lands_in_its_hole():
    ring = _mask(
        *[_rc(r, c) for r in range(4, 9) for c in range(4, 9) if r in (4, 8) or c in (4, 8)]
    )
    reference = _mask(_rc(6, 6))  # only the hole's centre
    assert tc.centroid_hits(ring[None], reference[None]).tolist() == [True]
    far = _mask(_rc(0, 0))
    assert tc.centroid_hits(ring[None], far[None]).tolist() == [False]


def test_clip_metrics_and_pooling_known_answer():
    s = 4
    sam = np.stack([_mask(_rc(5, 5)), _mask(_rc(5, 5)), _mask(_rc(5, 5)), _mask()])
    hind = np.stack([_mask(_rc(5, 5)), _mask(_rc(10, 20)), _mask(), _mask(_rc(1, 1))])
    delivered = np.stack([_mask(_rc(5, 6)), _mask(_rc(5, 5)), _mask(_rc(5, 5)), _mask()])
    visible = delivered.any(1)
    has_bearing = np.array([True, True, True, True])
    counts = tc.clip_metrics(hind, delivered, sam, visible, has_bearing)
    assert counts["steps"] == s
    assert counts["sam_steps"] == 3
    assert counts["hind_centroid_in"] == 1  # step 0 only; step 2 has no target (a miss)
    assert counts["hind_present"] == 2
    assert counts["hind_iou_sum"] == pytest.approx(1.0)
    assert counts["delivered_centroid_in"] == 3
    assert counts["visibility_agree"] == 2  # steps 0, 1
    assert counts["hind_only"] == 1
    assert counts["sam_only"] == 1
    assert counts["both_empty"] == 0
    assert counts["slot0_offscreen_bearing"] == 1
    assert counts["slot0_unknown"] == 0
    f = tc.fractions(counts)
    assert f["hind_centroid_in_mask"] == pytest.approx(1 / 3, abs=1e-4)
    assert f["delivered_centroid_in_mask"] == 1.0

    good = {"counts": {**counts, "sam_steps": 3, "hind_centroid_in": 3}}
    good["fractions"] = tc.fractions(good["counts"])
    bad = {"counts": counts, "fractions": f}
    overall = tc.pooled([good, bad])
    assert overall["counts"]["sam_steps"] == 6
    assert overall["fractions"]["hind_centroid_in_mask"] == pytest.approx(4 / 6, abs=1e-4)
    assert overall["pass"] is False
    assert tc.pooled([good])["pass"] is True


def test_clip_without_sam_steps_has_undefined_fractions():
    empty = np.zeros((3, 576), dtype=bool)
    counts = tc.clip_metrics(empty, empty, empty, empty.any(1), np.zeros(3, dtype=bool))
    f = tc.fractions(counts)
    assert f["hind_centroid_in_mask"] is None
    assert f["visibility_agreement"] == 1.0
    assert tc.pooled([{"counts": counts, "fractions": f}])["pass"] is False


def test_choose_video_clips_worst_then_sample():
    scores = [0.9, 0.2, None, 0.5, 0.1, 1.0]
    per_clip = [{"fractions": {"hind_centroid_in_mask": v}} for v in scores]
    assert tc.choose_video_clips(per_clip, 4) == [
        (4, "worst"),
        (1, "worst"),
        (0, "sample"),
        (2, "sample"),
    ]


def _labels(ids, events, is_val):
    n = len(ids)
    return {
        "clip_ids": np.array(ids),
        "events": np.array(events),
        "is_val": np.array(is_val),
        "starts": np.arange(n) * 23,
        "n_steps": np.full(n, 23),
    }


def test_select_clips_splits_filters_and_fills_from_the_second_source():
    sheep, cow = "kill_entity:sheep", "kill_entity:cow"
    base = {
        "labels": {
            0: _labels(
                ["b3", "b1", "x", "t1"], [sheep, sheep, cow, sheep], [True, True, True, False]
            ),
            1: _labels(["b2", "t2", "t3"], [sheep, sheep, sheep], [True, False, False]),
        }
    }
    added = {"labels": {0: _labels(["a1", "a2", "ta"], [sheep, sheep, sheep], [True, True, False])}}
    picked = tc.select_clips([base, added], {"train": 2, "val": 4}, seed=0)
    train = [c for c in picked if c["split"] == "train"]
    val = [c for c in picked if c["split"] == "val"]
    assert picked == train + val  # train clips first
    assert len(train) == 2
    assert {c["clip_id"] for c in train} <= {"t1", "t2", "t3"}  # base has enough
    assert [c["clip_id"] for c in val[:3]] == ["b1", "b2", "b3"]  # all of base's, sorted
    assert val[3]["clip_id"] in {"a1", "a2"}
    assert val[3]["source"] == 1
    assert val[0]["shard"] == 0
    assert val[0]["start"] == 23
    assert base["n_candidates"] == {"train": 3, "val": 3}
    assert tc.select_clips([base, added], {"train": 2, "val": 4}, seed=0) == picked
    # Each split has its own generator: changing one count leaves the other's clips.
    other = tc.select_clips([base, added], {"train": 2, "val": 1}, seed=0)
    assert [c for c in other if c["split"] == "train"] == train


def test_outline_of_a_square():
    m = np.zeros((10, 10), dtype=bool)
    m[2:8, 2:8] = True
    edge = tc.outline(m, 1)
    assert edge.sum() == 6 * 6 - 4 * 4
    assert not edge[4, 4]
    assert edge[2, 4]


def test_bearing_arrow_directions():
    centre = (640, 360)
    _, right = tc.bearing_arrow(0.0, 30.0, centre, 100)
    _, down = tc.bearing_arrow(30.0, 0.0, centre, 100)
    _, up_left = tc.bearing_arrow(-20.0, -20.0, centre, 100)
    assert right == (740, 360)
    assert down == (640, 460)
    assert up_left[0] < 640
    assert up_left[1] < 360


def test_render_step_draws_each_layer():
    frame = np.full((360, 640, 3), 128, dtype=np.uint8)
    hind = _mask(_rc(9, 16))
    delivered = _mask(_rc(2, 2), _rc(2, 3))
    sam = np.zeros((360, 640), dtype=bool)
    sam[200:260, 400:500] = True
    slot0 = {"visible": True, "has_bearing": True, "bearing": np.zeros(2), "age": 0}
    out = tc.render_step(frame, hind, sam, delivered, slot0, "test", "status", scale=2)
    assert out.shape == (720, 1280, 3)
    assert out.dtype == np.uint8
    assert tuple(out[2 * 200, 2 * 450]) == tc.RED  # SAM outline, top edge
    assert tuple(out[2 * 40, 2 * 45]) == tc.BLUE  # delivered outline, top edge of (2, 2)
    centre = out[2 * 190, 2 * 330]  # inside the hindsight patch (9, 16)
    assert centre[1] > centre[0]
    assert centre[1] > centre[2]
    assert tuple(out[2 * 300, 2 * 100]) == (128, 128, 128)  # untouched

    off = {"visible": False, "has_bearing": True, "bearing": np.array([0.0, 40.0]), "age": 3}
    out2 = tc.render_step(frame, _mask(), sam, _mask(), off, "test", "status", scale=2)
    row = out2[360, 640:780]  # the arrow runs right from the centre
    assert (row == tc.BLUE).all(axis=1).sum() > 50


@pytest.mark.slow
def test_mp4_roundtrip_keeps_step_frames(tmp_path):
    frames = np.stack([np.full((360, 640, 3), i * 20, dtype=np.uint8) for i in range(12)])
    path = tmp_path / "clip.mp4"
    tc.write_mp4(path, frames, fps=20)
    steps = tc.decode_step_frames(path.read_bytes(), ticks=4, n_steps=3)
    assert steps.shape == (3, 360, 640, 3)
    assert np.abs(steps.reshape(3, -1).mean(1) - [0, 80, 160]).max() < 3
    with pytest.raises(ValueError, match="step frames"):
        tc.decode_step_frames(path.read_bytes(), ticks=4, n_steps=4)


def test_summary_lines_lead_with_the_verdict():
    counts = tc.clip_metrics(
        np.stack([_mask(1)]), np.stack([_mask(1)]), np.stack([_mask(1)]),
        np.array([True]), np.array([True]),
    )  # fmt: skip
    base = {"clip_id": "c", "hit_step": 0, "sam_visible_steps": 1}
    compared = {**base, "split": "val", "counts": counts, "fractions": tc.fractions(counts)}
    result = {
        "per_clip": [compared, {**base, "split": "train"}],
        "n_clips": {"train": 1, "val": 1},
        "n_candidates": {},
        "hit_step_mismatches": 0,
        "seconds": {"total": 1.0},
        "cost_usd_est": 0.0,
    }
    result["comparison"] = tc.compare(result["per_clip"])
    lines = tc.summary_lines(result)
    assert lines[0].startswith("E0 target check: PASS")
    assert any(line.split()[:2] == ["c", "train"] for line in lines)  # uncompared clip listed
    result["comparison"] = {}
    assert tc.summary_lines(result)[0].startswith("E0 target check: no stored targets")


# -- The export, end to end on a fake Volume layout ------------------------------------------
STEPS, TICKS, DIM = 4, 4, 8
FRAMES = STEPS * TICKS
ATTACK_FRAME = 9  # the hit step is 9 // 4 = 2


def _clip_files(seed: int) -> tuple[bytes, bytes, np.ndarray, np.ndarray]:
    """A synthetic clip: MP4 bytes whose frame i has brightness 10·i, parquet bytes, arrays."""
    import io

    import pandas as pd

    rng = np.random.default_rng(seed)
    frames = np.stack([np.full((360, 640, 3), 10 * i, dtype=np.uint8) for i in range(FRAMES)])
    buf = io.BytesIO()
    actions = np.zeros((FRAMES, 22), dtype=np.float32)
    actions[:, 0:2] = rng.uniform(-3, 3, (FRAMES, 2))
    actions[ATTACK_FRAME : ATTACK_FRAME + 2, 9] = 1.0  # attack held for two frames
    state = rng.random((FRAMES, 6)).astype(np.float32)
    pd.DataFrame({"action": list(actions), "observation.state": list(state)}).to_parquet(buf)
    return frames, buf.getvalue(), actions, state


def _fake_volume(tmp_path: Path, with_targets: bool) -> list[dict]:
    """One source: 2 extract shards from 2 packs, 3 clips each (1 train, 2 held out)."""
    import json

    from mcgnn.stages.extract import shard_paths
    from mcgnn.stages.pack import pack_paths
    from mcgnn.stages.targets import targets_path

    extract_dir, pack_dir, targets_dir = (tmp_path / n for n in ("extract", "pack", "targets"))
    labels = {}
    for shard in range(2):
        ids = [f"clip-{shard}-{i}" for i in range(3)]
        n = len(ids) * STEPS
        paths = shard_paths(extract_dir, shard)
        paths["features"].parent.mkdir(parents=True, exist_ok=True)
        feats = np.arange(n * 576 * DIM, dtype=np.int64).reshape(n, 576, DIM) % 251 - 125
        np.save(paths["features"], (feats + shard).astype(np.int8))
        np.save(paths["scales"], np.random.default_rng(shard).random((n, 576)).astype(np.float16))
        labels[shard] = _labels(ids, ["kill_entity:sheep"] * 3, [False, True, True])
        labels[shard]["starts"] = np.arange(3) * STEPS
        labels[shard]["n_steps"] = np.full(3, STEPS)
        np.savez(paths["labels"], **labels[shard])

        bin_path = pack_paths(pack_dir, shard)["bin"]
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        entries, blob = [], b""
        for i, clip_id in enumerate(ids):
            frames, parquet, _, _ = _clip_files(10 * shard + i)
            video_path = tmp_path / f"{clip_id}.mp4"
            tc.write_mp4(video_path, frames, fps=20)
            video = video_path.read_bytes()
            entries.append(
                {
                    "row": {"clip_id": clip_id},
                    "parquet": [len(blob), len(parquet)],
                    "video": [len(blob) + len(parquet), len(video)],
                }
            )
            blob += parquet + video
        bin_path.write_bytes(blob)
        pack_paths(pack_dir, shard)["index"].write_text(json.dumps(entries))

        if with_targets:
            masks = np.zeros((n, 576), dtype=bool)
            masks[:, 9 * 32 + 16] = True
            path = targets_path(targets_dir, shard)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path,
                hind_mask=np.packbits(masks, axis=-1),
                mask=np.packbits(np.repeat(masks[:, None], 3, 1), axis=-1),
                visible=np.ones((n, 3), dtype=bool),
                has_bearing=np.ones((n, 3), dtype=bool),
                bearing=np.zeros((n, 3, 2), dtype=np.float32),
                age=np.zeros((n, 3), dtype=np.int16),
                hit_step=np.full(3, 2),
            )
    return [
        {
            "name": "base",
            "extract_dir": extract_dir,
            "pack_dir": pack_dir,
            "targets_dir": targets_dir if with_targets else None,
            "n_shards": 2,
            "n_packs": 2,
            "ticks": TICKS,
            "labels": labels,
        }
    ]


@pytest.mark.slow
@pytest.mark.parametrize("with_targets", [False, True])
def test_export_matches_the_stored_data_and_the_sam_masks(tmp_path, with_targets):
    from mcgnn.stages.extract import shard_paths

    sources = _fake_volume(tmp_path, with_targets)
    clips = tc.select_clips(sources, {"train": 2, "val": 3}, seed=0)
    assert [c["split"] for c in clips] == ["train"] * 2 + ["val"] * 3
    tc.load_clip_data(sources, clips)

    for c in clips:
        stored = np.load(shard_paths(sources[0]["extract_dir"], c["shard"])["features"])
        assert np.array_equal(c["features"], stored[c["start"] : c["start"] + STEPS])
        _, _, actions, state = _clip_files(10 * c["shard"] + int(c["clip_id"][-1]))
        assert np.allclose(c["actions"], actions)
        assert np.allclose(c["state"], state)
        assert np.allclose(c["camera"], actions[:, 0:2].reshape(STEPS, TICKS, 2).sum(1))
        assert c["hit_step"] == ATTACK_FRAME // TICKS
        assert c["frames_small"].shape == (STEPS, 180, 320, 3)
        brightness = c["frames_small"].reshape(STEPS, -1).mean(1)
        assert np.abs(brightness - 10 * TICKS * np.arange(STEPS)).max() < 3  # step s = frame 4s
        assert ("targets" in c) == with_targets
        assert c["hit_step_targets"] == (2 if with_targets else -1)

    out = tmp_path / "out"
    sizes = tc.write_exports(out, clips, TICKS)
    assert set(sizes) == {"train", "val"}
    assert all("features" not in c for c in clips)  # moved into the files
    exports = {s: dict(np.load(out / f"tokens-{s}.npz")) for s in ("train", "val")}

    pixels = []
    for _ in clips:
        p = np.zeros((STEPS, 360, 640), dtype=bool)
        p[:, 170:190, 310:330] = True
        pixels.append(p)
    scores = [np.ones(STEPS, dtype=np.float32) for _ in clips]
    tc.save_npz(out / "sam_masks.npz", tc.build_sam_export(clips, pixels, scores))
    sam = dict(np.load(out / "sam_masks.npz"))

    # Same clips, same order: tokens-train then tokens-val is the SAM file's order.
    ids = np.concatenate([exports["train"]["clip_ids"], exports["val"]["clip_ids"]])
    assert np.array_equal(ids, sam["clip_ids"])
    assert np.array_equal(
        np.concatenate([exports[s]["split"] for s in ("train", "val")]), sam["split"]
    )
    for s in ("train", "val"):
        e = exports[s]
        assert e["features"].dtype == np.int8
        assert e["scales"].dtype == np.float16
        assert e["features"].shape == (len(e["clip_ids"]) * STEPS, 576, DIM)
        assert e["frames"].shape == (len(e["clip_ids"]) * STEPS, 180, 320, 3)
        assert e["actions"].shape == (len(e["clip_ids"]) * FRAMES, 22)
        assert list(e["step_offsets"]) == list(np.arange(len(e["clip_ids"]) + 1) * STEPS)
        for i, (shard, start) in enumerate(zip(e["shard"], e["start"], strict=True)):
            stored = np.load(shard_paths(sources[0]["extract_dir"], shard)["scales"])
            rows = slice(e["step_offsets"][i], e["step_offsets"][i + 1])
            assert np.array_equal(e["scales"][rows], stored[start : start + STEPS])
    assert sam["coverage"].shape == (len(clips) * STEPS, 576)
    assert np.array_equal(
        np.unpackbits(sam["pixels_packed"], axis=-1).astype(bool), np.concatenate(pixels)
    )

    patch = np.stack([tc.patch_coverage(p) >= tc.PATCH_MIN_FRACTION for p in pixels[2]])
    record = tc.clip_record(clips[2], patch)
    assert record["sam_visible_steps"] == STEPS
    assert ("counts" in record) == with_targets
    comparison = tc.compare([tc.clip_record(c, patch) for c in clips])
    if with_targets:
        assert comparison["val"]["pass"] is True  # the hind mask sits inside SAM's
    else:
        assert comparison == {}
    video = tc.render_clip(clips[2], pixels[2])
    assert video.shape == (STEPS, 720, 1280, 3)
