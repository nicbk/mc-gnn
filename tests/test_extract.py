import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mcgnn.configs.extract import FeatureConfig
from mcgnn.configs.pack import PackConfig

FRAMES = 16  # per synthetic clip: 4 decision steps at 4 ticks per step
DIM = 8


def _write_clip(root: Path, name: str, seed: int) -> dict:
    """A synthetic GameWAM clip (MP4 + parquet) whose frames encode their index."""
    import av
    import pandas as pd

    rng = np.random.default_rng(seed)
    video = root / f"{name}.mp4"
    with av.open(str(video), "w") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
        for i in range(FRAMES):
            frame = np.full((360, 640, 3), i * 15, dtype=np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    actions = np.zeros((FRAMES, 22), dtype=np.float32)
    actions[:, 2] = rng.integers(0, 2, FRAMES)  # forward
    actions[:, 9] = rng.integers(0, 2, FRAMES)  # attack
    state = np.zeros((FRAMES, 6), dtype=np.float32)
    state[FRAMES // 2 :, 5] = 1  # menu open in the second half
    pd.DataFrame({"action": list(actions), "observation.state": list(state)}).to_parquet(
        root / f"{name}.parquet"
    )
    return {
        "clip_id": name,
        "event_key": "craft_item:crafting_table",
        "is_validation": seed == 1,
        "length": FRAMES,
        "parquet": f"{name}.parquet",
        "video": f"{name}.mp4",
    }


class _StubEncoder:
    """Stands in for FrozenEncoder: token values equal the frame's mean brightness."""

    def __init__(self, name: str, device: torch.device):
        self.calls = 0

    def patch_tokens(self, frames: np.ndarray) -> torch.Tensor:
        level = torch.from_numpy(frames.reshape(len(frames), -1).mean(1)).float()
        return level[:, None, None].expand(len(frames), 576, DIM).clone() + 1.0


@pytest.mark.slow
def test_run_shard_writes_complete_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("minestudio", exc_type=ImportError)
    from mcgnn.actions import VPTActionCodec, gamewam_to_env
    from mcgnn.stages import extract, pack

    monkeypatch.setattr(extract, "FrozenEncoder", _StubEncoder)
    data_root = tmp_path / "vol" / "gamewam"
    data_root.mkdir(parents=True)
    rows = [_write_clip(data_root, f"x-{i:06d}", i) for i in range(3)]
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "clips.json").write_text(json.dumps(rows))
    packed = tmp_path / "pack"
    for k in range(2):  # pack 0: clips 0 and 2; pack 1: clip 1
        pack.run_pack(PackConfig(n_packs=2), tmp_path / "vol", prep, packed, k)
    out = tmp_path / "extract"
    cfg = FeatureConfig(n_shards=1)
    with pytest.raises(ValueError, match="does not divide"):
        extract.run_shard(FeatureConfig(n_shards=3), packed, 2, out, 0, torch.device("cpu"), 2)

    summary = extract.run_shard(cfg, packed, 2, out, 0, torch.device("cpu"), 2)
    assert summary["n_clips"] == 3
    assert summary["n_steps"] == 3 * FRAMES // 4
    paths = extract.shard_paths(out, 0)
    assert all(p.exists() for p in paths.values())
    assert not list((out / "shards").glob("*.partial"))

    feats, scales = np.load(paths["features"]), np.load(paths["scales"])
    assert feats.shape == (12, 576, DIM)
    assert feats.dtype == np.int8
    # The frame starting step s of every clip is frame 4s; its stub token level is mean+1.
    with np.load(paths["labels"]) as z:
        # The shard takes its packs in order: clips 0 and 2, then clip 1 (validation).
        assert z["clip_ids"].tolist() == ["x-000000", "x-000002", "x-000001"]
        assert z["starts"].tolist() == [0, 4, 8]
        assert z["is_val"].tolist() == [False, False, True]
        assert z["gui_open"][:4].tolist() == [0, 0, 1, 1]
        codec = VPTActionCodec()
        import pandas as pd

        actions = np.stack(list(pd.read_parquet(data_root / rows[0]["parquet"])["action"]))
        buttons, _ = codec.env_to_policy(gamewam_to_env(actions))
        np.testing.assert_array_equal(z["buttons"][:4].reshape(-1), buttons)
    levels = feats[:4, 0, 0].astype(np.float32) * scales[:4, 0].astype(np.float32)
    expected = np.array([0, 60, 120, 180], dtype=np.float32) + 1.0  # frames 0, 4, 8, 12
    np.testing.assert_allclose(levels, expected, atol=3.0)  # H.264 and int8 tolerance

    again = extract.run_shard(cfg, packed, 2, out, 0, torch.device("cpu"), 2)
    assert again["cached"] is True


def test_pack_round_trips_raw_bytes(tmp_path: Path):
    from mcgnn.stages import pack

    data_root = tmp_path / "vol" / "gamewam"
    data_root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(5):
        (data_root / f"c{i}.parquet").write_bytes(rng.bytes(10 + i))
        (data_root / f"c{i}.mp4").write_bytes(rng.bytes(100 + 7 * i))
        rows.append({"clip_id": f"c{i}", "parquet": f"c{i}.parquet", "video": f"c{i}.mp4"})
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "clips.json").write_text(json.dumps(rows))
    out = tmp_path / "pack"
    cfg = PackConfig(n_packs=2)

    summaries = [pack.run_pack(cfg, tmp_path / "vol", prep, out, k) for k in range(2)]
    assert [s["n_clips"] for s in summaries] == [3, 2]  # clips 0, 2, 4 | 1, 3
    for k, expected in ((0, [0, 2, 4]), (1, [1, 3])):
        clips = pack.read_pack(out, k)
        assert [row["clip_id"] for row, _, _ in clips] == [f"c{i}" for i in expected]
        for (_, parquet, video), i in zip(clips, expected, strict=True):
            assert parquet == (data_root / f"c{i}.parquet").read_bytes()
            assert video == (data_root / f"c{i}.mp4").read_bytes()
    assert not list((out / "packs").glob("*.partial"))
    assert pack.run_pack(cfg, tmp_path / "vol", prep, out, 0)["cached"] is True


@pytest.mark.slow
def test_camera_labels_match_the_extracted_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Labels stage end to end: degrees aligned row for row; a corrupted class is caught."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import pandas as pd

    from mcgnn.stages import extract, labels, pack

    monkeypatch.setattr(extract, "FrozenEncoder", _StubEncoder)
    data_root = tmp_path / "vol" / "gamewam"
    data_root.mkdir(parents=True)
    rows = [_write_clip(data_root, f"x-{i:06d}", i) for i in range(3)]
    for i, row in enumerate(rows):  # give the clips real camera motion
        table = pd.read_parquet(data_root / row["parquet"])
        actions = np.stack(list(table["action"]))
        actions[:, 0] = np.linspace(-3, 3, FRAMES) * (i + 1)
        actions[:, 1] = np.where(np.arange(FRAMES) % 3 == 0, 12.0, -0.4)
        table["action"] = list(actions)
        table.to_parquet(data_root / row["parquet"])
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "clips.json").write_text(json.dumps(rows))
    packed = tmp_path / "pack"
    for k in range(2):
        pack.run_pack(PackConfig(n_packs=2), tmp_path / "vol", prep, packed, k)
    out = tmp_path / "extract"
    extract.run_shard(FeatureConfig(n_shards=1), packed, 2, out, 0, torch.device("cpu"), 2)

    result = tmp_path / "labels"
    summary = labels.run(out, packed, result)
    assert summary["n_steps"] == 12
    degrees = np.load(result / "shards" / "shard-000.camera_deg.npy")
    assert degrees.shape == (12, 4, 2)
    with np.load(extract.shard_paths(out, 0)["labels"]) as z:
        order = z["clip_ids"].tolist()
    first = np.stack(list(pd.read_parquet(data_root / f"{order[0]}.parquet")["action"]))
    np.testing.assert_allclose(degrees[:4].reshape(-1, 2), first[:, :2])

    path = extract.shard_paths(out, 0)["labels"]
    with np.load(path) as z:
        corrupted = {k: z[k] for k in z.files}
    corrupted["camera"] = corrupted["camera"].copy()
    corrupted["camera"][5, 1] = (corrupted["camera"][5, 1] + 1) % 121
    np.savez(path, **corrupted)
    with pytest.raises(ValueError, match="differ"):
        labels.run(out, packed, tmp_path / "labels2")
