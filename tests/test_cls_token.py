"""DINOv3's CLS token: extracted aligned to the cache, read as token 0 by training and policy."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mcgnn.features.quantize import quantize

if TYPE_CHECKING:
    from pathlib import Path

D = 8  # the fake encoder's width
TOKENS = 576


class _Model:
    """A stand-in for DINOv3: CLS, 4 registers, then 576 patches, each a function of the frame."""

    def __call__(self, pixel_values):
        n = pixel_values.shape[0]
        mean = pixel_values.mean(dim=(1, 2, 3))  # (n,)
        base = torch.arange(1 + 4 + TOKENS, dtype=torch.float32)[None, :, None]
        hidden = mean[:, None, None] * (1 + base / 100) + torch.arange(D)[None, None, :]
        return SimpleNamespace(last_hidden_state=hidden.expand(n, -1, -1))


def _encoder(*args):
    return SimpleNamespace(
        spec=SimpleNamespace(is_video=False), device=torch.device("cpu"), dtype=torch.float32,
        mean=torch.zeros(1, 3, 1, 1), std=torch.ones(1, 3, 1, 1), model=_Model(),
    )  # fmt: skip


def _frames(clip: int, n: int) -> np.ndarray:
    return np.full((n, 360, 640, 3), 10 * clip + 1, dtype=np.uint8)


def test_cls_and_patches_reads_position_0_and_the_patch_grid():
    from mcgnn.features.cls import cls_and_patches

    cls, patches = cls_and_patches(_encoder(), _frames(1, 2))
    assert cls.shape == (2, D)
    assert patches.shape == (2, TOKENS, D)
    assert not torch.allclose(cls, patches[:, 0])  # the CLS, not the first patch


class _Executor(ThreadPoolExecutor):
    """``ProcessPoolExecutor`` in this process, so the test's fakes reach the decode calls."""

    def __init__(self, workers, mp_context=None, initializer=None):
        super().__init__(max_workers=workers)


def _extract_dir(tmp_path: Path, clips: list[int], steps: list[int]) -> Path:
    """An extraction shard as the extract stage wrote it, from the fake encoder."""
    from mcgnn.features.cls import cls_and_patches

    root = tmp_path / "extract"
    (root / "shards").mkdir(parents=True)
    rows = []
    for c, n in zip(clips, steps, strict=True):
        _, patches = cls_and_patches(_encoder(), _frames(c, n))
        rows.append(quantize(patches)[0].numpy())
    np.save(root / "shards" / "shard-000.features.npy", np.concatenate(rows))
    np.savez(root / "shards" / "shard-000.labels.npz",
             clip_ids=np.array([f"c{c}" for c in clips]), n_steps=np.array(steps))  # fmt: skip
    return root


def _run(tmp_path: Path, monkeypatch, decoded: dict[int, int], extract: Path) -> dict:
    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.stages import cls_extract

    monkeypatch.setattr(cls_extract, "FrozenEncoder", _encoder)
    monkeypatch.setattr(cls_extract, "ProcessPoolExecutor", _Executor)
    monkeypatch.setattr(cls_extract, "_init_decoder", lambda: None)
    clips = list(decoded)
    monkeypatch.setattr(
        cls_extract, "read_pack",
        lambda pack_dir, p: [({"clip_id": f"c{c}"}, b"", str(c).encode()) for c in clips],
    )  # fmt: skip
    monkeypatch.setattr(
        cls_extract, "_decode_clip",
        lambda parquet, video, ticks: {"frames": _frames(int(video), decoded[int(video)])},
    )  # fmt: skip
    return cls_extract.run_shard(
        FeatureConfig(encoder="dinov3_vitl", n_shards=1), tmp_path, 1, extract,
        tmp_path / "cls", 0, torch.device("cpu"), 2,
    )  # fmt: skip


def test_the_cls_is_stored_row_for_row_with_the_cached_steps(tmp_path, monkeypatch):
    from mcgnn.features.cls import cls_and_patches

    extract = _extract_dir(tmp_path, [1, 2], [3, 5])
    summary = _run(tmp_path, monkeypatch, {1: 3, 2: 5}, extract)
    assert summary["n_steps"] == 8
    assert summary["patch_values_equal_share"] == 1.0
    stored = np.load(tmp_path / "cls" / "shards" / "shard-000.cls.npy")
    assert stored.shape == (8, 1, D)
    want = np.concatenate([quantize(cls_and_patches(_encoder(), _frames(c, n))[0][:, None])[0]
                           for c, n in ((1, 3), (2, 5))])  # fmt: skip
    assert (stored == want).all()
    marker = json.loads((tmp_path / "cls" / "shards" / "shard-000.cls.json").read_text())
    assert marker["n_steps"] == 8
    assert _run(tmp_path, monkeypatch, {1: 3, 2: 5}, extract)["cached"] is True


def test_a_shard_that_does_not_match_the_cache_is_never_written(tmp_path, monkeypatch):
    extract = _extract_dir(tmp_path, [1, 2], [3, 5])
    with pytest.raises(RuntimeError, match="differ from the extraction"):
        _run(tmp_path, monkeypatch, {2: 5, 1: 3}, extract)  # another clip order
    features = extract / "shards" / "shard-000.features.npy"
    np.save(features, np.zeros_like(np.load(features)))  # a cache of other frames
    with pytest.raises(RuntimeError, match="match the cache"):
        _run(tmp_path, monkeypatch, {1: 3, 2: 5}, extract)
    assert not (tmp_path / "cls" / "shards" / "shard-000.cls.npy").exists()


def test_a_mismatch_stops_the_shard_before_the_rest_is_encoded(tmp_path, monkeypatch):
    """A paid shard must not run to its end to report a mismatch found in its first batches."""
    from mcgnn.features import cls as cls_module
    from mcgnn.stages import cls_extract

    extract = _extract_dir(tmp_path, [1, 2, 3, 4], [6, 6, 6, 6])
    features = extract / "shards" / "shard-000.features.npy"
    np.save(features, np.zeros_like(np.load(features)))  # a cache of other frames
    monkeypatch.setattr(cls_extract, "GPU_BATCH", 2)  # 12 batches in the shard
    calls = []
    real = cls_module.cls_and_patches
    monkeypatch.setattr(cls_extract, "cls_and_patches", lambda e, f: calls.append(1) or real(e, f))
    with pytest.raises(RuntimeError, match="match the cache"):
        _run(tmp_path, monkeypatch, {1: 6, 2: 6, 3: 6, 4: 6}, extract)
    assert len(calls) == cls_extract.CHECK_BATCHES


def test_training_batches_hold_the_cls_as_token_0(tmp_path):
    from fakes import STEPS, write_shards

    from mcgnn.stages import train

    feats = tmp_path / "extract"
    write_shards(feats, n_clips=4, n_shards=2)
    cls_dir = tmp_path / "cls"
    (cls_dir / "shards").mkdir(parents=True)
    for path in sorted((feats / "shards").glob("*.labels.npz")):
        n = len(np.load(str(path).replace(".labels.npz", ".features.npy"), mmap_mode="r"))
        name = path.name.replace(".labels.npz", "")
        rows = np.arange(n, dtype=np.int8)[:, None, None].repeat(32, axis=2)  # row i holds i
        np.save(cls_dir / "shards" / f"{name}.cls.npy", rows)
        np.save(cls_dir / "shards" / f"{name}.cls_scales.npy", np.ones((n, 1), np.float16))
    data = train.load([(feats, feats)], cls_dirs=[cls_dir])
    batch = train._gather(data, np.array([1]), np.array([2]), width=4)
    assert batch["q"].shape == (1, 4, 1 + 6, 32)  # the fakes' 6 patch tokens, after the CLS
    start = int(data.clip_start[1]) + 2
    assert batch["q"][0, :, 0, 0].tolist() == list(range(start, start + 4))
    assert torch.equal(batch["q"][0, :, 1:], torch.from_numpy(
        np.asarray(data.features[int(data.clip_shard[1])][start : start + 4])))  # fmt: skip
    assert STEPS >= 4


def test_the_policy_reads_the_cls_as_the_base_transformers_first_token():
    from mcgnn.graphs.batch import collate
    from mcgnn.graphs.tensors import build
    from mcgnn.policy import Policy, PolicyConfig
    from mcgnn.qwen_fusion import to_device
    from mcgnn.text_embedding import DIM

    cfg = PolicyConfig(n_tasks=1, feature_dim=8, d_model=16, heads=2, fusion="qwen_dense",
                       cls_token=True)  # fmt: skip
    torch.manual_seed(0)
    policy = Policy(cfg).eval()
    assert not hasattr(policy, "task_embed")  # the CLS takes the task token's place
    graph = to_device(collate(build([]), np.full((1, 3), -1)), torch.zeros((0, DIM)))
    features = torch.randn(1, 3, 1 + 576, 8)  # the CLS, then the 576 patches
    changed = features.clone()
    changed[:, :, 0] += 1.0  # only the CLS
    with torch.no_grad():
        a = policy(features, torch.zeros(1, dtype=torch.long), graph=graph)[0]
        b = policy(changed, torch.zeros(1, dtype=torch.long), graph=graph)[0]
    assert not torch.allclose(a, b)
    with pytest.raises(ValueError, match="Qwen's arms only"):
        Policy(PolicyConfig(**{**asdict(cfg), "fusion": "none"}))
