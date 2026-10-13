from pathlib import Path

import numpy as np
import pytest
import torch
from fakes import DIM, STEPS, TICKS, TOKENS, write_shards

from mcgnn.configs.train import TrainConfig


def test_load_and_gather_windows_from_shards(tmp_path: Path):
    from mcgnn.stages.train import _gather, load

    write_shards(tmp_path, n_clips=5, n_shards=2)
    data = load([(tmp_path, tmp_path)])
    assert len(data.events) == 5
    assert data.is_val.tolist() == [
        False,
        False,
        True,
        False,
        False,
    ]  # clips 0,2,4 | 1,3; clip 4 is val
    assert data.clip_shard.tolist() == [0, 0, 0, 1, 1]
    batch = _gather(data, np.array([1, 3]), np.array([2, 0]), 3)
    assert batch["q"].shape == (2, 3, TOKENS, DIM)
    assert batch["q"].dtype == torch.int8
    assert batch["buttons"].shape == (2, 3, TICKS)
    assert batch["camera_deg"].shape == (2, 3, TICKS, 2)
    # clip 1 is the second clip of shard 0: rows STEPS+2 .. STEPS+4
    np.testing.assert_array_equal(batch["q"][0].numpy(), data.features[0][STEPS + 2 : STEPS + 5])
    # global clip 3 is the first clip of shard 1: rows 0 .. 2
    np.testing.assert_array_equal(batch["camera"][1].numpy(), data.camera[1][0:3])


@pytest.mark.slow
def test_resumed_training_matches_uninterrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("minestudio", exc_type=ImportError)
    import mcgnn.stages.train as stage

    feats = tmp_path / "extract"
    write_shards(feats)
    cfg = TrainConfig(epochs=3, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=4)
    cpu = torch.device("cpu")
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    straight.mkdir()
    resumed.mkdir()
    stage.run(cfg, [(feats, feats)], straight, cpu)

    # Simulate a preemption during epoch 1's validation (after epoch 0's checkpoint).
    original, calls = stage._evaluate, {"n": 0}

    def preempt(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("preempted")
        return original(*args, **kwargs)

    monkeypatch.setattr(stage, "_evaluate", preempt)
    with pytest.raises(RuntimeError, match="preempted"):
        stage.run(cfg, [(feats, feats)], resumed, cpu)
    monkeypatch.setattr(stage, "_evaluate", original)
    stage.run(cfg, [(feats, feats)], resumed, cpu)

    a = torch.load(straight / "work" / "state.pt")
    b = torch.load(resumed / "work" / "state.pt")
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]
    for name, weights in a["policy"].items():
        torch.testing.assert_close(weights, b["policy"][name], rtol=0, atol=0)
    saved = torch.load(straight / "policy.pt")
    assert saved["window_steps"] == 4
    assert saved["config"]["tokens_per_step"] == TOKENS


@pytest.mark.slow
@pytest.mark.parametrize("head", ["factorised", "flow"])
def test_training_runs_with_each_camera_head(tmp_path: Path, head: str):
    pytest.importorskip("minestudio", exc_type=ImportError)
    import mcgnn.stages.train as stage

    feats = tmp_path / "extract"
    write_shards(feats)
    cfg = TrainConfig(
        epochs=2, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=4, camera_head=head
    )
    out = tmp_path / "train"
    out.mkdir()
    metrics = stage.run(cfg, [(feats, feats)], out, torch.device("cpu"))
    assert np.isfinite(metrics["best_val_loss"])
    saved = torch.load(out / "policy.pt")
    assert saved["config"]["camera_head"] == head


@pytest.mark.slow
def test_training_reads_several_extract_results(tmp_path: Path):
    pytest.importorskip("minestudio", exc_type=ImportError)
    from mcgnn.stages.train import load

    write_shards(tmp_path / "a", n_clips=4, n_shards=2, labels_dir=tmp_path / "la")
    write_shards(tmp_path / "b", n_clips=3, n_shards=1, labels_dir=tmp_path / "lb")
    data = load([(tmp_path / "a", tmp_path / "la"), (tmp_path / "b", tmp_path / "lb")])
    assert len(data.events) == 7
    assert len(data.features) == len(data.camera_deg) == 3
    assert data.clip_shard.tolist() == [0, 0, 1, 1, 2, 2, 2]
