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


def test_loading_only_some_clips_gives_their_rows(tmp_path: Path):
    from mcgnn.stages.train import _gather, load

    write_shards(tmp_path, n_clips=5, n_shards=2)
    whole = load([(tmp_path, tmp_path)])
    some = load([(tmp_path, tmp_path)], only={whole.clip_ids[1], whole.clip_ids[3]})
    assert some.clip_ids == [whole.clip_ids[1], whole.clip_ids[3]]
    assert some.clip_start.tolist() == [0, 0]  # each the first clip of its shard's copy
    a = _gather(whole, np.array([1, 3]), np.array([2, 0]), 3)
    b = _gather(some, np.array([0, 1]), np.array([2, 0]), 3)
    for k in ("q", "scale", "buttons", "camera", "camera_deg"):
        assert torch.equal(a[k], b[k]), k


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
def test_validation_in_micro_batches_gives_the_same_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Validation runs in training's micro-batches (memory, CUDA index limits); the metrics
    must not depend on it: every call is made both ways and compared."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import mcgnn.stages.train as stage

    feats = tmp_path / "extract"
    write_shards(feats)
    cfg = TrainConfig(epochs=1, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=4)
    original, compared = stage._evaluate, []

    def both(*args):
        whole, parts = original(*args[:9], None), original(*args[:9], 1)
        compared.append((whole, parts))
        return parts

    monkeypatch.setattr(stage, "_evaluate", both)
    (tmp_path / "out").mkdir()
    stage.run(cfg, [(feats, feats)], tmp_path / "out", torch.device("cpu"))
    assert compared
    for whole, parts in compared:
        assert whole.keys() == parts.keys()
        for k, v in whole.items():
            if isinstance(v, float):
                # Equal up to bfloat16's rounding, which depends on the batch's shape: the
                # losses agree to about 1e-5, the aiming cosine over few ticks to about 1e-3.
                assert parts[k] == pytest.approx(v, rel=5e-3, abs=1e-6), k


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


def _graphs(
    tmp_path: Path, clips: list[str], unannotated: str, view: str = "full",
    structure: bool = False,
) -> tuple[Path, Path]:  # fmt: skip
    """A graph table for ``clips`` (ticks 0 and 5 of 8 steps), except ``unannotated``."""
    from mcgnn.graphs.tensors import build
    from mcgnn.graphs.views import is_json
    from mcgnn.text_embedding import DIM as TEXT_DIM

    def row(clip: str, step: int) -> dict:
        return {
            "clip_id": clip, "step": step, "belief_valid": True, "slots": [["A", 230, 339, 20]],
            "belief": {"nodes": [{"id": "n1", "type": "subgoal", "text": f"kill {clip}"},
                                 {"id": "n2", "type": "object", "text": "sheep", "slot": "A"}],
                       "edges": [{"from": "n1", "to": "n2", "type": "targets"},
                                 {"from": "vision", "to": "n2", "type": "shows"}],
                       "problems": []},
            "written": {"nodes": [{"id": "c1", "type": "command", "text": "attack"}],
                        "edges": [{"from": "n1", "to": "c1", "type": "calls_for"}],
                        "problems": []},
        }  # fmt: skip

    table = build([row(c, s) for c in clips if c != unannotated for s in (0, 5)], view, structure)
    table.save(tmp_path / "graphs.npz")
    rng = np.random.default_rng(0)
    if is_json(view):  # one vector per token occurrence (graphs.json_vectors); no texts
        node_vectors = rng.standard_normal((len(table.node_text), TEXT_DIM))
        np.save(tmp_path / "node_vectors.npy", node_vectors.astype(np.float16))
        vectors = np.zeros((0, TEXT_DIM))
    else:
        vectors = rng.standard_normal((len(table.texts), TEXT_DIM))
    np.save(tmp_path / "texts.npy", vectors.astype(np.float16))
    return tmp_path / "graphs.npz", tmp_path / "texts.npy"


# E5's arms on the full graph, and every arm and view of the proposal's experiments
# (mcgnn.proposal.EXPERIMENTS; the JSON views tokenize with the real tokenizer). The
# proposal's fabrics read the CLS token and, experiment 5, the structural encodings.
ARMS_AND_VIEWS = [
    ("qwen_dense", "full"), ("qwen_transformer", "full"), ("qwen_gcn", "full"),
    ("gps_patches", "none"), ("gps_graph", "full"), ("gps_graph", "commands"),
    ("gps_graph", "full_phrases"), ("gps_graph", "phrases"), ("gps_json", "full_json"),
    ("gps_json", "commands_json"), ("gps_structure", "full"), ("gps_structure", "commands"),
    ("tconv_temporal", "full"), ("gps_dual", "beliefs"),
]  # fmt: skip


def _cls(tmp_path: Path, feats: Path) -> Path:
    """Random CLS results for every shard of ``feats`` (``stages.cls_extract``'s format)."""
    out = tmp_path / "cls"
    (out / "shards").mkdir(parents=True)
    rng = np.random.default_rng(1)
    for path in sorted((feats / "shards").glob("*.labels.npz")):
        n = len(np.load(str(path).replace(".labels.npz", ".features.npy"), mmap_mode="r"))
        name = path.name.replace(".labels.npz", "")
        np.save(out / "shards" / f"{name}.cls.npy",
                rng.integers(-127, 128, (n, 1, 32), dtype=np.int8))  # fmt: skip
        np.save(out / "shards" / f"{name}.cls_scales.npy", np.full((n, 1), 0.01, np.float16))
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("arm", "view"), ARMS_AND_VIEWS)
def test_e5_arms_train_on_annotated_clips_only_without_a_task_token(
    tmp_path: Path, arm: str, view: str, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("minestudio", exc_type=ImportError)
    import mcgnn.stages.train as stage
    import mcgnn.text_embedding
    from mcgnn.graphs.assemble import PATCHES
    from mcgnn.qwen_fusion import FABRIC_ARMS, TASK_TEXT_ARMS

    embedded: list[str] = []

    def fake_embed(texts):  # experiment 6's task sentences, without loading the model
        embedded.extend(texts)
        return np.random.default_rng(len(texts)).standard_normal((len(texts), 1024))

    monkeypatch.setattr(mcgnn.text_embedding, "embed", fake_embed)

    feats = tmp_path / "extract"
    write_shards(feats, tokens=PATCHES)  # the real patch grid: Qwen's slot links index it
    held = "kill_entity:zombie"  # held out of training and validation (E5's held-out mob)
    shard = sorted((feats / "shards").glob("*.labels.npz"))[0]
    with np.load(shard) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["events"] = arrays["events"].astype("<U32")
    arrays["events"][1] = held  # one training clip becomes a zombie kill
    np.savez(shard, **arrays)
    data = stage.load([(feats, feats)])
    graphs = _graphs(tmp_path, data.clip_ids, unannotated=data.clip_ids[0], view=view,
                     structure=arm in ("gps_structure", "gps_dual"))  # fmt: skip
    fabric = arm in FABRIC_ARMS
    # Experiment 6 links step t to step t - 5: a window of 8 steps has some such links.
    window = 8 if arm in TASK_TEXT_ARMS else 4
    # And drops half its training ticks' commands (graphs.command_drop), as modal_e5 sets.
    commands = {"command_drop": 0.5} if arm in TASK_TEXT_ARMS else {}
    cfg = TrainConfig(
        epochs=1, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=window, fusion=arm,
        exclude_events=(held,), graph_layers=4, graph_view=view, cls_token=fabric, **commands,
    )  # fmt: skip
    out = tmp_path / "train"
    out.mkdir()
    metrics = stage.run(cfg, [(feats, feats)], out, torch.device("cpu"), graphs=graphs,
                        cls_dirs=[_cls(tmp_path, feats)] if fabric else None)  # fmt: skip
    assert np.isfinite(metrics["best_val_loss"])
    if arm in TASK_TEXT_ARMS:  # each event's task sentence, as Qwen is told it
        from mcgnn.graphs.annotate import task_sentence

        assert sorted(embedded) == sorted({task_sentence(e) for e in data.events})
    else:
        assert embedded == []
    unannotated = {data.clip_ids[0]}
    expected = [
        c for c, e, v in zip(data.clip_ids, data.events, data.is_val, strict=True)
        if not v and e != held and c not in unannotated
    ]  # fmt: skip
    assert metrics["n_train"] == len(expected)
    assert metrics["n_held_out"] == data.events.count(held) == 1
    saved = torch.load(out / "policy.pt")
    assert saved["config"]["fusion"] == arm
    assert saved["config"]["graph_layers"] == 4  # the config's rounds reach the policy
    assert saved["config"]["graph_view"] == view
    assert saved["vocab"] == ["<none>"]  # no task token: the task comes from Qwen's nodes
    with pytest.raises(ValueError, match="exactly for E5"):
        stage.run(
            TrainConfig(epochs=1, window_steps=4, fusion=arm),
            [(feats, feats)], out, torch.device("cpu"),
        )  # fmt: skip
