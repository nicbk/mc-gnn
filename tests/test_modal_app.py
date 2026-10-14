"""Run Modal function bodies locally (``Function.local``) with the Volume stubbed.

The stage dry runs call ``mcgnn.stages.*`` directly, so they never exercise
what the Modal wrappers add: cache-key lookup, attempt tracking and record
writing. A defect there (``_finish`` rejecting the pack stage's dict config)
once surfaced only at the end of a paid run.
"""

from pathlib import Path

import numpy as np
import pytest

from mcgnn import modal_s2, runs  # modal_s2 imported before any test stubs the Volume


class _StubVolume:
    def commit(self) -> None:
        pass

    def reload(self) -> None:
        pass


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import mcgnn.modal_app as m

    monkeypatch.setattr(m, "VOLUME_ROOT", tmp_path)
    monkeypatch.setattr(m, "volume", _StubVolume())
    return m


def _fake_extract(root: Path) -> str:
    """A completed extract result (fake shards plus record) on the fake Volume."""
    from fakes import write_shards

    out = root / "results" / "extract-key"
    write_shards(out)
    runs.write_record(
        out,
        {
            "status": "complete",
            "stage": "extract",
            "upstream": "prep-key",
            "config": {"encoder": "vjepa2_vitl", "ticks_per_step": 4, "n_shards": 2},
        },
    )
    return "extract-key"


@pytest.mark.slow
def test_train_function_writes_record_and_hits_cache(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("minestudio", exc_type=ImportError)
    from mcgnn.configs.train import TrainConfig

    monkeypatch.setattr(app, "TRAIN_DEVICE", "cpu")
    extract_key = _fake_extract(tmp_path)
    cfg = TrainConfig(epochs=1, batch_size=2, micro_batch=1, warmup_steps=1, window_steps=2)
    with pytest.raises(FileNotFoundError, match="camera labels"):
        app.train.local(cfg, (extract_key,))
    labels = tmp_path / "results" / app._labels_key(extract_key)
    labels.mkdir(parents=True)
    runs.write_record(labels, {"status": "complete", "stage": "labels"})
    from fakes import write_shards

    write_shards(tmp_path / "results" / extract_key, labels_dir=labels)  # degrees for the shards
    record = app.train.local(cfg, (extract_key,))
    assert record["status"] == "complete"
    assert record["stage"] == "train"
    assert record["upstream"] == extract_key
    assert record["summary"]["encoder"] == "vjepa2_vitl"
    assert record["attempts"] == 1
    assert (tmp_path / "results" / record["key"] / "policy.pt").exists()
    # A second call is a cache hit: the same stored record, no second attempt.
    assert app.train.local(cfg, (extract_key,))["written_at"] == record["written_at"]
    assert app._gate_train_key  # the gate's key chain is importable


@pytest.mark.slow
def test_pack_and_extract_shard_functions(app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """pack (with its parts) then extract_shard, as gate_offline chains them."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import json
    import subprocess

    from test_extract import _StubEncoder, _write_clip

    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.configs.pack import PackConfig
    from mcgnn.stages import extract

    data_root = tmp_path / "gamewam"
    data_root.mkdir()
    rows = [_write_clip(data_root, f"x-{i:06d}", i) for i in range(4)]
    prep = tmp_path / "results" / "prep-key"
    prep.mkdir(parents=True)
    runs.write_record(prep, {"status": "complete", "stage": "prepare"})
    (prep / "clips.json").write_text(json.dumps(rows))

    class _Local:  # Function.starmap runs remotely; run the parts here instead
        def __init__(self, fn):
            self.fn = fn

        def starmap(self, args):
            return [self.fn.local(*a) for a in args]

    monkeypatch.setattr(app, "pack_part", _Local(app.pack_part))
    record = app.pack.local(PackConfig(n_packs=4), "prep-key")
    assert record["status"] == "complete"
    assert record["upstream"] == "prep-key"
    assert record["summary"]["n_clips"] == 4

    # The shard worker script, run in-process with the stub encoder instead.
    monkeypatch.setattr(extract, "FrozenEncoder", _StubEncoder)
    real_run = subprocess.run

    def fake_run(command, **kwargs):
        if command[-3:-1] != ["-m", "mcgnn.stages.extract"]:
            return real_run(command, **kwargs)
        args = json.loads(Path(command[-1]).read_text())
        args["device"] = "cpu"
        Path(command[-1]).write_text(json.dumps(args))
        monkeypatch.setattr("sys.argv", ["extract", command[-1]])
        extract.main()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = FeatureConfig(n_shards=2)
    shard = app.extract_shard.local(cfg, record["key"], 1)  # packs 1 and 3
    assert shard["n_clips"] == 2
    assert shard["attempts"] == 1
    assert "extract" in shard["resources_used"]
    labels = extract.shard_paths(tmp_path / "results" / app._extract_key(cfg, record["key"]), 1)
    with np.load(labels["labels"]) as z:
        assert z["clip_ids"].tolist() == ["x-000001", "x-000003"]

    # camera_labels on this extract result (one shard written; record it as complete).
    extract_key = app._extract_key(cfg, record["key"])
    runs.write_record(
        tmp_path / "results" / extract_key,
        {"status": "complete", "stage": "extract", "upstream": record["key"],
         "config": {"encoder": "vjepa2_vitl", "ticks_per_step": 4, "n_shards": 2}},
    )  # fmt: skip
    (labels["labels"].parent / "shard-000.labels.npz").unlink(missing_ok=True)
    made = app.camera_labels.local(extract_key)
    assert made["status"] == "complete"
    assert made["upstream"] == extract_key
    degrees = tmp_path / "results" / made["key"] / "shards" / "shard-001.camera_deg.npy"
    assert np.load(degrees).shape[1:] == (4, 2)
    assert app.camera_labels.local(extract_key)["written_at"] == made["written_at"]

    # targets_shard (features/system2-graph) on the same extract shard.
    from mcgnn.configs.targets import TargetConfig

    made_targets = modal_s2.targets_shard.local(TargetConfig(), extract_key, 1)
    assert made_targets["n_clips"] == 2
    assert made_targets["attempts"] == 1
    path = (
        tmp_path / "results" / modal_s2._targets_key(TargetConfig(), extract_key)
        / "shards" / "shard-001.targets.npz"
    )  # fmt: skip
    with np.load(path) as z:
        assert z["kind"].shape == (made_targets["n_steps"], 3)
        assert z["mask"].shape == (made_targets["n_steps"], 3, 72)


class _Recorder:
    """Stands in for a Modal function: records its calls, returns canned results."""

    def __init__(self, result):
        self.calls = []
        self.result = result

    def remote(self, *args):
        self.calls.append(args)
        return self.result(*args)

    def starmap(self, arg_lists):
        return [self.remote(*a) for a in arg_lists]

    def with_options(self, **options):
        self.options = options
        return self


def test_system2_e3_runs_sheep_only_and_completes_a_missing_record(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mcgnn.modal_s2 import e1_config

    keys = {"extracts": ["ex-a", "ex-b"], "targets": ["tg-a", "tg-b"]}
    monkeypatch.setattr(modal_s2, "data_keys", lambda: keys)
    monkeypatch.setattr(modal_s2, "_vol", lambda: _StubVolume())
    ups = (tuple(keys["extracts"]), tuple(keys["targets"]))
    b0 = app.train_key(e1_config("b0", 1.0), *ups)
    arm = app.train_key(e1_config(modal_s2.E3_ARM, 1.0), *ups)
    (tmp_path / "results" / b0).mkdir(parents=True)
    runs.write_record(tmp_path / "results" / b0, {"status": "complete"})
    (tmp_path / "results" / arm / "work").mkdir(parents=True)
    (tmp_path / "results" / arm / "work" / "state.pt").write_bytes(b"")  # trained, no record
    train = _Recorder(lambda cfg, ex, tg: {"key": app.train_key(cfg, ex, tg)})
    evaluate = _Recorder(lambda cfg, key: {"cost_usd_est": 0.1, "key": key})
    monkeypatch.setattr(app, "train", train)
    monkeypatch.setattr(app, "evaluate", evaluate)

    summary = modal_s2.system2_e3.local(trials=3, narrow_rounds=2)

    assert [app.train_key(c, e, t) for c, e, t in train.calls] == [arm]  # only the missing one
    (b0_cfg, b0_key), (arm_cfg, arm_key) = evaluate.calls
    assert (b0_key, arm_key) == (b0, arm)
    assert b0_cfg.tasks == arm_cfg.tasks == ("kill_entity:sheep",)
    assert b0_cfg.system2 is None
    assert arm_cfg.system2 == "Qwen/Qwen3.5-4B"
    assert arm_cfg.system2_prompt == "ground"
    assert arm_cfg.system2_narrow_rounds == 2
    # Only the policy, its targets and the pointer differ between the arms.
    differing = {
        f for f in b0_cfg.__dataclass_fields__ if getattr(b0_cfg, f) != getattr(arm_cfg, f)
    }
    assert differing == {"system2", "system2_narrow_rounds"}
    assert summary["total_cost_usd_est"] == 0.2


def test_system2_e3_refuses_a_policy_that_was_never_trained(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(modal_s2, "data_keys", lambda: {"extracts": ["e"], "targets": ["t"]})
    train = _Recorder(lambda *a: {})
    monkeypatch.setattr(app, "train", train)
    with pytest.raises(FileNotFoundError, match="never trained"):
        modal_s2.system2_e3.local()
    assert train.calls == []


def _e4_setup(app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fake data keys, passing targets, and E1's graph_full as an old-code record."""
    from dataclasses import asdict

    import mcgnn.stages.targets as targets_stage
    from mcgnn.modal_s2 import e1_config

    keys = {"extracts": ["ex-a"], "targets": ["tg-a"]}
    monkeypatch.setattr(modal_s2, "data_keys", lambda: keys)
    monkeypatch.setattr(modal_s2, "_vol", lambda: _StubVolume())
    monkeypatch.setattr(targets_stage, "gate_problems", lambda summary, cap: [])
    (tmp_path / "results" / "tg-a").mkdir(parents=True)
    runs.write_record(tmp_path / "results" / "tg-a", {"status": "complete", "summary": {}})
    old = asdict(e1_config("graph_full", 1.0))
    del old["instructions"], old["instruction_drop"]  # written before those fields existed
    (tmp_path / "results" / "old-graph-full").mkdir()
    runs.write_record(
        tmp_path / "results" / "old-graph-full",
        {"stage": "train", "status": "complete", "config": old,
         "upstream": app._train_upstream(("ex-a",), ("tg-a",))},
    )  # fmt: skip
    return keys


def test_find_trained_falls_back_to_a_matching_record(app, tmp_path, monkeypatch):
    from mcgnn.modal_s2 import e1_config, e4_config, find_trained

    _e4_setup(app, tmp_path, monkeypatch)
    assert find_trained(e1_config("graph_full", 1.0), ("ex-a",), ("tg-a",)) == "old-graph-full"
    assert find_trained(e4_config(), ("ex-a",), ("tg-a",)) is None  # instructions=True differs
    assert find_trained(e1_config("graph", 1.0), ("ex-a",), ("tg-a",)) is None


def test_system2_e4_stages_are_gated(app, tmp_path, monkeypatch):
    import json

    from mcgnn.modal_s2 import G2_FILE, e4_config

    _e4_setup(app, tmp_path, monkeypatch)
    t_key = app.train_key(e4_config(), ("ex-a",), ("tg-a",))

    def fake_train(cfg, ex, tg):
        key = app.train_key(cfg, ex, tg)
        (tmp_path / "results" / key).mkdir(parents=True, exist_ok=True)
        runs.write_record(tmp_path / "results" / key, {"status": "complete", "stage": "train"})
        return {"key": key, "summary": {}, "cost_usd_est": 1.0, "seconds": 600.0}

    train = _Recorder(fake_train)
    evaluate = _Recorder(
        lambda cfg, key: {
            "key": f"ev-{cfg.instruction_source}",
            "cost_usd_est": 0.1,
            "summary": {
                "per_task": {
                    "kill_entity:sheep": {
                        "successes": 1,
                        "trials_scored": 3,
                        "trials_errored": 0,
                        "wilson_95": [0, 1],
                    }
                },
                "system2_calls": 30,
            },
        }
    )
    monkeypatch.setattr(app, "train", train)
    monkeypatch.setattr(app, "evaluate", evaluate)
    monkeypatch.setattr(
        evaluate, "starmap", lambda calls, return_exceptions: [evaluate.remote(*c) for c in calls]
    )

    with pytest.raises(FileNotFoundError, match="has not been trained"):
        modal_s2.system2_e4.local("sanity")
    out = modal_s2.system2_e4.local("train")
    assert (out["R"], out["T"]) == ("old-graph-full", t_key)
    assert train.calls[0][0] == e4_config()
    assert train.options == {"gpu": modal_s2.E4_TRAIN_GPU}
    assert out["gpu"] == "H100"
    with pytest.raises(RuntimeError, match="G2 has not passed"):
        modal_s2.system2_e4.local("sanity")
    (tmp_path / "results" / t_key / G2_FILE).write_text(json.dumps({"pass": {"all": False}}))
    with pytest.raises(RuntimeError, match="G2 has not passed"):
        modal_s2.system2_e4.local("sanity")
    with pytest.raises(RuntimeError, match="G2 has not passed"):
        modal_s2.system2_e4.local("full", 30)
    overridden = modal_s2.system2_e4.local("sanity", 3, "user: G2 steers on average")
    assert overridden["g2_override"] == "user: G2 steers on average"
    assert overridden["g2_pass"] is False
    (tmp_path / "results" / "system2_e4_sanity_latest.json").unlink()
    (tmp_path / "results" / t_key / G2_FILE).write_text(json.dumps({"pass": {"all": True}}))
    with pytest.raises(RuntimeError, match="no clean sanity run"):
        modal_s2.system2_e4.local("full", 30)

    summary = modal_s2.system2_e4.local("sanity", 3)
    cfgs = [c for c, _ in evaluate.calls[-3:]]
    assert [k for _, k in evaluate.calls[-3:]] == ["old-graph-full", t_key, t_key]
    assert [c.instruction_source for c in cfgs] == [None, "tracker", "qwen"]
    for c in cfgs:
        assert c.tasks == ("kill_entity:sheep",)
        assert c.system2_prompt == "watch"
        assert c.trials == 3
        assert {f for f in c.__dataclass_fields__ if getattr(c, f) != getattr(cfgs[0], f)} <= {
            "instruction_source"
        }
    assert [a["arm"] for a in summary["arms"]] == ["R", "T+tracker", "T+qwen"]
    modal_s2.system2_e4.local("full", 30)  # allowed now: a clean sanity run exists
    assert evaluate.calls[-1][0].trials == 30

    # Other arms and a longer tick budget: the full run needs a sanity run of the same.
    with pytest.raises(RuntimeError, match="no clean sanity run"):
        modal_s2.system2_e4.local("full", 30, "", "T+qwen,T+none", 600)
    with pytest.raises(ValueError, match="unknown arms"):
        modal_s2.system2_e4.local("sanity", 3, "", "T+qwen,T+bogus", 600)
    with pytest.raises(RuntimeError, match="G2 has not passed"):  # no G2 at that guidance
        modal_s2.system2_e4.local("sanity", 3, "", "T+qwen", 600, 2.0)
    summary = modal_s2.system2_e4.local("sanity", 3, "", "T+qwen,T+none", 600)
    assert [a["arm"] for a in summary["arms"]] == ["T+qwen", "T+none"]
    cfgs = [c for c, _ in evaluate.calls[-2:]]
    assert [c.instruction_source for c in cfgs] == ["qwen", "none"]
    assert {c.max_steps_override for c in cfgs} == {600}
    assert [k for _, k in evaluate.calls[-2:]] == [t_key, t_key]
    modal_s2.system2_e4.local("full", 30, "", "T+qwen,T+none", 600)
    assert evaluate.calls[-1][0].trials == 30


# --- 30 s windows (mcgnn.stages.windows) ------------------------------------------


def _mounted(ignore) -> set[str]:
    """Container paths Modal would mount for ``mcgnn`` with ``ignore`` (Modal's own listing)."""
    from modal.mount import _Mount

    mount = _Mount._from_local_python_packages("mcgnn", ignore=ignore)
    return {str(remote) for entry in mount.entries for _, remote in entry.get_files_to_upload()}


def test_modal_ships_the_packages_asset_files():
    from modal.file_pattern_matcher import NON_PYTHON_FILES

    import mcgnn.modal_app as m

    assets = "/root/mcgnn/data/vpt_windows/assets/"
    shipped = _mounted(m.package_ignore)
    assert assets + "gamewam_event_keys.json" in shipped
    assert assets + "mouse_cursor_white_16x16.png" in shipped
    assert "/root/mcgnn/stages/windows.py" in shipped
    assert not any("__pycache__" in path or path.endswith(".pyc") for path in shipped)
    # Modal's default (NON_PYTHON_FILES) leaves them out: the reason for package_ignore.
    default = _mounted(NON_PYTHON_FILES)
    assert assets + "gamewam_event_keys.json" not in default
    assert shipped - default == {assets + "gamewam_event_keys.json",
                                 assets + "mouse_cursor_white_16x16.png"}  # fmt: skip


def test_windows_function_writes_record_and_hits_cache(app, tmp_path: Path, monkeypatch):
    import urllib.error

    from test_windows_stage import _cfg, _fake_cutter, _index

    from mcgnn.stages import windows as stage

    sources = _index()
    monkeypatch.setattr(stage, "load_sources", lambda cfg, cache_dir: sources)
    monkeypatch.setattr(stage, "cut_window", _fake_cutter(set(), set(), []))
    record = app.windows.local(_cfg())
    assert record["status"] == "complete"
    assert record["stage"] == "windows"
    assert record["key"] == app.windows_key(_cfg())
    assert record["summary"]["n_windows"] == 50
    assert (tmp_path / "results" / record["key"] / "clips.json").exists()

    def refuse(source, n_frames):
        raise urllib.error.URLError("a cached result must not be cut again")

    monkeypatch.setattr(stage, "cut_window", refuse)
    assert app.windows.local(_cfg())["written_at"] == record["written_at"]
    # The key covers the config and the cutter's data files, not only .py sources.
    assert app.windows_key(_cfg(seed=1)) != record["key"]
    import mcgnn.data.vpt_windows as vpt_windows

    monkeypatch.setattr(vpt_windows, "assets_digest", lambda: "other")
    assert app.windows_key(_cfg()) != record["key"]


def test_window_data_packs_only_windows_that_pass_the_gate(app, monkeypatch):
    from mcgnn.configs.windows import WindowConfig

    passing = {"n_windows": 300, "n_asked": 300, "n_validation": 40, "n_mismatch": 0,
               "n_attempts": 330, "median_length": 600}  # fmt: skip
    windows = _Recorder(lambda cfg: {"key": "w", "summary": passing, "cost_usd_est": 0.2})
    pack = _Recorder(lambda cfg, key: {"key": "p", "cost_usd_est": 0.02})
    extract = _Recorder(lambda cfg, key: {"key": "e", "cost_usd_est": 0.5})
    labels = _Recorder(lambda key: {"key": "l", "cost_usd_est": 0.01})
    for name, fake in (("windows", windows), ("pack", pack), ("extract", extract),
                       ("camera_labels", labels)):  # fmt: skip
        monkeypatch.setattr(app, name, fake)
    summary = app.window_data.local()
    assert windows.calls == [(WindowConfig(),)]
    assert pack.calls == [(app.WINDOW_PACK, "w")]
    assert extract.calls == [(app.WINDOW_FEATURES, "p")]
    assert labels.calls == [("e",)]
    assert summary["total_cost_usd_est"] == pytest.approx(0.73)
    assert app.WINDOW_PACK.n_packs % app.WINDOW_FEATURES.n_shards == 0

    windows.result = lambda cfg: {"key": "w", "summary": {**passing, "n_windows": 100}}
    summary = app.window_data.local()
    assert summary["stopped"] == "before packing"
    assert len(pack.calls) == 1  # not packed again


def test_window_data_keys_follow_the_stages_and_leave_the_base_keys_alone():
    from mcgnn import modal_app
    from mcgnn.configs.windows import WindowConfig

    keys = modal_s2.window_data_keys()
    assert keys["windows"] == modal_app.windows_key(WindowConfig())
    assert keys["packs"] == (modal_app._pack_key(modal_app.WINDOW_PACK, keys["windows"]),)
    assert keys["extracts"] == (
        modal_app._extract_key(modal_app.WINDOW_FEATURES, keys["packs"][0]),
    )
    # The gate's cached extraction is still found by its stored key.
    assert modal_s2.data_keys()["extracts"][0] == modal_app.GATE_DINOV3_EXTRACT_KEY
