"""The Colab evaluation runner (``mcgnn.colab``) and what it shares with Modal's evaluation."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict

import pytest

from mcgnn.colab import install, run
from mcgnn.colab.paths import ColabPaths
from mcgnn.colab.system2_server import serve_forever
from mcgnn.configs.evaluate import EvalConfig
from mcgnn.evaluation.worker import TrialResult
from mcgnn.graphs.live import code_fingerprint
from mcgnn.stages import evaluate


def _server(tmp_path, serve):
    """A server on a free port in a thread; returns (address, authkey file, thread)."""
    key, ready = tmp_path / "key", tmp_path / "ready"
    key.write_bytes(b"secret")
    thread = threading.Thread(
        target=serve_forever, args=(None, ("127.0.0.1", 0), b"secret", ready, serve), daemon=True
    )
    thread.start()
    for _ in range(100):
        if ready.exists():
            break
        time.sleep(0.05)
    return ready.read_text(), str(key), thread


def test_the_evaluation_reaches_a_local_qwen_as_it_reaches_modals(tmp_path):
    seen = []

    def serve(engine, data):
        seen.append(data)
        return {"answers": [{"echo": d} for d in data], "code": code_fingerprint()}

    address, key, thread = _server(tmp_path, serve)
    service = evaluate._local_system2(address, key)  # the first, empty call checks the code
    assert service([{"tick": 1}, {"tick": 2}]) == [{"echo": {"tick": 1}}, {"echo": {"tick": 2}}]
    assert seen == [[], [{"tick": 1}, {"tick": 2}]]
    assert service.container_seconds >= 0.0
    service.connection.close()  # the evaluation ends: the server returns
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_a_server_with_other_graph_code_is_refused(tmp_path):
    address, key, _ = _server(tmp_path, lambda e, d: {"answers": [], "code": "other"})
    with pytest.raises(RuntimeError, match="other graph code"):
        evaluate._local_system2(address, key)


def test_a_server_failure_stops_the_evaluation_with_its_traceback(tmp_path):
    def serve(engine, data):
        if data:
            raise ValueError("planted")
        return {"answers": [], "code": code_fingerprint()}

    address, key, _ = _server(tmp_path, serve)
    service = evaluate._local_system2(address, key)
    with pytest.raises(RuntimeError, match="planted"):
        service([{"tick": 1}])


def test_a_resumed_run_keeps_each_finished_trial_once(tmp_path):
    def line(index, success):
        return json.dumps(
            asdict(TrialResult("kill_entity:sheep", index, success, 10, 1.0, "", None))
        )

    (tmp_path / "results.jsonl").write_text("\n".join([line(0, True), line(1, False),
                                                        line(1, False)]) + "\n")  # fmt: skip
    done = evaluate._finished_trials(tmp_path)
    assert sorted((r.index, r.success) for r in done) == [(0, True), (1, False)]
    assert evaluate._finished_trials(tmp_path / "missing") == []


def test_modal_and_colab_hash_the_same_evaluation_inputs():
    cfg = EvalConfig(system2_prompt="graph")
    sim = {"minestudio": "1.1.6", "engine_jar_sha256": "abc"}
    inputs = evaluate.key_inputs(cfg, sim, {"model": "q"}, "g")
    assert inputs == {"config": cfg, "simulator": sim, "system2": {"model": "q"}, "graphs": "g"}
    assert evaluate.key_inputs(EvalConfig(), sim) == {"config": EvalConfig(), "simulator": sim}
    with pytest.raises(ValueError, match="graph table"):
        evaluate.key_inputs(cfg, sim)


def test_the_colab_config_is_e5_evaluates():
    from mcgnn.modal_e5 import SYSTEM2_MODEL, e5_eval_config, e5_graphs_key

    cfg = e5_eval_config("kill_entity:sheep, kill_entity:zombie", 30, 4, 30, 600, True, 0)
    assert cfg == EvalConfig(
        tasks=("kill_entity:sheep", "kill_entity:zombie"), trials=30, workers=4,
        videos_per_task=30, system2=SYSTEM2_MODEL, system2_prompt="graph",
        max_steps_override=600, vary_worlds=True, system2_history_ticks=0,
    )  # fmt: skip
    assert e5_graphs_key("qwen_dense:phrases@4") == "ede6dd585fab039a"
    assert e5_graphs_key("qwen_transformer:commands@4") == "fb5c795a928f7381"
    assert e5_graphs_key("qwen_dense@4") == "d0ad0ece0b1d4f53"


def test_results_are_copied_to_drive_only_when_new_or_changed(tmp_path):
    source, target = tmp_path / "work", tmp_path / "drive"
    (source / "videos").mkdir(parents=True)
    (source / "results.jsonl").write_text("a\n")
    (source / "videos" / "t.mp4").write_bytes(b"x")
    assert run.sync(source, target) == 2
    assert run.sync(source, target) == 0
    (source / "results.jsonl").write_text("a\nb\n")
    assert run.sync(source, target) == 1
    assert (target / "results.jsonl").read_text() == "a\nb\n"


def test_qwen_gets_all_but_the_simulator_sides_memory():
    assert run.qwen_share(40.0) == 0.65
    assert run.qwen_share(80.0) == 0.82
    with pytest.raises(RuntimeError, match="A100 or H100"):
        run.qwen_share(24.0)


def test_the_install_matches_modals_images(tmp_path, capsys):
    from mcgnn.modal_app import SIM_PACKAGES
    from mcgnn.modal_e5 import VLLM_VERSION

    paths = ColabPaths(local=tmp_path / "local")
    steps = dict(install.commands(paths))
    flat = {name: " ".join(cmd) for name, cmd in steps.items()}
    assert "--python 3.10" in flat["sim-venv"]
    assert "--python 3.12" in flat["vllm-venv"]
    assert f"vllm=={VLLM_VERSION}" in flat["vllm"]
    assert all(p in flat["sim-minestudio"] for p in SIM_PACKAGES)
    assert "torch==2.8.0" in flat["sim-pins"]
    assert all(p in flat["apt"] for p in ("openjdk-8-jdk", "xvfb", "ffmpeg"))
    install.install(paths, dry_run=True)  # prints, runs nothing, leaves no markers
    assert "DRY RUN" in capsys.readouterr().out
    assert not (paths.local / "installed").exists()


def test_a_run_writes_modals_record_fields_to_drive_and_is_not_repeated(tmp_path, monkeypatch):
    from mcgnn.run_environment import ENGINE_JAR

    paths = ColabPaths(local=tmp_path / "local", drive=tmp_path / "drive")
    jar = paths.minestudio / ENGINE_JAR
    jar.parent.mkdir(parents=True)
    jar.write_bytes(b"engine")
    calls = []
    monkeypatch.setattr(run, "gpu", lambda: ("NVIDIA A100-SXM4-80GB", 80.0))
    monkeypatch.setattr(
        run.fetch,
        "trained_policy",
        lambda p, k: (tmp_path / "policy.pt", {"encoder": "e", "ticks_per_step": 4}),
    )
    monkeypatch.setattr(run.fetch, "graph_table", lambda p, k: tmp_path / "graphs")
    monkeypatch.setattr(run.fetch, "qwen_weights", lambda p, m: tmp_path / "qwen")

    class Process:
        def terminate(self):
            calls.append("qwen stopped")

        def wait(self, timeout=None):
            return 0

    def start_qwen(p, weights, decoding, share, work):
        calls.append(("qwen", decoding, share))
        return Process(), "127.0.0.1:1", work / "work" / "system2.key"

    def run_script(p, work, seconds):
        call = json.loads((work / "args.json").read_text())
        calls.append(("script", call["resume"], call["system2_address"], call["encoder"]))
        per_task = {"kill_entity:sheep": {"successes": 1, "trials_scored": 2}}
        (work / "summary.json").write_text(json.dumps({"per_task": per_task}))
        return 0

    monkeypatch.setattr(run, "start_qwen", start_qwen)
    monkeypatch.setattr(run, "run_script", run_script)
    monkeypatch.setattr(run, "venv_packages", lambda python, names: {"vllm": "0.30.0"})
    argv = ["--arm", "qwen_dense:phrases@4", "--tasks", "kill_entity:sheep", "--trials", "2",
            "--workers", "2", "--local", str(paths.local), "--drive", str(paths.drive)]  # fmt: skip
    record = run.evaluate(run.parser().parse_args(argv))

    assert calls == [("qwen", "instruct", 0.82), ("script", True, "127.0.0.1:1", "e"),
                     "qwen stopped"]  # fmt: skip
    assert record["status"] == "complete"
    assert record["upstream"] == "df3a4a01b9dfd1b894c9a8e89dda968054773a3178ff284fc3294ea5f28676d8"
    assert record["summary"]["graphs"] == "ede6dd585fab039a"
    assert record["summary"]["system2"]["resources"]["runner"] == "colab"
    assert record["environment"]["system2_packages"] == {"vllm": "0.30.0"}
    on_drive = paths.results / record["key"]
    assert json.loads((on_drive / "record.json").read_text())["key"] == record["key"]
    assert (on_drive / "summary.json").exists()
    # Asked again, the stored record comes back and nothing runs.
    calls.clear()
    again = run.evaluate(run.parser().parse_args(argv))
    assert again["key"] == record["key"]
    assert calls == []
