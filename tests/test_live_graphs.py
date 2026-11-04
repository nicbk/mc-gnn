"""E5 evaluation: System 2 live (``graphs.live``), the agent's graph input and the lockstep.

The real-data check (stored stage-2 answers replayed on their clips, graphs
compared with training's) is ``scripts/check_live_graphs.py``; these tests
pin the same rules on synthetic episodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from mcgnn.graphs import commands as cmd
from mcgnn.graphs.live import (
    CHOOSE,
    LiveEpisode,
    TickInput,
    answer_tick,
    code_fingerprint,
    decode_answers,
    decode_inputs,
    encode_answers,
    encode_inputs,
    serve,
    tick,
)
from mcgnn.graphs.prompts import first_memory, parse_belief, parse_command

if TYPE_CHECKING:
    from pathlib import Path

BELIEF = (
    '{"nodes": [{"id": "n1", "type": "task", "text": "kill sheep"}, '
    '{"id": "n2", "type": "object", "text": "sheep"}], '
    '"edges": [{"from": "n2", "to": "n1", "type": "target_of"}, '
    '{"from": "vision", "to": "n2", "type": "shows"}], "memory": "MEMORY"}'
)
CHOICE = (
    '{"nodes": [{"id": "c1", "type": "command", "text": "attack"}], '
    '"edges": [{"from": "n2", "to": "c1", "type": "guides"}]}'
)


class _Engine:
    """Belief answers valid except at the ticks listed; every choice is "attack"."""

    def __init__(self, invalid_ticks: tuple[int, ...] = ()):
        self.invalid_ticks = invalid_ticks
        self.ticks = 0
        self.memories: list[list[str]] = []
        self.histories: list[list[list[cmd.Command]]] = []
        self.modes: list[str] = []

    def beliefs(self, images, tasks, memories):
        self.memories.append(list(memories))
        text = "not json" if self.ticks in self.invalid_ticks else BELIEF
        self.ticks += 1
        out = []
        for i, frames in enumerate(images):
            h, w = frames[0].shape[:2]
            out.append(parse_belief(text.replace("MEMORY", f"memory {self.ticks}-{i}"), w, h))
        return out

    def commands(self, tasks, beliefs, images, mode, kind=None, records=None, histories=None):
        self.modes.append(mode)
        self.histories.append(histories)
        return [parse_command(CHOICE, b) for b in beliefs]


def _frame(value: int = 0) -> np.ndarray:
    return np.full((360, 640, 3), value, dtype=np.uint8)


def _run(episode: LiveEpisode, engine: _Engine, steps: int) -> None:
    for s in range(steps):
        episode.see(_frame(s), menu=False)
        if episode.due:
            tick(lambda inputs: answer_tick(engine, inputs), [episode])


def test_ticks_chain_memory_and_history_and_ask_the_choose_call():
    engine = _Engine()
    episode = LiveEpisode("e", "Kill a sheep.", period=5)
    _run(episode, engine, 12)  # ticks at steps 0, 5, 10
    assert [r["step"] for r in episode.rows] == [0, 5, 10]
    assert [m[0] for m in engine.memories] == [first_memory("Kill a sheep."), "memory 1-0",
                                               "memory 2-0"]  # fmt: skip
    attack = [cmd.Command("attack")]
    assert engine.histories == [[[]], [[attack]], [[attack, attack]]]
    assert engine.modes == [CHOOSE] * 3
    # The choice is stored where training keeps the footage commands.
    assert episode.rows[0]["written_phrases"] == ["attack"]
    assert episode.rows[1]["frame_steps"] == [1, 3, 5]  # the last second's frames, evenly
    # Each step reads its tick's graph; the window is the last steps.
    assert episode.graph_ticks(16).tolist() == [0] * 5 + [1] * 5 + [2] * 2
    assert episode.graph_ticks(4).tolist() == [1, 1, 2, 2]


def test_history_shows_at_most_three_ticks():
    engine = _Engine()
    episode = LiveEpisode("e", "Kill a sheep.", period=5)
    _run(episode, engine, 26)  # 6 ticks
    assert [len(h[0]) for h in engine.histories] == [0, 1, 2, 3, 3, 3]


def test_an_invalid_belief_keeps_the_memory_and_holds_the_last_graph():
    engine = _Engine(invalid_ticks=(1,))
    episode = LiveEpisode("e", "Kill a sheep.", period=5)
    _run(episode, engine, 12)
    assert [m[0] for m in engine.memories][1:] == ["memory 1-0", "memory 1-0"]
    assert [r["belief_valid"] for r in episode.rows] == [True, False, True]
    assert episode.graph_ticks(16).tolist() == [0] * 10 + [2] * 2


def test_only_the_last_second_of_frames_is_kept():
    episode = LiveEpisode("e", "Kill a sheep.", period=5)
    for s in range(12):
        episode.see(_frame(s), menu=s % 2 == 0)
    assert sorted(episode.frames) == [7, 8, 9, 10, 11]
    assert episode.menus[8] is True


def test_episodes_ticked_together_answer_in_one_batch_each():
    engine = _Engine()
    a, b = LiveEpisode("a", "Kill a sheep.", 5), LiveEpisode("b", "Make a crafting table.", 5)
    for s in range(6):
        for e in (a, b):
            e.see(_frame(s), menu=False)
        due = [e for e in (a, b) if e.due]
        if due:
            tick(lambda inputs: answer_tick(engine, inputs), due)
    assert [len(m) for m in engine.memories] == [2, 2]  # one belief batch of both per tick
    assert engine.memories[1] == ["memory 1-0", "memory 1-1"]  # each keeps its own memory
    assert a.task != b.task
    assert len(a.rows) == len(b.rows) == 2


def test_a_tick_crosses_the_process_boundary_unchanged():
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for _ in range(4)]
    inputs = [TickInput("Kill a sheep.", "m", images, ["A", "B"], [[cmd.Command("attack")], []])]
    back = decode_inputs(encode_inputs(inputs))[0]
    assert all(np.array_equal(x, y) for x, y in zip(back.images, images, strict=True))
    assert (back.task, back.memory, back.lettered, back.history) == (
        "Kill a sheep.", "m", ["A", "B"], [[cmd.Command("attack")], []]
    )  # fmt: skip
    answers = answer_tick(_Engine(), inputs)
    again = decode_answers(encode_answers(answers))
    for (b1, c1), (b2, c2) in zip(answers, again, strict=True):
        assert b1.graph.to_json() == b2.graph.to_json()
        assert (b1.memory, b1.valid, b1.text) == (b2.memory, b2.valid, b2.text)
        assert c1.graph.to_json() == c2.graph.to_json()
        assert c1.valid == c2.valid
    served = serve(_Engine(), encode_inputs(inputs))
    assert served["code"] == code_fingerprint()
    assert len(served["answers"]) == 1
    assert serve(_Engine(), [])["answers"] == []


def test_lockstep_aligns_new_slots_to_ticks():
    from mcgnn.stages.evaluate import _Lockstep

    lock = _Lockstep(period=5)
    assert lock.ready({0: "f"}) == [0]  # nothing stepping: start at once
    for _ in range(2):
        assert lock.ready({0: "f"}) == [0]
    assert lock.ready({1: "f"}) == []  # slot 0 has not sent its frame: wait
    assert lock.ready({0: "f", 1: "f"}) == [0]  # round 3: slot 1 waits for a tick boundary
    assert lock.ready({0: "f", 1: "f"}) == [0]  # round 4
    assert lock.ready({0: "f", 1: "f"}) == [0, 1]  # round 5: a tick for both
    lock.stop(0)
    lock.stop(1)
    assert lock.ready({2: "f"}) == [2]  # nothing stepping again: start at once


@pytest.mark.slow
def test_agent_reads_the_held_graph_as_training_would(tmp_path: Path, monkeypatch):
    """The E5 agent gives the policy, at each step, the graphs training would give a
    window ending at that step: the same table, ticks and text vectors."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    from dataclasses import asdict

    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.evaluation.live_graphs import LiveGraphs
    from mcgnn.graphs.batch import collate
    from mcgnn.graphs.tensors import build, step_ticks
    from mcgnn.policy import Policy, PolicyConfig
    from mcgnn.qwen_fusion import to_device
    from mcgnn.text_embedding import DIM, TextVectors

    cfg = PolicyConfig(n_tasks=1, feature_dim=8, d_model=16, heads=2, fusion="qwen_gcn")
    torch.save({"policy": Policy(cfg).state_dict(), "config": asdict(cfg), "vocab": ["<none>"],
                "window_steps": 4}, tmp_path / "policy.pt")  # fmt: skip

    class _Encoder:
        def __init__(self, name, device):
            self.gen = torch.Generator().manual_seed(0)

        def patch_tokens(self, frames):
            return torch.randn(len(frames), 576, 8, generator=self.gen)

    def embed(texts):
        return np.stack([np.random.default_rng(len(t)).standard_normal(DIM) for t in texts])

    monkeypatch.setattr(agent_module, "FrozenEncoder", _Encoder)
    engine = _Engine()
    vectors = TextVectors(["sheep"], np.ones((1, DIM), dtype=np.float16), embedder=embed)
    live = LiveGraphs(lambda i: answer_tick(engine, i), vectors, 5, torch.device("cpu"))
    agent = agent_module.Agent(tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0,
                               live=live)  # fmt: skip
    seen = []
    forward = agent.policy.forward

    def spy(features, task_ids, *args, graph=None, **kwargs):
        seen.append((features.shape[1], int(task_ids[0]), graph))
        return forward(features, task_ids, *args, graph=graph, **kwargs)

    agent.policy.forward = spy
    agent.start(0, "kill_entity:zombie", sampling_seed=1)  # held out of training: allowed
    for s in range(7):
        agent.act({0: _frame(s)}, {0: False})
    assert agent.pointer_calls == 2  # steps 0 and 5
    assert engine.ticks == 2
    episode = live.episodes[0]
    table = build(episode.rows)
    texts = torch.from_numpy(vectors(table.texts))
    for step, (width, task, graph) in enumerate(seen):
        assert task == 0  # no task token
        expected_ticks = step_ticks(table, episode.episode_id, 7, 5)[: step + 1][-width:]
        expected = to_device(collate(table, expected_ticks[None]), texts)
        for name in ("text", "type", "kind", "graph", "qq_index", "qq_type", "vision_node",
                     "slot_index", "qa_index", "qa_type"):  # fmt: skip
            assert torch.equal(getattr(graph, name), getattr(expected, name)), (step, name)
    assert vectors.embedded == len(table.texts) - 1  # "sheep" came from training's table
    assert agent.slots[0].step_log[6]["qwen"] == {"tick": 5}
    with pytest.raises(ValueError, match="menu state"):
        agent.act({0: _frame()})


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["qwen_gcn", "gps_structure", "tconv_temporal", "gps_dual"])
def test_evaluation_steps_slots_in_lockstep_and_logs_every_tick(tmp_path: Path, monkeypatch, arm):
    """The coordinator end to end with fake workers (no simulator): Qwen's ticks of slots
    that overlap are answered in one batch, every trial's ticks are logged, each tick
    crosses the encode/decode boundary, and the outcomes are counted."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import json
    from dataclasses import asdict

    import torch
    from fakes import serve_fake_trials

    import mcgnn.evaluation.agent as agent_module
    import mcgnn.text_embedding as text_embedding
    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.evaluation import worker
    from mcgnn.graphs.tensors import build
    from mcgnn.policy import Policy, PolicyConfig
    from mcgnn.stages import evaluate

    # E5's arm C; experiment 5's fabric, which reads the CLS token and its structure; and
    # experiment 6's, which reads the CLS with no base transformer, and the task sentence.
    fabric = arm in ("gps_structure", "tconv_temporal", "gps_dual")
    structure = arm in ("gps_structure", "gps_dual")  # experiment 7 reads the RWSE
    cfg = PolicyConfig(n_tasks=1, feature_dim=8, d_model=16, heads=2, fusion=arm,
                       cls_token=fabric)  # fmt: skip
    torch.save({"policy": Policy(cfg).state_dict(), "config": asdict(cfg), "vocab": ["<none>"],
                "window_steps": 4}, tmp_path / "policy.pt")  # fmt: skip

    class _Encoder:
        def __init__(self, name, device):
            pass

        def patch_tokens(self, frames):
            return torch.zeros(len(frames), 576, 8)

    class _Embedder:
        def __call__(self, texts, batch_size=256):
            return np.ones((len(texts), text_embedding.DIM), dtype=np.float32)

    graphs = tmp_path / "graphs"
    graphs.mkdir()
    table = build([], structure=structure)
    if structure:  # PyG's transforms import on first use; not while the slots' timing is measured
        from mcgnn.graphs.structure import encode

        encode(0, np.zeros((0, 2), dtype=np.int64))
    table.save(graphs / "graphs.npz")
    np.save(graphs / "texts.npy", np.zeros((0, text_embedding.DIM), dtype=np.float16))
    monkeypatch.setattr(agent_module, "FrozenEncoder", _Encoder)
    monkeypatch.setattr(agent_module, "cls_and_patches",
                        lambda encoder, frames: (torch.zeros(len(frames), 8),
                                                 torch.zeros(len(frames), 576, 8)))  # fmt: skip
    monkeypatch.setattr(text_embedding, "Embedder", _Embedder)
    monkeypatch.setattr(worker, "serve", serve_fake_trials)
    engine = _Engine()
    batches: list[int] = []
    beliefs = engine.beliefs

    def counted(images, tasks, memories):
        batches.append(len(images))
        return beliefs(images, tasks, memories)

    engine.beliefs = counted
    config = EvalConfig(tasks=("kill_entity:sheep",), trials=4, workers=2, videos_per_task=0,
                        system2="qwen", system2_prompt="graph")  # fmt: skip
    summary = evaluate.run(
        config, tmp_path / "policy.pt", "stub", 4, tmp_path / "out", torch.device("cpu"),
        system2_service=lambda data: serve(engine, data)["answers"], graphs_dir=graphs,
    )  # fmt: skip
    sheep = summary["per_task"]["kill_entity:sheep"]
    assert (sheep["successes"], sheep["trials_scored"]) == (2, 4)  # trials 0 and 2
    logged = [json.loads(line) for line in (tmp_path / "out" / "graphs.jsonl").open()]
    lengths = {r["index"]: 6 + 4 * r["index"] for r in logged}
    for r in logged:  # a tick at steps 0, 5, ... of every trial, none missing
        assert [t["step"] for t in r["ticks"]] == list(range(0, lengths[r["index"]], 5))
    steps = {json.loads(line)["index"]: json.loads(line)["steps"]
             for line in (tmp_path / "out" / "steps.jsonl").open()}  # fmt: skip
    assert {i: len(s) for i, s in steps.items()} == lengths
    n_ticks = sum(len(r["ticks"]) for r in logged)
    assert summary["system2_calls"] == n_ticks == sum(batches)
    # Every step logs each tick's whole action and how sure the policy was of it.
    first = steps[0][0]
    assert len(first["ticks"]) == len(first["policy"]["button_p"]) == 4
    assert all(0 < p <= 1 for p in first["policy"]["button_p"])
    assert set(first["policy"]) >= {"button_class", "button_entropy", "camera_entropy"}
    # The simulator's report goes to world.jsonl, one line per trial, not to results.jsonl.
    world = {json.loads(line)["index"]: json.loads(line)["world"]
             for line in (tmp_path / "out" / "world.jsonl").open()}  # fmt: skip
    assert {i: len(w) for i, w in world.items()} == {i: n + 1 for i, n in lengths.items()}
    outcomes = [json.loads(line) for line in (tmp_path / "out" / "results.jsonl").open()]
    assert all("world" not in r for r in outcomes)
    assert max(batches) == 2  # overlapping slots share batches
    assert len(batches) < n_ticks


def test_the_reach_guidance_is_in_the_choose_call_only():
    """Evaluation-only guidance must not reach the calls that wrote the training graphs."""
    from mcgnn.graphs.prompts import CHOOSE_REACH, belief_text, command_text
    from mcgnn.graphs.schema import Graph

    beliefs = Graph([], [], [])
    assert CHOOSE_REACH in command_text("Kill a sheep.", beliefs, "choose", 4)
    assert CHOOSE_REACH not in command_text("Kill a sheep.", beliefs, "footage", 6, [])
    assert CHOOSE_REACH.strip() not in belief_text("Kill a sheep.", "m", 4)


def test_the_history_ablation_shows_the_choose_call_no_history():
    """history_ticks 0 (the ablation): every choose call gets an empty history, so its
    prompt has no history paragraph; the defaults keep the decided 3 ticks."""
    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.graphs.prompts import HISTORY_TICKS, history_text

    engine = _Engine()
    episode = LiveEpisode("e", "Kill a sheep.", period=5, history_ticks=0)
    _run(episode, engine, 16)  # 4 ticks
    assert engine.histories == [[[]]] * 4
    assert history_text([]) == ""
    assert EvalConfig().system2_history_ticks == HISTORY_TICKS
    assert LiveEpisode("e", "t", 5).history_ticks == HISTORY_TICKS


def test_an_episode_with_no_graph_yet_still_gives_the_policy_an_input():
    """The arm B evaluation crash (2026-10-14): an invalid first belief and an empty choice
    leave the episode's table with no texts; the step must still get a (graph-less) input."""
    import torch

    from mcgnn.evaluation.live_graphs import LiveGraphs
    from mcgnn.text_embedding import DIM, TextVectors

    class _Empty(_Engine):
        def commands(self, tasks, beliefs, images, mode, kind=None, records=None, histories=None):
            return [parse_command("not json", b) for b in beliefs]

    vectors = TextVectors([], np.zeros((0, DIM), dtype=np.float16), embedder=lambda t: None)
    live = LiveGraphs(lambda i: answer_tick(_Empty(invalid_ticks=(0,)), i), vectors, 5,
                      torch.device("cpu"))  # fmt: skip
    live.start(0, "kill_entity:sheep", "e")
    assert live.observe({0: _frame()}, {0: False}) == [0]
    episode = live.episodes[0]
    assert episode.table is not None
    assert episode.table.texts == []
    graph = live.graph(0, 16)
    assert graph.text.shape == (0, DIM)
    assert episode.graph_ticks(16).tolist() == [-1]


def test_experiment_6_reads_the_task_sentence_as_training_embeds_it():
    """The backup task node's text (user, 2026-11-03): each step's graph carries the vector of
    the sentence Qwen is told, from the same ``TextVectors`` training uses
    (``stages.train.add_task_text``); other arms' graphs carry none."""
    import torch

    from mcgnn.evaluation.live_graphs import LiveGraphs
    from mcgnn.graphs.annotate import task_sentence
    from mcgnn.text_embedding import DIM, TextVectors

    sentence = task_sentence("kill_entity:sheep")
    stored = np.full((1, DIM), 0.5, dtype=np.float16)
    # Qwen's node texts are new strings (embedded as ones); the sentence is stored.
    vectors = TextVectors([sentence], stored, embedder=lambda t: np.ones((len(t), DIM)))
    live = LiveGraphs(lambda i: answer_tick(_Engine(), i), vectors, 5, torch.device("cpu"))
    live.start(0, "kill_entity:sheep", "e")
    live.observe({0: _frame()}, {0: False})
    assert live.graph(0, 16).task_text is None
    live.task_text = True
    graph = live.graph(0, 16)
    assert graph.task_text is not None
    assert torch.equal(graph.task_text, torch.full((1, DIM), 0.5))


def test_a_tick_that_cannot_be_stored_is_kept_as_invalid_not_raised(monkeypatch):
    """A defect while storing one tick marks that tick invalid (error kept in its row and
    counted) and the episode goes on, instead of ending every slot's episode."""
    import mcgnn.graphs.live as live_module

    calls = {"n": 0}
    real_build = live_module.build

    def flaky(rows, view="full", structure=False):
        calls["n"] += 1
        if calls["n"] == 2:  # the second tick's first packing
            raise ValueError("planted")
        return real_build(rows, view, structure)

    monkeypatch.setattr(live_module, "build", flaky)
    episode = LiveEpisode("e", "Kill a sheep.", period=5)
    _run(episode, _Engine(), 12)  # ticks at 0, 5, 10
    assert [r["step"] for r in episode.rows] == [0, 5, 10]
    assert episode.errors == 1
    assert "planted" in episode.rows[1]["error"]
    assert [r["belief_valid"] for r in episode.rows] == [True, False, True]
    assert episode.graph_ticks(16).tolist() == [0] * 10 + [2] * 2  # the bad tick holds tick 0


def test_without_qwen_every_tick_holds_an_empty_graph(tmp_path: Path):
    """Experiment 1 (the "none" view): no Qwen call, and the policy reads no Qwen node."""
    from mcgnn.graphs.live import no_qwen
    from mcgnn.graphs.tensors import build

    episode = LiveEpisode("e", "kill a sheep", period=5, view="none")
    for s in range(11):
        episode.see(_frame(s), menu=False)
        if episode.due:
            tick(no_qwen, [episode])
    assert len(episode.rows) == 3  # ticks at steps 0, 5 and 10
    assert all(row["belief_valid"] for row in episode.rows)  # none counted as failed
    assert episode.memory == first_memory("kill a sheep")  # no answer replaced it
    assert len(episode.table.node_text) == 0
    assert (episode.graph_ticks(11) >= 0).all()  # every step holds a (empty) graph
    # Training packs its ticks the same way: no node in the "none" view.
    assert len(build(episode.rows, "none").node_text) == 0


def test_evaluation_needs_qwen_for_every_view_but_none(tmp_path: Path):
    import numpy as np

    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.graphs.tensors import build
    from mcgnn.stages.evaluate import NO_QWEN, _live_graphs, uses_qwen
    from mcgnn.text_embedding import DIM

    assert not uses_qwen(NO_QWEN)
    assert uses_qwen({"model": "Qwen/Qwen3.5-9B"})
    for view, works in (("none", True), ("full", False)):
        table_dir = tmp_path / view
        table_dir.mkdir()
        row = {"clip_id": "a", "step": 0, "belief_valid": True, "slots": [],
               "belief": {"nodes": [{"id": "n1", "type": "task", "text": "kill sheep"}],
                          "edges": [], "problems": []},
               "written": {"nodes": [], "edges": [], "problems": []}}  # fmt: skip
        table = build([row], view)
        table.save(table_dir / "graphs.npz")
        np.save(table_dir / "texts.npy", np.zeros((len(table.texts), DIM), dtype=np.float16))
        cfg = EvalConfig(system2_prompt="graph")
        if works:
            graphs = _live_graphs(cfg, None, table_dir, __import__("torch").device("cpu"))
            assert graphs.view == "none"
        else:
            with pytest.raises(ValueError, match="needs Qwen"):
                _live_graphs(cfg, None, table_dir, __import__("torch").device("cpu"))


def test_a_json_view_episode_reads_each_tokens_vector_over_its_document(
    tmp_path: Path, monkeypatch
):
    """Experiment 4 at evaluation: the live table packs the document's tokens, as training's
    does, and each new tick's tokens get their vectors over that tick's document, row by
    row in the table's node order (graphs.json_vectors)."""
    import numpy as np
    import torch

    import mcgnn.text_embedding as text_embedding
    from mcgnn.configs.evaluate import EvalConfig
    from mcgnn.graphs import tensors
    from mcgnn.stages.evaluate import _live_graphs

    monkeypatch.setattr(tensors, "document_tokens", lambda text: [*text.split(" "), "<eos>"])
    calls: list[int] = []

    class _Embedder:
        """Each token's vector: its position in its document, then the document's length."""

        def token_states(self, documents):
            calls.append(len(documents))
            out = []
            for doc in documents:
                rows = np.zeros((len(doc), text_embedding.DIM), dtype=np.float32)
                rows[:, 0] = np.arange(len(doc))
                rows[:, 1] = len(doc)
                out.append(rows)
            return out

    monkeypatch.setattr(text_embedding, "Embedder", _Embedder)
    episode = LiveEpisode("e", "kill a sheep", period=5, view="full_json")
    _run(episode, _Engine(), 6)
    table = tensors.build(episode.rows, "full_json")
    table.save(tmp_path / "graphs.npz")
    np.save(tmp_path / "texts.npy", np.zeros((0, text_embedding.DIM), dtype=np.float16))
    engine = _Engine()
    graphs = _live_graphs(EvalConfig(system2_prompt="graph"),
                          lambda data: serve(engine, data)["answers"], tmp_path,
                          torch.device("cpu"))  # fmt: skip
    graphs.start(0, "kill_entity:sheep", "e0")
    for s in range(11):  # ticks at steps 0, 5 and 10
        graphs.observe({0: _frame(s)}, {0: False})
    assert calls == [1, 1, 1]  # only the new tick's document, each time
    graph = graphs.graph(0, 4)
    live_table = graphs.episodes[0].table
    held = graphs.episodes[0].graph_ticks(1)[0]  # the last tick (step 10)
    n = int(np.diff(live_table.node_ptr)[held])
    last = graph.text[graph.graph == 3]  # the window's last step reads that tick
    assert torch.equal(last[:, 0], torch.arange(n, dtype=torch.float32))  # in document order
    assert (last[:, 1] == n).all()
    assert words_end_with_summary(live_table, held)


def words_end_with_summary(table, t) -> bool:
    texts = [table.texts[i] for i in table.tick(t)["node_text"]]
    return texts[-1] == "<eos>" and texts[0].startswith('[["')
