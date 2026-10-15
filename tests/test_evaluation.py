from pathlib import Path

import pytest

from mcgnn.configs.evaluate import EvalConfig
from mcgnn.data.gamewam import TARGET_EVENTS
from mcgnn.evaluation.stats import wilson_interval
from mcgnn.evaluation.tasks import TASKS
from mcgnn.stages.evaluate import _trials


def test_wilson_interval_known_values():
    # Reference values from the closed-form Wilson score interval, z = 1.96.
    low, high = wilson_interval(15, 30)
    assert low == pytest.approx(0.3315, abs=1e-3)
    assert high == pytest.approx(0.6685, abs=1e-3)
    low, high = wilson_interval(0, 30)
    assert low == 0.0
    assert high == pytest.approx(0.1135, abs=1e-3)
    assert wilson_interval(30, 30)[1] == 1.0


def test_wilson_interval_rejects_impossible_counts():
    with pytest.raises(ValueError, match="outside"):
        wilson_interval(31, 30)


def test_task_specs_follow_released_configs():
    craft = TASKS["craft_item:crafting_table"]
    assert craft.max_steps == 400  # rollout-gui.sh
    assert craft.open_inventory  # need_gui: True, need_crafting_table: False
    assert [(i.slot, i.type, i.quantity) for i in craft.init_inventory] == [
        (14, "oak_planks", ">3")
    ]
    sheep = TASKS["kill_entity:sheep"]
    assert sheep.max_steps == 300  # rollout-kill.sh
    assert sheep.init_inventory[0].type == "diamond_sword"
    assert sheep.commands == ()  # no "/time set night": that is zombie-specific
    zombie = TASKS["kill_entity:zombie"]  # E5's held-out mob: config/kill/kill_zombie.yaml
    assert zombie.max_steps == 300
    assert zombie.world_seed == 3001859308298079279
    assert zombie.commands == ("/time set night",)
    assert [(m.name, m.number, m.range_x, m.range_z) for m in zombie.mobs] == [
        ("zombie", 1, (-2, 2), (3, 10))
    ]
    # Every task is a training target, except the held-out mob, which nothing trains on.
    assert all(
        spec.event_key in TARGET_EVENTS
        for key, spec in TASKS.items()
        if key != "kill_entity:zombie"
    )
    assert "kill_entity:zombie" not in TARGET_EVENTS
    assert all(key == spec.event_key for key, spec in TASKS.items())


def test_trial_seeds_are_distinct_and_policy_independent(tmp_path: Path):
    cfg = EvalConfig(trials=5, videos_per_task=2)
    trials = _trials(cfg, tmp_path)
    assert len(trials) == 10
    assert len({t.seed for t in trials}) == 10
    assert trials == _trials(cfg, tmp_path)  # same for every policy evaluated
    assert sum(t.video_path is not None for t in trials) == 4
    assert [t.event_key for t in trials[:2]] == list(cfg.tasks)  # interleaved


def test_trial_seeds_do_not_depend_on_task_order(tmp_path: Path):
    from mcgnn.stages.evaluate import trial_seed

    forward = _trials(
        EvalConfig(tasks=("kill_entity:sheep", "craft_item:crafting_table")), tmp_path
    )
    backward = _trials(
        EvalConfig(tasks=("craft_item:crafting_table", "kill_entity:sheep")), tmp_path
    )
    by_key = {(t.event_key, t.index): t.seed for t in forward}
    assert all(by_key[(t.event_key, t.index)] == t.seed for t in backward)
    assert all(0 <= t.seed < 2**32 for t in forward)  # np.random.seed's range
    assert trial_seed(1, "kill_entity:sheep", 0) != trial_seed(0, "kill_entity:sheep", 0)


@pytest.mark.slow
def test_agent_decodes_each_camera_head():
    """Factorised bins map to the right joint class; flow degrees apply only when the
    button class turns the camera on."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    from dataclasses import replace

    import numpy as np
    import torch

    from mcgnn.actions import VPTActionCodec
    from mcgnn.camera import CameraTables, decode_degrees
    from mcgnn.evaluation.agent import Agent
    from mcgnn.policy import Policy, PolicyConfig

    tables, codec = CameraTables.build(), VPTActionCodec()
    on = int(np.flatnonzero(~tables.camera_off)[0])
    off = int(np.flatnonzero(tables.camera_off)[0])
    base = PolicyConfig(n_tasks=2, tokens_per_step=4, feature_dim=8, d_model=16, heads=2)

    def agent(head: str) -> Agent:
        a = Agent.__new__(Agent)
        a.cfg = replace(base, camera_head=head)
        a.policy = Policy(a.cfg)
        a.codec, a.tables = codec, tables
        a.temperature = a.camera_temperature = 0.0
        return a

    g = torch.Generator()
    logits = torch.full((4, 22), -50.0)
    logits[:, 7] = 50.0  # pitch bin 7
    logits[:, 11 + 2] = 50.0  # yaw bin 2
    actions = agent("factorised")._decode([on] * 4, logits, g)
    expected = codec.policy_to_env(on, int(tables.bins_to_joint[7, 2]))["camera"]
    for a in actions:
        np.testing.assert_allclose(a["camera"], expected)

    flow = agent("flow")
    fixed = torch.tensor([[[0.5, -0.25], [0.1, 0.0], [-1.0, 1.0], [0.3, 0.3]]])
    flow.policy.camera_head.sample = lambda *args, **kwargs: fixed  # pyright: ignore[reportAttributeAccessIssue]
    actions = flow._decode([on, off, on, off], torch.zeros(16), g)
    degrees = decode_degrees(fixed[0]).numpy()
    np.testing.assert_allclose(actions[0]["camera"], degrees[0], rtol=1e-5)
    np.testing.assert_allclose(actions[2]["camera"], degrees[2], rtol=1e-5)
    assert np.allclose(actions[1]["camera"], 0.0)
    assert np.allclose(actions[3]["camera"], 0.0)
    assert {k: v for k, v in actions[1].items() if k != "camera"} == {
        k: v for k, v in codec.policy_to_env(off, tables.null_joint).items() if k != "camera"
    }


@pytest.mark.slow
def test_agent_with_graph_policy_calls_system2_every_period(tmp_path: Path, monkeypatch):
    """A graph-conditioned checkpoint: the pointer is asked every 5 steps per slot, and
    the policy reads the tracked targets in between (features/system2-graph)."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    from dataclasses import asdict

    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.policy import Policy, PolicyConfig

    cfg = PolicyConfig(n_tasks=3, feature_dim=8, d_model=16, heads=2, fusion="graph")
    torch.save(
        {
            "policy": Policy(cfg).state_dict(),
            "config": asdict(cfg),
            "vocab": ["<none>", "craft_item:crafting_table", "kill_entity:sheep"],
            "window_steps": 4,
        },
        tmp_path / "policy.pt",
    )

    class _Encoder:
        def __init__(self, name: str, device: torch.device):
            self.gen = torch.Generator().manual_seed(0)

        def patch_tokens(self, frames: np.ndarray) -> torch.Tensor:
            return torch.randn(len(frames), 576, 8, generator=self.gen)

    class _Pointer:
        def __init__(self):
            self.calls: list[list[str]] = []

        def point(self, frames, event_keys):
            self.calls.append(list(event_keys))
            return [
                ((320.0, 180.0), []) if k.startswith("kill") else (None, [(100.0, 60.0)])
                for k in event_keys
            ]

    monkeypatch.setattr(agent_module, "FrozenEncoder", _Encoder)
    pointer = _Pointer()
    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=pointer
    )
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    agent.start(1, "craft_item:crafting_table", sampling_seed=2)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(7):
        actions = agent.act({0: frame, 1: frame})
        assert len(actions[0]) == len(actions[1]) == 4
    assert pointer.calls == [["kill_entity:sheep", "craft_item:crafting_table"]] * 2  # steps 0, 5
    assert agent.pointer_calls == 4
    sheep, craft = agent.slots[0], agent.slots[1]
    assert len(sheep.target_history) == 4  # trimmed to the context window
    assert craft.target_history[-1]["kind"].tolist() == [2, 0, 0]
    assert sheep.target_history[0]["kind"][0] == 1


@pytest.mark.slow
def test_agent_with_grounded_pointer_seeds_the_sheep_where_qwen_points(tmp_path: Path, monkeypatch):
    """E3's wiring: the agent asks ``GroundedPointer``, which grounds "a sheep"; the
    sheep target is seeded at the returned point, and the policy reads it."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    from dataclasses import asdict

    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.policy import Policy, PolicyConfig
    from mcgnn.system2 import GroundedPointer
    from mcgnn.targets.geometry import patch_of_point

    cfg = PolicyConfig(n_tasks=2, feature_dim=8, d_model=16, heads=2, fusion="graph_full")
    torch.save(
        {
            "policy": Policy(cfg).state_dict(),
            "config": asdict(cfg),
            "vocab": ["<none>", "kill_entity:sheep"],
            "window_steps": 4,
        },
        tmp_path / "policy.pt",
    )

    class _Encoder:
        def __init__(self, name: str, device: torch.device):
            self.gen = torch.Generator().manual_seed(0)

        def patch_tokens(self, frames: np.ndarray) -> torch.Tensor:
            return torch.randn(len(frames), 576, 8, generator=self.gen)

    class _Qwen:  # Pointer.ground's interface: per frame, rounds + 1 points
        def __init__(self):
            self.queries: list[list[str]] = []

        def ground(self, frames, queries, rounds):
            self.queries.append(list(queries))
            return [[(500.0, 100.0)] + [(130.0, 250.0)] * rounds for _ in frames]

    monkeypatch.setattr(agent_module, "FrozenEncoder", _Encoder)
    qwen = _Qwen()
    agent = agent_module.Agent(
        tmp_path / "policy.pt",
        "stub",
        torch.device("cpu"),
        1.0,
        pointer=GroundedPointer(qwen, rounds=2),  # type: ignore[arg-type]
    )
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    actions = agent.act({0: frame})
    assert len(actions[0]) == 4
    assert qwen.queries == [["a sheep"]]
    seen = agent.slots[0].target_history[-1]
    assert seen["kind"][0] == 1  # an entity
    assert seen["visible"][0]
    # Seeded at the narrowed point (the last round), not the first one.
    assert seen["mask"][0][patch_of_point(130.0, 250.0)]
    assert not seen["mask"][0][patch_of_point(500.0, 100.0)]


def _instruction_checkpoint(path: Path, slots: int = 1) -> None:
    from dataclasses import asdict

    import torch

    from mcgnn.policy import Policy, PolicyConfig

    cfg = PolicyConfig(
        n_tasks=2, feature_dim=8, d_model=16, heads=2, fusion="graph_full", instructions=True,
        instruction_skip=slots == 2, instruction_vocab=8 if slots == 2 else 6,
        instruction_slots=slots,
    )  # fmt: skip
    torch.save(
        {
            "policy": Policy(cfg).state_dict(),
            "config": asdict(cfg),
            "vocab": ["<none>", "kill_entity:sheep"],
            "window_steps": 4,
        },
        path,
    )


class _StubEncoder:
    def __init__(self, name, device):
        import torch

        self.gen = torch.Generator().manual_seed(0)

    def patch_tokens(self, frames):
        import torch

        return torch.randn(len(frames), 576, 8, generator=self.gen)


@pytest.mark.slow
def test_agent_qwen_instructions_follow_the_watcher(tmp_path: Path, monkeypatch):
    """The watch call sees the recent frames and its note. A sighting centres the target;
    a fresh exit (seen one tick ago) turns toward it; the same exit claimed again with no
    new sighting is a stale note, dropped and cleared; the sweep keeps turning that way."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.instructions import AHEAD, LEFT
    from mcgnn.system2 import NO_MEMORY, WatchAnswer

    _instruction_checkpoint(tmp_path / "policy.pt")
    monkeypatch.setattr(agent_module, "FrozenEncoder", _StubEncoder)
    seen = WatchAnswer((320.0, 180.0), None, "sheep ahead", True, "", (300.0, 120.0, 340.0, 240.0))
    gone = WatchAnswer(None, "left", "it went out on the left", True, "")

    class _Watcher:
        def __init__(self):
            self.calls = []

        def watch(self, clips, event_keys, memories):
            self.calls.append(([len(c) for c in clips], list(memories)))
            return [seen if len(self.calls) == 1 else gone for _ in clips]

    watcher = _Watcher()
    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=watcher,
        instruction_source="qwen",
    )  # fmt: skip
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(16):  # ticks at steps 0, 5, 10, 15
        agent.act({0: frame})
    state = agent.slots[0]
    assert [n for n, _ in watcher.calls] == [[3]] * 4
    notes = [m[0] for _, m in watcher.calls]
    # Tick 5's exit is fresh, so its note is kept; tick 10's repeats it with no sighting
    # since step 5 at the latest, so it is stale and the note is cleared before tick 15.
    assert notes == [NO_MEMORY, "sheep ahead", "it went out on the left", NO_MEMORY]
    ticks = [i for _, i, _ in state.instruction_log]
    assert ticks[:2] == [AHEAD, LEFT]
    assert state.search.side == "left"  # the sweep started by the fresh exit continues ...
    assert ticks[2:] == [LEFT, LEFT] or state.search.turned >= 360.0  # ... unless done
    assert len(state.step_log) == 16
    assert state.step_log[5]["qwen"]["exit"] == "left"
    assert "qwen" not in state.step_log[6]
    assert set(state.step_log[0]["action"]) == {"camera", "attack", "forward", "inventory"}


@pytest.mark.slow
def test_agent_blank_instructions_and_guidance(tmp_path: Path, monkeypatch):
    """The "none" source gives no instruction in either slot; guidance runs the policy
    twice and is refused for a policy without instructions."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.instructions import NONE
    from mcgnn.system2 import WatchAnswer

    _instruction_checkpoint(tmp_path / "policy.pt", slots=2)
    monkeypatch.setattr(agent_module, "FrozenEncoder", _StubEncoder)

    class _Watcher:
        def watch(self, clips, event_keys, memories):
            return [WatchAnswer((322.0, 182.0), None, "", True, "", (290.0, 100.0, 350.0, 260.0))
                    for _ in clips]  # fmt: skip

    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=_Watcher(),
        instruction_source="none", guidance=3.0,
    )  # fmt: skip
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    for _ in range(6):
        agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    assert set(agent.slots[0].instruction_history) == {(NONE, NONE)}


@pytest.mark.slow
def test_agent_tracker_instructions_and_configuration_checks(tmp_path: Path, monkeypatch):
    pytest.importorskip("minestudio", exc_type=ImportError)
    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.instructions import N_INSTRUCTIONS

    _instruction_checkpoint(tmp_path / "policy.pt")
    monkeypatch.setattr(agent_module, "FrozenEncoder", _StubEncoder)

    class _Pointer:
        def point(self, frames, event_keys):
            return [((600.0, 180.0), []) for _ in frames]  # a sheep far right

    with pytest.raises(ValueError, match="does not fit"):
        agent_module.Agent(
            tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=_Pointer()
        )
    with pytest.raises(ValueError, match="needs a Watcher"):
        agent_module.Agent(
            tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=_Pointer(),
            instruction_source="qwen",
        )  # fmt: skip
    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=_Pointer(),
        instruction_source="tracker",
    )  # fmt: skip
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    for _ in range(3):
        agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    history = agent.slots[0].instruction_history
    assert len(history) == 3
    assert len(set(history)) == 1  # set at step 0, held
    assert 0 <= history[0] < N_INSTRUCTIONS


@pytest.mark.slow
def test_agent_two_slot_instructions_attack_a_close_target(tmp_path: Path, monkeypatch):
    """T3: Qwen sees a tall (close) sheep at the crosshair -> (camera "ahead", "Attack.");
    a short (far) one there -> "Walk forward." (the calibrated rule, CLOSE_HEIGHT_PX)."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.instructions import AHEAD, ATTACK, FORWARD
    from mcgnn.system2 import WatchAnswer

    _instruction_checkpoint(tmp_path / "policy.pt", slots=2)
    monkeypatch.setattr(agent_module, "FrozenEncoder", _StubEncoder)

    class _Watcher:
        height = 140.0

        def watch(self, clips, event_keys, memories):
            box = (300.0, 182.0 - self.height / 2, 344.0, 182.0 + self.height / 2)
            return [WatchAnswer((322.0, 182.0), None, "sheep ahead", True, "", box)
                    for _ in clips]  # fmt: skip

    watcher = _Watcher()

    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=watcher,
        instruction_source="qwen",
    )  # fmt: skip
    agent.start(0, "kill_entity:sheep", sampling_seed=1)

    # A big target at the crosshair: a 4 x 4 block of patches with one distinct token,
    # on a background of small noise (rows 7-10, columns 14-17 of the 18 x 32 grid).
    def tokens(frames):
        t = torch.randn(len(frames), 18, 32, 8, generator=torch.Generator().manual_seed(1)) * 0.05
        t[:, 7:11, 14:18] = torch.tensor([3.0, -2.0, 1.0, 0.5, -1.0, 2.0, 0.0, 1.5])
        return t.reshape(len(frames), 576, 8)

    agent.encoder.patch_tokens = tokens
    agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    state = agent.slots[0]
    assert state.instruction == (AHEAD, ATTACK)
    assert state.instruction_history == [(AHEAD, ATTACK)]
    watcher.height = 60.0  # the same place, but far away
    for _ in range(5):
        agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    assert state.instruction == (AHEAD, FORWARD)


@pytest.mark.slow
def test_watch_note_cannot_lock_in_for_any_arm(tmp_path: Path, monkeypatch):
    """The stale-note rule lives in the watch step, so a policy without instructions (R)
    also gets Qwen's note cleared when it reports an exit with no recent sighting. And a
    Watcher gates the tracker: Qwen's "not in view" clears the tracked target."""
    pytest.importorskip("minestudio", exc_type=ImportError)
    from dataclasses import asdict

    import numpy as np
    import torch

    import mcgnn.evaluation.agent as agent_module
    from mcgnn.policy import Policy, PolicyConfig
    from mcgnn.system2 import NO_MEMORY, WatchAnswer

    cfg = PolicyConfig(n_tasks=2, feature_dim=8, d_model=16, heads=2, fusion="graph_full")
    torch.save(
        {"policy": Policy(cfg).state_dict(), "config": asdict(cfg),
         "vocab": ["<none>", "kill_entity:sheep"], "window_steps": 4},
        tmp_path / "policy.pt",
    )  # fmt: skip
    monkeypatch.setattr(agent_module, "FrozenEncoder", _StubEncoder)

    class _Watcher:
        def __init__(self):
            self.memories = []

        def watch(self, clips, event_keys, memories):
            self.memories.append(list(memories))
            return [WatchAnswer(None, "left", "went out on the left", True, "") for _ in clips]

    watcher = _Watcher()
    agent = agent_module.Agent(
        tmp_path / "policy.pt", "stub", torch.device("cpu"), 1.0, pointer=watcher
    )
    agent.start(0, "kill_entity:sheep", sampling_seed=1)
    targets = agent.slots[0].targets
    feats = torch.nn.functional.normalize(torch.randn(576, 8), dim=-1)
    targets.seed_entity(feats, [5 * 32 + 3])  # the tracker holds something ...
    agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    assert not targets.slots[0].visible  # ... which Qwen's "not in view" clears
    for _ in range(15):  # ticks at steps 5, 10, 15
        agent.act({0: np.zeros((360, 640, 3), dtype=np.uint8)})
    # Never seen, so every exit claim is stale: the note never reaches the next call.
    assert [m[0] for m in watcher.memories] == [NO_MEMORY] * 4


def test_varied_worlds_differ_per_trial_and_match_across_policies(tmp_path: Path):
    """Each trial gets its own world, the same for every policy; the default keeps the
    task's fixed world (the published protocol)."""
    fixed = _trials(EvalConfig(trials=3), tmp_path)
    assert {t.world_seed for t in fixed} == {None}
    varied = _trials(EvalConfig(trials=30, vary_worlds=True), tmp_path)
    seeds = [t.world_seed for t in varied]
    assert len(set(seeds)) == len(seeds)
    assert all(s is not None and 0 <= s < 2**63 for s in seeds)
    assert seeds == [t.world_seed for t in _trials(EvalConfig(trials=30, vary_worlds=True),
                                                    tmp_path)]  # fmt: skip
    assert {t.world_seed for t in varied}.isdisjoint({t.seed for t in varied})


def test_chosen_trials_keep_their_seeds_and_worlds_and_are_recorded(tmp_path: Path):
    """A replay of trial 14 gets exactly the seeds and world trial 14 had in the full run."""
    full = _trials(EvalConfig(trials=30, vary_worlds=True), tmp_path)
    replay = _trials(EvalConfig(trials=30, vary_worlds=True, trial_indices=(14,)), tmp_path)
    assert [t.index for t in replay] == [14] * len(EvalConfig().tasks)
    for t in replay:
        same = next(f for f in full if f.event_key == t.event_key and f.index == 14)
        assert (t.seed, t.world_seed, t.max_steps) == (same.seed, same.world_seed, same.max_steps)
        assert t.video_path is not None
