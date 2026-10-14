"""E5: the graph schema, label commands, prompts, annotation, and tracking against labels."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mcgnn.graphs import commands as cmd
from mcgnn.graphs import prompts
from mcgnn.graphs.annotate import (
    ClipInput,
    annotate_clips,
    future_frame_steps,
    task_sentence,
    watch_frame_steps,
)
from mcgnn.graphs.schema import Graph, Node

pytest.importorskip("minestudio", exc_type=ImportError)  # the VPT button table


def _class(*keys: str) -> int:
    """The VPT button class holding exactly ``keys`` (no camera)."""
    from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping

    combos = CameraHierarchicalMapping(n_camera_bins=11).BUTTONS_IDX_TO_COMBINATION
    for i in range(len(combos)):
        c = combos[i]
        if isinstance(c, tuple) and set(c) - {"none"} == set(keys):
            return i
    raise KeyError(keys)


INVENTORY = 8640  # VPT's inventory class (its own class, not a tuple)


def _period(buttons_per_tick: int, yaw_per_tick: float = 0.0, pitch_per_tick: float = 0.0):
    buttons = np.full((5, 4), buttons_per_tick, dtype=np.int64)
    camera = np.zeros((5, 4, 2))
    camera[..., 0], camera[..., 1] = pitch_per_tick, yaw_per_tick
    return buttons, camera


# -- hindsight commands --------------------------------------------------------------------------
def test_inventory_class_is_the_inventory_key():
    assert cmd.key_masks()["inventory"][INVENTORY]
    assert cmd.key_masks()["inventory"].sum() == 1


def test_camera_turns_get_directions_and_manners():
    none = _class()
    b, c = _period(none, yaw_per_tick=-4.0)  # 80 deg left over the second
    assert cmd.period_commands(b, c, False) == [cmd.Command("turn camera", ("left",), "fast")]
    b, c = _period(none, yaw_per_tick=1.0)  # 20 deg right: slow
    assert cmd.period_commands(b, c, False) == [cmd.Command("turn camera", ("right",), "slow")]
    b, c = _period(none, yaw_per_tick=2.0, pitch_per_tick=-2.0)  # 40 deg right and up
    assert cmd.period_commands(b, c, False) == [cmd.Command("turn camera", ("right", "up"))]
    b, c = _period(none, yaw_per_tick=0.5)  # 10 deg: not a turn
    assert cmd.period_commands(b, c, False) == []


def test_keys_give_walk_attack_jump_and_menu_commands():
    walk_attack = _class("forward", "attack")
    b, c = _period(walk_attack)
    assert cmd.period_commands(b, c, False) == [
        cmd.Command("walk", ("forward",)), cmd.Command("attack")
    ]  # fmt: skip
    b, c = _period(_class())
    b[2, 1] = _class("jump")  # one tick of jump is a jump
    assert cmd.period_commands(b, c, False) == [cmd.Command("jump")]
    b[0, 0] = INVENTORY
    assert cmd.Command("open inventory") in cmd.period_commands(b, c, False)
    # In a menu the camera moves the cursor, attack clicks, and the key closes it.
    b, c = _period(_class(), yaw_per_tick=-1.0)
    b[1, 0] = _class("attack")
    b[3, 3] = INVENTORY
    assert cmd.period_commands(b, c, True) == [
        cmd.Command("move cursor", ("left",), "slow"), cmd.Command("click"),
        cmd.Command("close inventory"),
    ]  # fmt: skip
    # Attack on fewer than ATTACK_SHARE of the ticks outside a menu is no command.
    b, c = _period(_class())
    b[0, :2] = _class("attack")  # 2 of 20 ticks
    assert cmd.period_commands(b, c, False) == []


def test_clip_commands_use_the_next_period_from_each_tick():
    buttons = np.full((12, 4), _class(), dtype=np.int64)
    camera = np.zeros((12, 4, 2))
    camera[5:10, :, 1] = -4.0  # steps 5-9 turn left 80 deg
    out = cmd.clip_commands(buttons, camera, np.zeros(12, dtype=np.uint8), 5)
    assert out.steps == [0, 5, 10]
    assert out.ticks[0] == []
    assert out.ticks[1] == [cmd.Command("turn camera", ("left",), "fast")]
    assert out.ticks[2] == []  # the last tick covers only steps 10-11


def test_command_graph_round_trips_and_rejects_unknown_words():
    commands = [cmd.Command("turn camera", ("left", "up"), "fast"), cmd.Command("attack")]
    graph = cmd.command_graph(commands)
    assert [n.text for n in graph.nodes] == ["turn camera", "left", "up", "fast", "attack"]
    assert ("c2", "c1", "direction_of") in graph.edges
    back, problems = cmd.parse_command_graph(graph)
    assert back == commands
    assert problems == []
    with pytest.raises(ValueError, match="unknown command head"):
        cmd.Command("fly")


# -- parsing ---------------------------------------------------------------------------------------
def test_parse_belief_keeps_valid_parts_and_lists_problems():
    text = prompts.BELIEF_PREFIX + (
        '{"id": "n1", "type": "subgoal", "text": "kill"}, '
        '{"id": "n2", "type": "object", "text": "sheep", "bbox_2d": [500, 500, 600, 1000]}, '
        '{"id": "n3", "type": "colour", "text": "white"}, '
        '{"id": "n4", "type": "property", "text": "a very long description of it"}, '
        '{"id": "n5", "type": "a type far too long to keep", "text": "x"}], '
        '"edges": [{"from": "n1", "to": "n2", "type": "targets"}, '
        '{"from": "n9", "to": "n2", "type": "targets"}, '
        '{"from": "n4", "to": "n2", "type": "likes"}], '
        '"memory": "Sheep ahead."}'
    )
    answer = prompts.parse_belief(text, 640, 360)
    assert answer.valid
    # Soft schema: "colour" is a custom node type and "likes" a custom edge type, both kept.
    assert [(n.id, n.type) for n in answer.graph.nodes] == [
        ("n1", "subgoal"), ("n2", "object"), ("n3", "colour"), ("n4", "property"),
    ]  # fmt: skip
    assert answer.graph.nodes[1].box == (320.0, 180.0, 384.0, 360.0)
    assert answer.graph.edges == [("n1", "n2", "targets"), ("n4", "n2", "likes")]
    assert len(answer.graph.problems) == 3  # long text, a type too long, an unknown node
    assert answer.memory == "Sheep ahead."


def test_belief_graphs_may_nest_subgoals_and_contain_cycles():
    # A hierarchy of subgoals in order, one done; feedback edges are allowed (not a DAG).
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "task", "text": "wool"},
                  {"id": "n2", "type": "subgoal", "text": "find sheep"},
                  {"id": "n3", "type": "subgoal", "text": "kill"},
                  {"id": "n4", "type": "property", "text": "done"},
                  {"id": "n5", "type": "subgoal", "text": "approach"}],
        "edges": [{"from": "n1", "to": "n2", "type": "has_part"},
                  {"from": "n1", "to": "n3", "type": "has_part"},
                  {"from": "n2", "to": "n3", "type": "then"},
                  {"from": "n3", "to": "n5", "type": "has_part"},
                  {"from": "n5", "to": "n3", "type": "then"},
                  {"from": "n4", "to": "n2", "type": "property_of"},
                  {"from": "n3", "to": "n3", "type": "then"}],
        "memory": "Found a sheep.",
    })  # fmt: skip
    answer = prompts.parse_belief(text, 640, 360)
    assert len(answer.graph.edges) == 6  # the cycle n3 → n5 → n3 is kept
    assert ("n5", "n3", "then") in answer.graph.edges
    assert answer.graph.problems == ["edge n3 -> n3: self-loop"]


def test_custom_types_carry_relations_the_defaults_lack():
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "object", "text": "creeper"},
                  {"id": "n2", "type": "time", "text": "night"},
                  {"id": "n3", "type": "object", "text": "oak planks"},
                  {"id": "n4", "type": "object", "text": "oak log"}],
        "edges": [{"from": "n2", "to": "n1", "type": "spawns"},
                  {"from": "n3", "to": "n4", "type": "needs"},
                  {"from": "n1", "to": "n3", "type": "a relation far too long"}],
        "memory": "Night is coming.",
    })  # fmt: skip
    answer = prompts.parse_belief(text, 640, 360)
    assert [n.type for n in answer.graph.nodes] == ["object", "time", "object", "object"]
    # "needs" between two objects (an ingredient) fits neither way in EDGE_ENDS: kept.
    assert answer.graph.edges == [("n2", "n1", "spawns"), ("n3", "n4", "needs")]
    assert any("not allowed" in p for p in answer.graph.problems)
    stored = answer.graph.to_json()
    assert Graph.from_json(stored).edges == answer.graph.edges


def test_memory_is_cut_to_the_limit():
    long = " ".join(["word"] * (prompts.MEMORY_MAX_WORDS + 10))
    answer = prompts.parse_belief(json.dumps({"nodes": [], "edges": [], "memory": long}), 640, 360)
    assert len(answer.memory.split()) == prompts.MEMORY_MAX_WORDS
    assert any("memory cut" in p for p in answer.graph.problems)


def _beliefs() -> Graph:
    return Graph(
        [Node("n1", "subgoal", "kill"), Node("n2", "object", "sheep")],
        [("n1", "n2", "targets")],
    )


def test_parse_command_enforces_the_vocabulary():
    text = (
        '{"nodes": [{"id": "c1", "type": "command", "text": "turn camera"}, '
        '{"id": "c2", "type": "direction", "text": "left"}, '
        '{"id": "c3", "type": "command", "text": "dance"}], '
        '"edges": [{"from": "c2", "to": "c1", "type": "direction_of"}, '
        '{"from": "n2", "to": "c1", "type": "guides"}, '
        '{"from": "c1", "to": "n1", "type": "calls_for"}]}'
    )
    answer = prompts.parse_command(text, _beliefs())
    assert [n.text for n in answer.graph.nodes] == ["turn camera", "left"]
    # The link written from the command to the subgoal is reversed into the command.
    assert answer.graph.edges == [
        ("c2", "c1", "direction_of"), ("n2", "c1", "guides"), ("n1", "c1", "calls_for"),
    ]  # fmt: skip
    assert any("dance" in p for p in answer.graph.problems)
    assert cmd.parse_command_graph(answer.graph)[0] == [cmd.Command("turn camera", ("left",))]


def test_parse_command_keeps_a_head_and_drops_arguments_it_does_not_take():
    # Stage 1's greedy run wrote "attack forward fast" (2026-10-13): keep "attack".
    text = (
        '{"nodes": [{"id": "c1", "type": "command", "text": "attack"}, '
        '{"id": "c2", "type": "direction", "text": "forward"}, '
        '{"id": "c3", "type": "manner", "text": "fast"}, '
        '{"id": "c4", "type": "command", "text": "walk"}, '
        '{"id": "c5", "type": "direction", "text": "forward"}, '
        '{"id": "c6", "type": "manner", "text": "slow"}], '
        '"edges": [{"from": "c2", "to": "c1", "type": "direction_of"}, '
        '{"from": "c3", "to": "c1", "type": "manner_of"}, '
        '{"from": "c5", "to": "c4", "type": "direction_of"}, '
        '{"from": "c6", "to": "c4", "type": "manner_of"}]}'
    )
    answer = prompts.parse_command(text, _beliefs())
    assert answer.valid
    assert cmd.parse_command_graph(answer.graph)[0] == [
        cmd.Command("attack"),
        cmd.Command("walk", ("forward",)),
    ]
    assert [n.id for n in answer.graph.nodes] == ["c1", "c4", "c5"]  # loose arguments dropped
    assert sum("does not fit" in p for p in answer.graph.problems) == 3
    broken = prompts.parse_command("nonsense", _beliefs())
    assert not broken.valid
    assert broken.graph.nodes == []


def test_parse_command_keeps_only_valid_commands_so_graph_and_measure_agree():
    # The audit's probe (2026-10-13): wrong-type words, three manners, a link from a property.
    beliefs = Graph(
        [
            Node("n1", "subgoal", "kill"),
            Node("n2", "object", "sheep"),
            Node("n3", "property", "close"),
        ]
    )
    text = json.dumps({
        "nodes": [{"id": "c1", "type": "command", "text": "turn camera"},
                  {"id": "c2", "type": "manner", "text": "left"},
                  {"id": "c3", "type": "manner", "text": "slow"},
                  {"id": "c4", "type": "manner", "text": "fast"},
                  {"id": "c5", "type": "command", "text": "right"},
                  {"id": "c6", "type": "direction", "text": "left"}],
        "edges": [{"from": "c2", "to": "c1", "type": "manner_of"},
                  {"from": "c3", "to": "c1", "type": "manner_of"},
                  {"from": "c4", "to": "c1", "type": "manner_of"},
                  {"from": "c6", "to": "c1", "type": "direction_of"},
                  {"from": "n3", "to": "c1", "type": "guides"},
                  {"from": "n2", "to": "c1", "type": "guides"},
                  {"from": "n1", "to": "c1", "type": "calls_for"}],
    })  # fmt: skip
    answer = prompts.parse_command(text, beliefs)
    commands, problems = cmd.parse_command_graph(answer.graph)
    assert commands == [cmd.Command("turn camera", ("left",), "slow")]  # first manner kept
    assert problems == []  # the stored graph spells exactly what the measure reads
    assert [n.id for n in answer.graph.nodes] == ["c1", "c3", "c6"]
    assert ("n3", "c1", "guides") in answer.graph.edges  # soft schema: a link's type word
    assert ("n2", "c1", "guides") in answer.graph.edges
    assert ("n1", "c1", "calls_for") in answer.graph.edges


def test_belief_edges_against_the_flow_are_reversed_and_others_kept():
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": "sheep"},
                  {"id": "n3", "type": "property", "text": "white"}],
        "edges": [{"from": "n1", "to": "n2", "type": "targets"},
                  {"from": "n2", "to": "n3", "type": "property_of"},
                  {"from": "n2", "to": "n1", "type": "targets"},
                  {"from": "n3", "to": "n2", "type": "has_part"}],
        "memory": "m",
    })  # fmt: skip
    answer = prompts.parse_belief(text, 640, 360)
    # object -> property via property_of is reversed; sheep -> kill via targets reversed
    # duplicates the first edge; property has_part object fits neither way: kept (soft).
    assert answer.graph.edges == [
        ("n1", "n2", "targets"), ("n3", "n2", "property_of"), ("n3", "n2", "has_part"),
    ]  # fmt: skip
    assert sum("reversed" in p for p in answer.graph.problems) == 2
    assert sum("repeated" in p for p in answer.graph.problems) == 1


def test_commands_refuse_arguments_their_head_does_not_take():
    cmd.Command("turn camera", ("left", "up"), "fast")
    cmd.Command("walk", ("forward", "left"))
    with pytest.raises(ValueError, match="does not take"):
        cmd.Command("attack", ("forward",))
    with pytest.raises(ValueError, match="does not take a manner"):
        cmd.Command("walk", ("forward",), "fast")
    command = cmd.Command("turn camera", ("right",), "slow")
    assert cmd.Command.from_json(command.to_json()) == command


def test_every_prompt_example_parses_cleanly():
    """The examples in the prompts are what Qwen copies the format from (in each format)."""
    beliefs = Graph([Node("n2", "object", "sheep")])
    for fmt in prompts.ANSWER_FORMATS:
        belief_example = prompts.belief_text("Kill a sheep.", "m", 3, fmt).split("xample:\n")[1]
        answer = prompts.parse_belief(belief_example, 640, 360, fmt)
        assert answer.valid
        assert answer.graph.problems == []
        assert len(answer.graph.nodes) == 4
        assert len(answer.graph.edges) == 5  # three among its nodes, and the two routing edges
        assert ("vision", "n3", "shows") in answer.graph.edges
        assert ("n4", "action", "informs") in answer.graph.edges
        assert "bbox_2d" not in prompts.belief_text("Kill a sheep.", "m", 3, fmt)  # no boxes
        text = prompts.command_text("Kill a sheep.", beliefs, "footage", 6, answer_format=fmt)
        example = prompts.parse_command(text.split("xample:\n")[-1], beliefs, fmt)
        assert example.graph.problems == []
        assert cmd.parse_command_graph(example.graph)[0] == [cmd.Command("turn camera", ("right",))]


def test_prompts_render_with_their_inputs():
    text = prompts.belief_text("Kill a sheep.", "nothing yet", 3)
    assert "Kill a sheep." in text
    assert "consecutive first-person screenshots" in text
    assert "close-up" in text
    assert "{" not in text.split("for example:")[0].replace('{"', "").replace("{x", "")
    messages = prompts.belief_messages("Kill a sheep.", "nothing yet", 3)
    assert [c["type"] for c in messages[0]["content"]] == ["image", "image", "image", "text"]
    footage = prompts.command_text("Kill a sheep.", _beliefs(), "footage", 3)
    choose = prompts.command_text("Kill a sheep.", _beliefs(), "choose", 3)
    for text in (footage, choose):
        assert (
            '- "turn camera": direction "left", "right", "up", "down"; manner "slow", "fast"'
            in text
        )
        assert '- "walk": direction "forward", "back", "left", "right"\n' in text
        world = text.split("no arguments, in the world:")[1].split("\n")[0]
        menu = text.split("no arguments, in a menu:")[1].split("\n")[0]
        assert '"attack" (hit or mine' in world  # stage 1: Qwen chose "right click" to mine
        assert '"right click"' in menu
        assert '"right click"' not in world
        assert "A turn may take two directions" in text
    assert "what you did over the next second" in footage
    assert "give every action you will take, as the game would record it" in choose
    # The two modes differ only in what the frames show and what is asked.
    for mode, other in (("footage", footage), ("choose", choose)):
        for sentence in prompts.COMMAND_MODES[mode]:
            other = other.replace(sentence, "")
        if mode == "footage":
            footage_rest = other
        else:
            assert other == footage_rest
    messages = prompts.command_messages("Kill a sheep.", _beliefs(), "footage", 3)
    assert [c["type"] for c in messages[0]["content"]] == ["image", "image", "image", "text"]


# -- causal annotation -------------------------------------------------------------------------
def test_future_frame_steps_cover_now_and_the_next_second():
    assert future_frame_steps(0, 5, 24) == [0, 1, 2, 3, 4, 5]  # every step's frame (default 6)
    assert future_frame_steps(0, 5, 24, 3) == [0, 2, 5]
    assert future_frame_steps(20, 5, 24) == [20, 21, 22, 23]  # cut at the clip's end, no repeats
    for step in range(0, 24, 5):
        steps = future_frame_steps(step, 5, 24)
        assert steps[0] == step
        assert max(steps) <= min(step + 5, 23)


def test_watch_frame_steps_match_the_agent_and_never_look_ahead():
    assert watch_frame_steps(0, 5) == [0, 0, 0]
    assert watch_frame_steps(5, 5) == [1, 3, 5]
    assert watch_frame_steps(20, 5) == [16, 18, 20]
    for step in range(40):
        assert max(watch_frame_steps(step, 5)) == step


class _FakeEngine:
    """Echoes its inputs: the belief graph names the frames seen; memory counts calls."""

    def __init__(self):
        self.memories: list[list[str]] = []
        self.command_calls: list[tuple[str, list[list[int]]]] = []  # mode, frames per clip

    def beliefs(self, images, tasks, memories):
        self.memories.append(list(memories))
        out = []
        for frames, memory in zip(images, memories, strict=True):
            seen = int(frames[-1][0, 0, 0])  # each fake frame carries its step
            n = int(memory.split()[-1]) if memory.startswith("calls") else 0
            text = json.dumps({
                "nodes": [{"id": "n1", "type": "event", "text": f"saw {seen}"},
                          {"id": "n2", "type": "subgoal", "text": "kill"}],
                "edges": [], "memory": f"calls {n + 1}",
            })  # fmt: skip
            out.append(prompts.parse_belief(text, 4, 4))
        return out

    def commands(self, tasks, beliefs, images, mode, kind=None, records=None, histories=None):
        self.command_calls.append((mode, [[int(f[0, 0, 0]) for f in fs] for fs in images]))
        self.records = [*getattr(self, "records", []), (mode, records)]
        self.histories = [*getattr(self, "histories", []), (mode, histories)]
        answer = (
            '{"nodes": [{"id": "c1", "type": "command", "text": "attack"}], '
            '"edges": [{"from": "n2", "to": "c1", "type": "calls_for"}]}'
        )
        return [prompts.parse_command(answer, b) for b in beliefs]

    def footage_and_beliefs(self, tasks, beliefs, images, records, next_tasks, next_images,
                            next_memories):  # fmt: skip
        self.paired_calls = getattr(self, "paired_calls", 0) + 1
        written = self.commands(tasks, beliefs, images, "footage", records=records)
        return written, self.beliefs(next_images, next_tasks, next_memories)


def test_paired_calls_give_the_same_records_as_separate_ones():
    """Each tick's footage calls batched with the next tick's beliefs change no input."""

    def clips():
        def frame_at(step):
            return np.full((4, 4, 3), step, dtype=np.uint8)

        return [
            ClipInput("a", "Kill a sheep.", 24, frame_at, lambda s: False, None),
            ClipInput("b", "Mine iron ore.", 12, frame_at, lambda s: False, None),
        ]

    separate, paired = _FakeEngine(), _FakeEngine()
    one = [r.to_json() for r in annotate_clips(clips(), separate, 5)]
    two = [r.to_json() for r in annotate_clips(clips(), paired, 5, paired=True)]
    assert one == two
    assert paired.memories == separate.memories  # every belief call read the same memory
    assert paired.command_calls == separate.command_calls
    assert paired.paired_calls == 4  # 5 ticks: the last footage call has no next tick
    assert not hasattr(separate, "paired_calls")  # off by default
    with pytest.raises(ValueError, match="comparison"):
        annotate_clips(clips(), paired, 5, compare_frames=(3,), paired=True)


def test_annotation_is_causal_in_lockstep_and_chains_memory():
    requested: dict[str, list[int]] = {"a": [], "b": []}

    def source(name):
        def frame_at(step):
            requested[name].append(step)
            return np.full((4, 4, 3), step, dtype=np.uint8)

        return frame_at

    def hindsight(n_steps):
        buttons = np.full((n_steps, 4), _class(), dtype=np.int64)
        camera = np.zeros((n_steps, 4, 2))
        camera[:, :, 1] = -4.0
        return cmd.clip_commands(buttons, camera, np.zeros(n_steps, dtype=np.uint8), 5)

    clips = [
        ClipInput("a", "Kill a sheep.", 24, source("a"), lambda s: False, hindsight(24)),
        ClipInput("b", "Mine iron ore.", 12, source("b"), lambda s: False, hindsight(12)),
    ]
    engine = _FakeEngine()
    records = annotate_clips(clips, engine, 5)
    assert [(r.clip_id, r.step) for r in records] == [
        ("a", 0),
        ("b", 0),
        ("a", 5),
        ("b", 5),
        ("a", 10),
        ("b", 10),
        ("a", 15),
        ("a", 20),
    ]
    for r in records:
        assert max(r.frame_steps) == r.step  # the newest causal frame is the tick's own
        assert r.belief.graph.nodes[0].text == f"saw {r.step}"
    assert max(requested["b"]) == 11  # the footage call reaches the clip's last step
    # Each clip's memory chain: calls 1, 2, 3 ... in order, per clip.
    # The first tick starts from the task and "just started" (user, 2026-10-13).
    assert engine.memories[0] == [
        prompts.first_memory("Kill a sheep."),
        prompts.first_memory("Mine iron ore."),
    ]
    assert "just started" in engine.memories[0][0]
    assert engine.memories[1] == ["calls 1", "calls 1"]
    assert engine.memories[3] == ["calls 3"]  # tick 15: only clip a is left
    # Every tick: commands from the next second's footage only; the evaluation-time choice
    # is not run in the annotation (user, 2026-10-13).
    modes = [mode for mode, _ in engine.command_calls]
    assert modes == ["footage"] * 5
    footage_frames = engine.command_calls[1][1]
    assert footage_frames[0] == future_frame_steps(5, 5, 24) == [5, 6, 7, 8, 9, 10]  # tick 5
    row = records[0].to_json()
    assert row["future_steps"] == [0, 1, 2, 3, 4, 5]
    assert row["written_phrases"] == ["attack"]
    assert "chosen" not in row
    assert row["label_phrases"] == ["turn camera left fast"]  # measuring only
    assert row["commands"]["labels"] == [["turn camera", ["left"], "fast"]]
    assert row["written"]["edges"] == [{"from": "n2", "to": "c1", "type": "calls_for"}]


def test_history_text_lists_the_last_choices_and_asks_to_continue():
    assert prompts.history_text([]) == ""
    text = prompts.history_text([[cmd.Command("turn camera", ("right",), "slow")], []])
    assert text.startswith("What you chose over the last 2 seconds, oldest first: ")
    assert "2 s ago: turn camera right slow. 1 s ago: nothing." in text
    assert prompts.HISTORY_CONTINUE in text
    choose = prompts.command_text("Kill a sheep.", _beliefs(), "choose", 4, history=[[]])
    assert "1 s ago: nothing" in choose
    assert "What you chose" not in prompts.command_text("Kill a sheep.", _beliefs(), "choose", 4)
    with pytest.raises(ValueError, match="only the choose call"):
        prompts.command_text("Kill a sheep.", _beliefs(), "footage", 6, history=[[]])


def test_continuity_counts_holds_and_flips():
    from mcgnn.graphs.tracking import continuity

    left = [cmd.Command("turn camera", ("left",))]
    right = [cmd.Command("turn camera", ("right",))]
    attack = [cmd.Command("attack")]
    out = continuity([[left, left, right, [], []], [attack, attack]])
    assert out["camera_x"] == {"same": 1, "flipped": 1, "start_stop": 1, "neither": 2}
    assert out["attack"] == {"held": 1, "start_stop": 0, "neither": 4}


def test_an_invalid_belief_answer_keeps_the_previous_memory():
    class Engine(_FakeEngine):
        def beliefs(self, images, tasks, memories):
            out = super().beliefs(images, tasks, memories)
            if len(self.memories) == 2:  # tick 5: the answer is cut off mid-JSON
                return [prompts.parse_belief('{"nodes": [', 4, 4) for _ in images]
            return out

    clip = ClipInput(
        "a", "Kill a sheep.", 15, lambda s: np.full((4, 4, 3), s, dtype=np.uint8),
        lambda s: False,
        cmd.clip_commands(np.full((15, 4), _class(), dtype=np.int64), np.zeros((15, 4, 2)),
                          np.zeros(15, dtype=np.uint8), 5),
    )  # fmt: skip
    engine = Engine()
    records = annotate_clips([clip], engine, 5)
    assert not records[1].belief.valid
    assert engine.memories == [[prompts.first_memory("Kill a sheep.")], ["calls 1"], ["calls 1"]]


def test_simulator_clips_are_annotated_without_labels():
    from mcgnn.stages.graph_annotate import summarise

    def frame_at(step):
        return np.full((4, 4, 3), step, dtype=np.uint8)

    recorded = ClipInput(
        "r", "Kill a sheep.", 10, frame_at, lambda s: False,
        cmd.clip_commands(np.full((10, 4), _class("attack"), dtype=np.int64),
                          np.zeros((10, 4, 2)), np.zeros(10, dtype=np.uint8), 5),
    )  # fmt: skip
    sim = ClipInput("s", "Kill a sheep.", 10, frame_at, lambda s: False, None, "simulator")
    rows = [r.to_json() for r in annotate_clips([recorded, sim], _FakeEngine(), 5)]
    assert [(r["source"], r["labelled"]) for r in rows[:2]] == [
        ("recorded", True),
        ("simulator", False),
    ]
    quality = summarise(rows)
    assert quality["tracking"]["written"]["ticks"] == 2  # the recorded clip's ticks only
    assert quality["tracking"]["written"]["balanced_accuracy"]["attack"] == 1.0
    # Compared task by task: the sheep rollout against the sheep recording.
    assert set(quality["by_source"]) == {"Kill a sheep."}
    assert set(quality["by_source"]["Kill a sheep."]) == {"recorded", "simulator"}


def test_the_footage_call_gets_the_record_and_the_choice_never_does():
    def frame_at(step):
        return np.full((4, 4, 3), step, dtype=np.uint8)

    recorded = ClipInput(
        "r", "Kill a sheep.", 10, frame_at, lambda s: False,
        cmd.clip_commands(np.full((10, 4), _class("attack"), dtype=np.int64),
                          np.zeros((10, 4, 2)), np.zeros(10, dtype=np.uint8), 5),
    )  # fmt: skip
    sim = ClipInput("s", "Kill a sheep.", 10, frame_at, lambda s: False, None, "simulator")
    engine = _FakeEngine()
    annotate_clips([recorded, sim], engine, 5)
    footage = [r for mode, r in engine.records if mode == "footage"]
    assert footage[0] == [[cmd.Command("attack")], None]  # the rollout has no labels


def test_the_record_is_in_the_footage_prompt_only():
    record = [cmd.Command("turn camera", ("right",), "fast"), cmd.Command("walk", ("forward",))]
    text = prompts.command_text("Kill a sheep.", _beliefs(), "footage", 6, record)
    assert "game's record of the keys and mouse you used over this second: " in text
    assert "turn camera right fast; walk forward." in text
    assert prompts.RECORD_ASK in text
    empty = prompts.command_text("Kill a sheep.", _beliefs(), "footage", 6, [])
    assert "over this second: nothing." in empty
    plain = prompts.command_text("Kill a sheep.", _beliefs(), "footage", 6)
    assert "record" not in plain  # rollouts: footage only
    with pytest.raises(ValueError, match="only the footage call"):
        prompts.command_text("Kill a sheep.", _beliefs(), "choose", 3, record)


def test_task_sentences():
    assert task_sentence("kill_entity:sheep") == "Kill a sheep."
    assert task_sentence("mine_block:iron_ore") == "Mine iron ore."
    assert task_sentence("craft_item:iron_ingot") == "Make an iron ingot."
    with pytest.raises(ValueError, match="no task sentence"):
        task_sentence("use_item:bucket")


# -- menu slots (Set-of-Mark) ----------------------------------------------------------------------
def _menu_frame(cols: int = 9, rows: int = 2, x0: int = 100, y0: int = 80) -> np.ndarray:
    """A grey menu with ``rows`` × ``cols`` bevelled 18 px slots, drawn as Minecraft does."""
    frame = np.full((360, 640, 3), 198, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + 18 * c, y0 + 18 * r
            frame[y, x : x + 17] = 51  # dark top
            frame[y : y + 17, x] = 51  # dark left
            frame[y + 17, x + 1 : x + 18] = 250  # light bottom
            frame[y + 1 : y + 18, x + 17] = 250  # light right
            frame[y + 1 : y + 17, x + 1 : x + 17] = 135  # interior
    frame[y0 + 1 : y0 + 17, x0 + 1 : x0 + 17] = (180, 120, 60)  # an item covering slot 1
    return frame


def test_slot_labels_are_letters_hotbar_first():
    from mcgnn.graphs.slots import HOTBAR_SLOTS, slot_label

    assert [slot_label(i) for i in range(HOTBAR_SLOTS)] == list(cmd.HOTBAR_LETTERS)
    assert [slot_label(i) for i in (9, 25, 26, 27, 52)] == ["J", "Z", "AA", "AB", "BA"]


def test_menu_slots_are_lettered_with_the_bottom_row_as_the_hotbar():
    from mcgnn.graphs.slots import detect, slot_at

    slots = detect(_menu_frame())
    assert len(slots) == 18
    # Reading order; the top row from J, the bottom row (the hotbar) A to I.
    assert [(s.label, s.x, s.y) for s in slots[:2]] == [("J", 100, 80), ("K", 118, 80)]
    assert [s.label for s in slots[9:]] == list("ABCDEFGHI")
    assert (slots[9].x, slots[9].y) == (100, 98)
    assert slot_at(slots, 109.0, 89.0).label == "J"  # the covered slot is still found
    assert slot_at(slots, 50.0, 50.0) is None


def _inventory_frame() -> np.ndarray:
    """A menu with the player's inventory: 3 rows of 9 slots, then the hotbar 4 px lower."""
    frame = np.full((360, 640, 3), 198, dtype=np.uint8)
    for r in range(4):
        for c in range(9):
            x, y = 100 + 18 * c, 150 + 18 * r + (4 if r == 3 else 0)
            frame[y, x : x + 17] = 51
            frame[y : y + 17, x] = 51
            frame[y + 17, x + 1 : x + 18] = 250
            frame[y + 1 : y + 18, x + 17] = 250
            frame[y + 1 : y + 17, x + 1 : x + 17] = 139
    return frame


def test_a_slot_whose_border_is_hidden_is_filled_in_from_the_inventory_grid():
    from mcgnn.graphs.slots import detect

    frame = _inventory_frame()
    assert len(detect(frame)) == 36
    x, y = 100 + 18 * 4, 150 + 18  # row 1, column 4: a stack count over its light sides
    frame[y + 17, x + 1 : x + 18] = (90, 200, 90)  # covered: not the light grey border
    frame[y + 1 : y + 18, x + 17] = (90, 200, 90)
    slots = detect(frame)
    assert len(slots) == 36
    assert any((s.x, s.y) == (x, y) for s in slots)
    assert [s.label for s in slots[-9:]] == list("ABCDEFGHI")


def test_the_large_result_slot_is_found_and_lettered():
    # User, 2026-10-13: the crafting table's 26 px result slot was left unlettered.
    from mcgnn.graphs.slots import detect

    frame = _inventory_frame()
    x, y, n = 400, 60, 26
    frame[y, x : x + n - 1] = 51
    frame[y : y + n - 1, x] = 51
    frame[y + n - 1, x + 1 : x + n] = 250
    frame[y + 1 : y + n, x + n - 1] = 250
    frame[y + 1 : y + n - 1, x + 1 : x + n - 1] = 139
    slots = detect(frame)
    assert len(slots) == 37
    result = next(s for s in slots if s.size == 26)
    assert (result.x, result.y, result.label) == (x, y, "J")  # first in reading order


def test_a_dark_area_framed_in_light_is_not_a_slot():
    # Stage 1: the inventory's black player preview gave a false slot at its bottom right.
    from mcgnn.graphs.slots import detect

    frame = _inventory_frame()
    frame[40:110, 300:352] = 10  # the preview: black inside
    frame[110, 300:353] = 250  # its light bottom and right sides
    frame[40:111, 352] = 250
    assert len(detect(frame)) == 36


def test_a_hidden_hotbar_slot_does_not_shift_the_letters_and_a_stray_one_is_not_lettered():
    from mcgnn.graphs.slots import _letter_menu

    top = [(100 + 18 * c, 80, 18) for c in range(9)]
    bottom = [(100 + 18 * c, 98, 18) for c in range(9) if c != 2]  # C hidden by the cursor
    stray = (20, 98, 18)  # a recipe-book tab on the hotbar's row, far to the left
    slots = _letter_menu([top, [stray, *bottom]])
    by_x = {(s.x, s.y): s.label for s in slots}
    assert [by_x[(x, 98)] for x, _, _ in bottom] == list("ABDEFGHI")
    assert by_x[(20, 98)] not in cmd.HOTBAR_LETTERS
    # One row alone (no columns to check against): no hotbar letters.
    assert [s.label for s in _letter_menu([top])][:2] == ["J", "K"]


def _hud_frame(scale: int = 1) -> np.ndarray:
    """A frame with Minecraft's HUD hotbar outline at the bottom, centred, at GUI ``scale``."""
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    w = 182 * scale
    frame[-1, 320 - w // 2 : 320 + w // 2] = 1
    return frame


def test_the_hud_hotbar_scale_is_measured_and_kept_when_not_found():
    from mcgnn.graphs.slots import hud_hotbar, hud_scale

    assert hud_scale([_hud_frame()]) == 1.0
    assert hud_scale([_hud_frame(2)]) == 2.0
    dark = np.zeros((360, 640, 3), dtype=np.uint8)  # the outline merges with a dark scene
    assert hud_scale([dark], previous=0.67) == 0.67
    slots = hud_hotbar(_hud_frame(), 1.0)
    assert [s.label for s in slots] == list("ABCDEFGHI")
    assert [(s.x, s.y, s.size) for s in slots[:2]] == [(230, 339, 20), (250, 339, 20)]


def test_the_closeup_is_the_menu_with_one_open_else_the_hotbar():
    from mcgnn.graphs.slots import CLOSEUP_SCALE, slot_closeup

    frame = _menu_frame()
    view, slots = slot_closeup(frame, menu_open=False)
    assert [s.label for s in slots] == list("ABCDEFGHI")  # the HUD hotbar
    assert view.shape[1] > 9 * 20 * CLOSEUP_SCALE
    view, slots = slot_closeup(frame, menu_open=True)
    assert len(slots) == 18
    # The close-up spans the slots (2 rows × 9 of 18 px, plus margins), enlarged.
    assert view.shape[0] > 2 * 18 * CLOSEUP_SCALE
    assert view.shape[1] > 9 * 18 * CLOSEUP_SCALE
    _, few = slot_closeup(_menu_frame(cols=4, rows=1), menu_open=True)
    assert [s.label for s in few] == list("ABCDEFGHI")  # 4 slots are not a menu: the hotbar


def test_the_closeup_leaves_each_slot_mostly_uncovered():
    # User, 2026-10-13: numbers drawn on the game frame hid the slots' contents.
    from mcgnn.graphs.slots import CLOSEUP_MARGIN, CLOSEUP_SCALE, closeup, detect

    frame = _menu_frame()
    slots = detect(frame)
    view = closeup(frame, slots)
    k = CLOSEUP_SCALE
    s = slots[0]  # this slot carries an item (brown); count the item pixels still visible
    x0 = min(t.x for t in slots) - CLOSEUP_MARGIN
    y0 = min(t.y for t in slots) - CLOSEUP_MARGIN
    cell = view[(s.y - y0) * k : (s.y - y0 + s.size) * k, (s.x - x0) * k : (s.x - x0 + s.size) * k]
    item = np.all(cell == (180, 120, 60), axis=-1).mean()
    assert item > 0.55  # the label covers a corner; most of the item stays visible


def test_small_slots_are_enlarged_more():
    from mcgnn.graphs.slots import CLOSEUP_SLOT_PX, Slot, closeup

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    view = closeup(frame, [Slot("A", 100, 100, 13)])  # GUI scale 2/3
    assert view.shape[0] >= CLOSEUP_SLOT_PX


def test_annotation_letters_the_hotbar_and_the_menu():
    def frame_at(step):
        return _menu_frame() if step >= 5 else np.zeros((360, 640, 3), dtype=np.uint8)

    clip = ClipInput(
        "m", "Make a crafting table.", 10, frame_at, lambda s: s >= 5,
        cmd.clip_commands(np.full((10, 4), _class(), dtype=np.int64), np.zeros((10, 4, 2)),
                          np.zeros(10, dtype=np.uint8), 5),
    )  # fmt: skip
    records = annotate_clips([clip], _FakeEngine(), 5)
    assert [s.label for s in records[0].slots] == list("ABCDEFGHI")  # no menu: the hotbar
    assert not records[0].menu
    assert len(records[1].slots) == 18
    assert records[1].menu
    assert records[1].to_json()["slots"][0] == ["J", 100, 80, 18]


def test_slots_are_letters_and_unshown_ones_are_dropped():
    from mcgnn.graphs.schema import keep_shown_slots

    text = json.dumps({
        "nodes": [
            {"id": "n1", "type": "object", "text": "sword", "slot": "b"},
            {"id": "n2", "type": "object", "text": "log", "slot": 16},
            {"id": "n3", "type": "object", "text": "sheep", "slot": "Q"},
        ],
        "edges": [], "memory": "m",
    })  # fmt: skip
    graph = prompts.parse_belief(text, 640, 360).graph
    assert [n.slot for n in graph.nodes] == ["B", None, "Q"]
    assert "node n2: bad slot" in graph.problems  # a number is no slot any more
    keep_shown_slots(graph, set("ABCDEFGHI"))
    assert [n.slot for n in graph.nodes] == ["B", None, None]
    assert "node n3: slot Q not shown" in graph.problems


def test_hotbar_commands_use_the_slot_letters():
    from mcgnn.graphs.slots import slot_label

    assert "select hotbar C" in cmd.HEADS
    assert tuple(slot_label(i) for i in range(9)) == cmd.HOTBAR_LETTERS
    vocabulary = prompts.command_text("Kill a sheep.", _beliefs(), "choose", 3)
    assert '"select hotbar A" to "select hotbar I" hold the item' in vocabulary


# -- tracking against the labels -------------------------------------------------------------------
def test_channels_reduce_commands_to_coarse_actions():
    c = cmd.channels([
        cmd.Command("turn camera", ("left", "down"), "fast"),
        cmd.Command("walk", ("forward",)),
        cmd.Command("click"),
    ])  # fmt: skip
    assert c == {
        "camera_x": "left", "camera_y": "down", "forward": "yes", "attack": "yes",
        "use": "no", "jump": "no", "inventory": "no",
    }  # fmt: skip
    assert cmd.channels([cmd.Command("move cursor", ("left", "right"))])["camera_x"] == "none"
    assert cmd.channels([])["attack"] == "no"


def test_channel_scores_have_known_answers():
    from mcgnn.graphs.tracking import channel_scores

    attack, none = [cmd.Command("attack")], []
    # The player attacks on 2 of 8 ticks. Qwen never attacking: chance, despite 0.75 accuracy.
    never = channel_scores([(none, attack)] * 2 + [(none, none)] * 6)["attack"]
    assert never["accuracy"] == 0.75
    assert never["majority"] == 0.75
    assert never["balanced_accuracy"] == never["chance"] == 0.5
    # Qwen right on every tick: 1.
    always = channel_scores([(attack, attack)] * 2 + [(none, none)] * 6)["attack"]
    assert always["balanced_accuracy"] == 1.0
    # Qwen right on one of the two attacks and wrong on one of the six others.
    half = channel_scores([(attack, attack), (none, attack), (attack, none)] + [(none, none)] * 5)[
        "attack"
    ]
    assert half["recall"] == {"yes": 0.5, "no": round(5 / 6, 3)}
    assert half["balanced_accuracy"] == round((0.5 + 5 / 6) / 2, 3)
    assert channel_scores([])["attack"]["balanced_accuracy"] is None


def test_the_prompt_spells_out_every_edge_direction_and_one_rule_for_all():
    text = prompts.belief_text("Kill a sheep.", "m", 3)
    assert prompts.EDGE_DIRECTION in text  # the rule covers custom edges too
    assert '- "property_of": property → object or subgoal or task:' in text
    assert '- "targets": task or subgoal → object:' in text
    links = prompts.command_text("Kill a sheep.", _beliefs(), "choose", 3)
    assert '- "guides": object → command:' in links


def test_the_record_request_keeps_every_direction():
    record = [cmd.Command("turn camera", ("right", "down"), "fast")]
    text = prompts.command_text("Kill a sheep.", _beliefs(), "footage", 6, record)
    assert "turn camera right down fast" in text
    assert "Keep every action in the record, with all of its directions" in text


def test_reversed_edges_are_counted_for_the_direction_measure():
    from mcgnn.stages.graph_annotate import edge_direction

    belief = prompts.parse_belief(json.dumps({
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": "sheep"}],
        "edges": [{"from": "n2", "to": "n1", "type": "targets"}], "memory": "m",
    }), 640, 360)  # fmt: skip
    written = prompts.parse_command(json.dumps({
        "nodes": [{"id": "c1", "type": "command", "text": "attack"}],
        "edges": [{"from": "c1", "to": "n2", "type": "guides"}],
    }), belief.graph)  # fmt: skip
    assert written.graph.edges == [("n2", "c1", "guides")]
    row = {
        "belief_valid": True, "belief": belief.graph.to_json(),
        "written_valid": True, "written": written.graph.to_json(),
    }  # fmt: skip
    d = edge_direction([row])
    assert (d["belief_default_edges"], d["belief_reversed"]) == (1, 1)
    assert (d["footage_links"], d["footage_links_reversed"]) == (1, 1)


def test_both_prompts_say_what_the_graph_is_for():
    assert prompts.CONTROLLER_NOTE in prompts.belief_text("Kill a sheep.", "m", 3)
    for mode in ("footage", "choose"):
        assert prompts.CONTROLLER_NOTE in prompts.command_text("Kill a sheep.", _beliefs(), mode, 3)


# -- routing to and from the controller's nodes (user, 2026-10-13) -------------------------------
def test_routing_edges_are_kept_and_turned_to_run_from_vision_into_action():
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": "sheep"},
                  {"id": "vision", "type": "object", "text": "screen"}],
        "edges": [{"from": "vision", "to": "n2", "type": "shows"},
                  {"from": "n2", "to": "vision", "type": "seen in"},
                  {"from": "action", "to": "n1", "type": "informs"},
                  {"from": "vision", "to": "action", "type": "shows"}],
        "memory": "m",
    })  # fmt: skip
    graph = prompts.parse_belief(text, 640, 360).graph
    assert [n.id for n in graph.nodes] == ["n1", "n2"]  # "vision" is reserved
    assert graph.edges == [
        ("vision", "n2", "shows"),
        ("vision", "n2", "seen in"),  # a custom type, turned to run out of vision
        ("n1", "action", "informs"),
    ]
    assert any("every patch already feeds the action" in p for p in graph.problems)


def test_the_prompt_tells_qwen_of_the_vision_and_action_nodes():
    text = prompts.belief_text("Kill a sheep.", "m", 4)
    assert prompts.ROUTING in text
    assert '- "shows": "vision" → any of your nodes:' in text
    assert '- "informs": any of your nodes → "action":' in text


def _routed() -> tuple[Graph, Graph]:
    beliefs = Graph(
        [Node("n1", "subgoal", "kill"), Node("n2", "object", "sheep"),
         Node("n3", "object", "sword", slot="A"), Node("n4", "event", "was hit")],
        [("n1", "n2", "targets"), ("vision", "n2", "shows"), ("n3", "action", "informs")],
    )  # fmt: skip
    commands = Graph(
        [Node("c1", "command", "attack"), Node("d1", "direction", "left"),
         Node("c2", "command", "turn camera")],
        [("d1", "c2", "direction_of"), ("n2", "c1", "guides")],
    )  # fmt: skip
    return beliefs, commands


def test_assembly_routes_vision_slots_commands_and_the_fallback():
    from mcgnn.graphs.assemble import assemble
    from mcgnn.graphs.slots import Slot

    beliefs, commands = _routed()
    g = assemble(beliefs, commands, [Slot("A", 230, 339, 20)], 640, 360)
    ids = [n.id for n in g.nodes]
    at = ids.index
    assert g.vision == [(at("n2"), "shows")]  # every patch → sheep
    assert g.slots == [(at("n3"), (17 * 32 + 11, 17 * 32 + 12))]  # the bottom row, 2 columns
    action = dict(g.action)
    assert action[at("c1")] == action[at("c2")] == "controls"  # always
    assert action[at("n3")] == "informs"  # Qwen's own
    assert action[at("n4")] == "readout"  # no path to the action: the fallback
    assert at("n1") not in action  # kill → sheep → attack → action
    assert at("n2") not in action
    assert at("d1") not in action  # an argument feeds its head, not the action
    assert (at("d1"), at("c2"), "direction_of") in g.edges


def test_slot_patches_follow_the_encoders_grid():
    from mcgnn.features import encoders
    from mcgnn.graphs.assemble import COLS, ROWS, slot_patches
    from mcgnn.graphs.slots import Slot

    assert (ROWS, COLS) == (encoders.ROWS, encoders.COLS)
    assert slot_patches(Slot("A", 0, 0, 18), 640, 360) == (0,)  # inside one 20 px patch
    assert slot_patches(Slot("B", 10, 10, 20), 640, 360) == (0, 1, 32, 33)  # a quarter each
    assert slot_patches(Slot("C", 17, 0, 18), 640, 360) == (1,)  # 3 of 18 px on patch 0: too few


def test_controller_nodes_qwen_declares_are_read_as_the_controllers():
    # Stage 1 (2026-10-13): Qwen listed "vision" and "action" as its own nodes, under ids
    # of its own, and routed through those ids; the edges were lost until read this way.
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "object", "text": "sheep"},
                  {"id": "n7", "type": "vision", "text": "screen"},
                  {"id": "n8", "type": "action", "text": "attack"}],
        "edges": [{"from": "n7", "type": "shows", "to": "n1"},
                  {"from": "n1", "informs": "n8"}],
        "memory": "m",
    })  # fmt: skip
    graph = prompts.parse_belief(text, 640, 360).graph
    assert [n.id for n in graph.nodes] == ["n1"]
    assert graph.edges == [("vision", "n1", "shows"), ("n1", "action", "informs")]
    assert "node n7: taken as the controller's 'vision' node" in graph.problems


def test_an_edge_written_with_its_type_as_the_key_is_read():
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"},
                  {"id": "n2", "type": "object", "text": "sheep"}],
        "edges": [{"from": "n1", "targets": "n2"}, {"from": "n1", "to": "n2"}],
        "memory": "m",
    })  # fmt: skip
    graph = prompts.parse_belief(text, 640, 360).graph
    assert graph.edges == [("n1", "n2", "targets")]  # the second has no type: dropped


def test_format_checks_count_the_slips_stage_1_showed():
    from mcgnn.stages.graph_annotate import format_checks

    row = {
        "task": "Kill a sheep.",
        "memory_out": "After the screenshots comes a close-up of the hotbar.",
        "belief": {
            "nodes": [{"id": "n1", "type": "slot", "text": "B"},
                      {"id": "n2", "type": "object", "text": "white sheep", "slot": "C"}],
            "edges": [{"from": "vision", "to": "n2", "type": "shows"}],
            "problems": ["node n7: taken as the controller's 'vision' node",
                         "edge 'n2' -> None: unknown node"],
        },
        "written": {"edges": [{"from": "n2", "to": "c1", "type": "guides"}],
                    "problems": ["edge 'c1' -> 'd1': unknown node"]},
        "commands": {"labels": [["turn camera", ["left"], None], ["walk", ["forward"], None]],
                     "written": [["turn camera", [], None], ["walk", ["forward"], None]]},
    }  # fmt: skip
    clean = {
        "task": "Mine stone.", "memory_out": "Stone ahead.",
        "belief": {"nodes": [], "edges": [], "problems": []},
        "written": {"edges": [], "problems": []}, "commands": {"labels": [], "written": []},
    }  # fmt: skip
    assert format_checks([row, clean]) == {
        "slot_nodes": 1, "memory_quotes_prompt": 1, "controller_declared": 1, "edges_lost": 1,
        "footage_links_lost": 1, "directions_lost": 1,  # the turn lost "left"; walk kept it
        "directions_recorded": 2, "belief_edges": 1, "footage_links": 1,
        "kill_targets_on_slots": 1,  # a sheep on hotbar slot C
    }  # fmt: skip


def test_a_walk_without_a_direction_is_read_as_walk_forward():
    # The user's rule (2026-10-14): stage 2's records agree for 84% of bare "walk".
    text = json.dumps({
        "nodes": [{"id": "c1", "type": "command", "text": "walk"},
                  {"id": "c2", "type": "command", "text": "walk"},
                  {"id": "d2", "type": "direction", "text": "back"}],
        "edges": [{"from": "d2", "to": "c2", "type": "direction_of"}],
    })  # fmt: skip
    answer = prompts.parse_command(text, Graph([Node("n1", "object", "sheep")]))
    commands, _ = cmd.parse_command_graph(answer.graph)
    assert sorted(c.phrase() for c in commands) == ["walk back", "walk forward"]  # c2 keeps back
    assert any("read as" in p for p in answer.graph.problems)


def test_ticks_prepared_ahead_equal_ticks_prepared_one_by_one():
    from concurrent.futures import ThreadPoolExecutor

    from mcgnn.graphs.annotate import _prefetched, _prepare_tick

    def clip(name: str, n: int, menu_from: int) -> ClipInput:
        def frame_at(step):
            return _menu_frame() if step >= menu_from else np.full((360, 640, 3), step, np.uint8)

        return ClipInput(
            name, "Make a crafting table.", n, frame_at, lambda s: s >= menu_from, None
        )

    clips = [clip("a", 24, 6), clip("b", 12, 99), clip("c", 18, 0)]
    scales = {c.clip_id: 1.0 for c in clips}
    with ThreadPoolExecutor(1) as pool:  # ticks in order, so the scale chain is the same
        serial = [_prepare_tick(clips, k * 5, 5, scales, pool) for k in range(5)]
    ahead = [tick for _, tick in _prefetched(clips, 5, 5)]
    for s, a in zip(serial, ahead, strict=True):
        assert [c.clip_id for c in s.active] == [c.clip_id for c in a.active]
        assert s.past_steps == a.past_steps
        assert s.future_steps == a.future_steps
        assert s.menus == a.menus
        assert [[x.label for x in sl] for sl in s.slots] == [
            [x.label for x in sl] for sl in a.slots
        ]
        for p, q in zip(s.past + s.future, a.past + a.future, strict=True):
            assert all(np.array_equal(x, y) for x, y in zip(p, q, strict=True))


def test_an_error_while_preparing_ahead_reaches_the_caller():
    from mcgnn.graphs.annotate import _prefetched

    def frame_at(step):
        if step >= 11:  # tick 1's footage reaches step 10; tick 2's needs 11
            raise OSError("clip file unreadable")
        return np.zeros((360, 640, 3), np.uint8)

    clip = ClipInput("x", "Kill a sheep.", 24, frame_at, lambda s: False, None)
    seen: list[int] = []

    def consume() -> None:
        seen.extend(k for k, _ in _prefetched([clip], 5, 5))

    with pytest.raises(OSError, match="unreadable"):
        consume()
    assert seen == [0, 1]  # the ticks before the failing one were delivered first


def test_chunks_are_cut_by_frames_and_shards_split_clips_evenly(tmp_path):
    from mcgnn.stages.graph_annotate import chunks

    meta = [{"clip_id": f"c{i}", "n_steps": 24 if i % 4 else 150} for i in range(10)]
    (tmp_path / "sample.json").write_text(json.dumps({"clips": meta}))
    ids = [m["clip_id"] for m in meta]
    cut = chunks(tmp_path, ids, max_frames=200)
    assert [c for chunk in cut for c in chunk] == ids  # every clip once, in order
    sizes = {m["clip_id"]: m["n_steps"] for m in meta}
    assert all(sum(sizes[c] for c in chunk) <= 200 or len(chunk) == 1 for chunk in cut)
    shards = [ids[s::3] for s in range(3)]
    assert sorted(c for shard in shards for c in shard) == sorted(ids)


def test_the_footage_call_keeps_its_routing_to_vision_and_action():
    # Stage 2 (2026-10-14): 387 vision → command edges per 2,060 answers were dropped; the
    # user: the graph's contents must be kept.
    from mcgnn.graphs.assemble import assemble

    beliefs = Graph([Node("n1", "object", "sheep")])
    text = json.dumps({
        "nodes": [{"id": "c1", "type": "command", "text": "turn camera"},
                  {"id": "d1", "type": "direction", "text": "left"}],
        "edges": [{"from": "d1", "to": "c1", "type": "direction_of"},
                  {"from": "vision", "to": "c1", "type": "shows"},
                  {"from": "c1", "to": "vision", "type": "uses"},
                  {"from": "n1", "to": "action", "type": "informs"}],
    })  # fmt: skip
    graph = prompts.parse_command(text, beliefs).graph
    assert ("vision", "c1", "shows") in graph.edges
    assert ("vision", "c1", "uses") in graph.edges  # written into vision: turned around
    assert ("n1", "action", "informs") in graph.edges
    assembled = assemble(beliefs, graph, [], 640, 360)
    at = [n.id for n in assembled.nodes].index
    assert (at("c1"), "shows") in assembled.vision  # every patch → the command
    assert dict(assembled.action)[at("n1")] == "informs"
