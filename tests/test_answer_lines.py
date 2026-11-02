"""The line answer format (``mcgnn.graphs.lines``) against the JSON baseline.

The line format is an option beside JSON (user, 2026-10-14): both must give
the same graph for the same content, and the JSON prompts must not change.
"""

from __future__ import annotations

import json

import pytest

from mcgnn.graphs import commands as cmd
from mcgnn.graphs import prompts
from mcgnn.graphs.lines import read_lines, write_lines
from mcgnn.graphs.schema import Graph, Node

BELIEFS = Graph(
    [Node("n1", "task", "kill"), Node("n2", "object", "sword", slot="A")],
    [("n1", "n2", "targets"), ("vision", "n2", "shows")],
)


def test_the_reader_inverts_the_writer():
    obj = {
        "nodes": [{"id": "n1", "type": "object", "text": "oak planks", "slot": "C"}],
        "edges": [{"from": "vision", "to": "n1", "type": "shows"}],
        "memory": "Task: craft.",
    }
    assert read_lines(write_lines(obj)) == obj


def test_the_reader_tolerates_fences_headers_with_colons_and_short_lines():
    text = (
        "```\nNODES:\nn1 | task | mine\nn2 | object\nEDGES\nn1 | targets\n"
        "MEMORY: went left\nthen up\n```"
    )
    assert read_lines(text) == {
        "nodes": [{"id": "n1", "type": "task", "text": "mine"}, {"id": "n2", "type": "object"}],
        "edges": [{"from": "n1", "type": "targets"}],
        "memory": "went left then up",
    }
    with pytest.raises(ValueError, match="no NODES line"):
        read_lines('{"nodes": []}')


def test_both_formats_give_the_same_graphs_for_the_examples():
    as_json = prompts.parse_belief(json.dumps(prompts.BELIEF_EXAMPLE), 640, 360)
    as_lines = prompts.parse_belief(write_lines(prompts.BELIEF_EXAMPLE), 640, 360, "lines")
    assert as_lines.valid
    assert as_lines.graph.to_json() == as_json.graph.to_json()
    assert as_lines.memory == as_json.memory
    beliefs = Graph([Node("n2", "subgoal", "kill")])
    command = json.loads(prompts.COMMAND_EXAMPLE)
    as_json = prompts.parse_command(prompts.COMMAND_EXAMPLE, beliefs)
    as_lines = prompts.parse_command(write_lines(command, memory=False), beliefs, "lines")
    assert as_lines.graph.to_json() == as_json.graph.to_json()
    assert cmd.parse_command_graph(as_lines.graph)[0] == [cmd.Command("turn camera", ("right",))]


def test_an_answer_in_neither_form_is_invalid_and_keeps_no_memory():
    answer = prompts.parse_belief("I see a sheep.", 640, 360, "lines")
    assert not answer.valid
    assert answer.memory is None
    assert not prompts.parse_command("attack", BELIEFS, "lines").valid


def _masked(text: str, pieces: list[str]) -> str:
    for piece in pieces:
        assert piece in text
        text = text.replace(piece, "<FORMAT>")
    return text


def test_the_formats_differ_only_in_the_format_pieces():
    """Everything Qwen is told besides how to write the graph is the same in both."""
    belief = {
        f: _masked(prompts.belief_text("Kill a sheep.", "m", 4, f),
                   [prompts.SLOT_HOW[f], prompts.BELIEF_REPLY[f]])
        for f in prompts.ANSWER_FORMATS
    }  # fmt: skip
    assert belief["json"] == belief["lines"]
    record = [cmd.Command("attack", ())]
    command = {
        f: _masked(
            prompts.command_text("Kill a sheep.", BELIEFS, "footage", 6, record, answer_format=f),
            [prompts.COMMAND_REPLY[f], prompts._beliefs_for_prompt(BELIEFS, f),
             prompts.NODES_SECTION[f]],
        )
        for f in prompts.ANSWER_FORMATS
    }  # fmt: skip
    assert command["json"] == command["lines"]


def test_json_stays_the_default():
    assert prompts.PREFIXES["json"] == (prompts.BELIEF_PREFIX, prompts.COMMAND_PREFIX)
    assert prompts.belief_text("t", "m", 3) == prompts.belief_text("t", "m", 3, "json")
    assert "Reply with one JSON object" in prompts.belief_text("t", "m", 3)


def _quality(valid: float = 1.0, follows: float = 0.95) -> dict:
    """A summary's "quality" part with every gate level at ``valid``/``follows``."""
    from mcgnn.stages.graph_gate import CHANNELS

    return {
        "belief_valid": valid,
        "written_valid": valid,
        "tracking": {"written": {"balanced_accuracy": dict.fromkeys(CHANNELS, follows)}},
        "format": {"directions_lost": 0, "directions_recorded": 10, "edges_lost": 0,
                   "belief_edges": 10, "footage_links_lost": 0, "footage_links": 10},
        "routing": {"ticks_with_vision": 0.96},
    }  # fmt: skip


def test_the_comparison_passes_an_equal_run_and_catches_each_kind_of_regression():
    from mcgnn.stages import format_comparison as fc

    base = {m.name: 1.0 for m in fc.MEASURES}
    noise = fc.noise_tolerances(base, {**base, "vision edges per tick": 1.2})
    assert noise["vision edges per tick"] == 0.2  # the two baselines' difference
    assert noise["ticks with a vision edge"] == fc.NOISE_FLOOR["share"]  # floored
    assert fc.compare(base, dict(base), _quality(), noise)["passed"]
    for name, value in (
        ("belief nodes per tick", 1.11),  # 11% larger graphs
        ("belief nodes per tick", 0.89),  # 11% smaller
        ("vision edges per tick", 1.25),  # beyond the noise
        ("footage follows attack", 0.97),  # 0.03 lower
        ("belief answers valid", 0.97),
    ):
        result = fc.compare(base, {**base, name: value}, _quality(), noise)
        assert not result["passed"], name
        assert not result["checks"][name]["passed"]
    assert fc.compare(base, {**base, "footage follows attack": 1.5}, _quality(), noise)["passed"]
    assert not fc.compare(base, dict(base), _quality(valid=0.9), noise)["passed"]  # the gate
