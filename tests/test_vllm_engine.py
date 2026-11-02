"""VllmEngine's decodings, on a fake vLLM: sampling settings, and thinking answers parsed.

The real engine needs a GPU; these check the code around it for free
(AGENTS.md, "Spending money is a decision"): which settings reach vLLM, and
that a thinking answer is read from after ``</think>`` only.
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest

from mcgnn.graphs import prompts
from mcgnn.graphs import vllm_engine as ve

THINK_END_ID = 99

BELIEF = json.dumps({
    "nodes": [{"id": "n1", "type": "subgoal", "text": "kill"}],
    "edges": [], "memory": "seen a sheep",
})  # fmt: skip
DECOY = '{"nodes": [{"id": "x9", "type": "subgoal", "text": "decoy"}], "edges": []}'


@dataclass
class _Done:
    text: str
    token_ids: list[int]
    finish_reason: str = "stop"


@dataclass
class _Output:
    outputs: list[_Done]
    prompt_token_ids: list[int] = field(default_factory=lambda: [1, 2, 3])


class _LLM:
    """Returns the queued generations, one per request, and keeps the settings it got."""

    def __init__(self, generations: list[_Done]):
        self.generations = generations
        self.params = None

    def generate(self, requests, params, use_tqdm=False):
        self.params = params
        self.requests = requests
        return [_Output([g]) for g in self.generations[: len(requests)]]


class _Processor:
    """Ends prompts the way Qwen3.5's chat template does (checked on the real one)."""

    class tokenizer:
        @staticmethod
        def convert_tokens_to_ids(token: str) -> int:
            return THINK_END_ID

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        end = ve.THINK_ON if enable_thinking else ve.THINK_OFF
        texts = [c["text"] for m in messages for c in m["content"] if c["type"] == "text"]
        return "<|im_start|>user\n" + "".join(texts) + "<|im_start|>assistant\n" + end


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    module = types.ModuleType("vllm")
    module.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", module)


def _engine(decoding: str, generations: list[_Done], answer_format: str = "json") -> ve.VllmEngine:
    """A VllmEngine without a model: the fakes stand in for what __post_init__ loads."""
    engine = object.__new__(ve.VllmEngine)
    engine.decoding = decoding
    engine.answer_format = answer_format
    engine.belief_prefix, engine.command_prefix = prompts.PREFIXES[answer_format]
    engine.stats = {}
    engine.settings = ve.DECODINGS[decoding]
    engine.processor = _Processor()
    engine.think_end_id = THINK_END_ID
    engine.llm = _LLM(generations)
    return engine


def _beliefs(engine: ve.VllmEngine) -> prompts.BeliefAnswer:
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)]
    return engine.beliefs([frames], ["Kill a sheep."], [prompts.NO_MEMORY])[0]


def test_thinking_parses_only_the_text_after_the_reasoning():
    reasoning = f"The sheep is left. A draft: {DECOY}\n"
    text = reasoning + ve.THINK_END + "\n\n" + BELIEF
    engine = _engine("thinking", [_Done(text, [5] * 7 + [THINK_END_ID] + [6] * 20)])
    answer = _beliefs(engine)
    assert answer.valid
    assert [n.text for n in answer.graph.nodes] == ["kill"]  # not the decoy in the reasoning
    assert answer.memory == "seen a sheep"
    assert answer.text == text  # the reasoning is kept for review, nothing prefilled
    stats = engine.stats["belief"]
    assert stats.think_tokens == 8
    assert stats.think_cut == 0


def test_thinking_that_never_closes_is_invalid_even_with_json_in_it():
    engine = _engine("thinking", [_Done("Still thinking " + DECOY, [5] * 30, "length")])
    answer = _beliefs(engine)
    assert not answer.valid
    assert engine.stats["belief"].think_cut == 1
    assert engine.stats["belief"].truncated == 1


def test_thinking_prompt_is_not_prefilled_and_budget_is_added():
    engine = _engine("thinking", [_Done(ve.THINK_END + BELIEF, [THINK_END_ID, 6])])
    prompt = engine.render(prompts.belief_messages("Kill a sheep.", prompts.NO_MEMORY, 1), "{")
    assert prompt.endswith(ve.THINK_ON)
    _beliefs(engine)
    params = engine.llm.params
    assert params["max_tokens"] == ve.BELIEF_MAX_TOKENS + ve.THINK_TOKENS
    assert (params["temperature"], params["top_p"], params["top_k"]) == (1.0, 0.95, 20)
    assert params["presence_penalty"] == 1.5
    assert params["seed"] == ve.SAMPLING_SEED


def test_instruct_uses_the_model_card_settings_and_prefills():
    body = BELIEF.removeprefix(prompts.BELIEF_PREFIX)
    engine = _engine("instruct", [_Done(body, [6] * 10)])
    answer = _beliefs(engine)
    assert answer.valid
    assert answer.text == prompts.BELIEF_PREFIX + body
    params = engine.llm.params
    assert (params["temperature"], params["top_p"], params["top_k"]) == (0.7, 0.8, 20)
    assert params["presence_penalty"] == 1.5
    assert params["seed"] == ve.SAMPLING_SEED
    assert params["max_tokens"] == ve.BELIEF_MAX_TOKENS
    assert engine.stats["belief"].think_tokens == 0


def test_greedy_is_unseeded_argmax():
    body = BELIEF.removeprefix(prompts.BELIEF_PREFIX)
    engine = _engine("greedy", [_Done(body, [6] * 10)])
    assert _beliefs(engine).valid
    params = engine.llm.params
    assert params["temperature"] == 0.0
    assert params["seed"] is None
    assert params["presence_penalty"] == 0.0


def test_command_calls_send_their_frames_and_keep_the_reasoning():
    beliefs = prompts.parse_belief(BELIEF, 64, 36).graph
    answer = json.dumps({"nodes": [{"id": "c1", "type": "command", "text": "attack"}], "edges": []})
    text = "The player swings." + ve.THINK_END + answer
    engine = _engine("thinking", [_Done(text, [5, THINK_END_ID, 6])])
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)] * 3
    out = engine.commands(["Kill a sheep."], [beliefs], [frames], "footage")[0]
    assert out.valid
    assert out.text == text
    assert [n.text for n in out.graph.nodes] == ["attack"]
    assert "footage" in engine.stats
    request = engine.llm.requests[0]
    assert len(request["multi_modal_data"]["image"]) == 3  # the footage is sent
    assert "what you did over the next second" in request["prompt"]


def test_the_game_record_reaches_the_footage_prompt():
    from mcgnn.graphs import commands as cmd

    beliefs = prompts.parse_belief(BELIEF, 64, 36).graph
    engine = _engine("instruct", [_Done("}", [6])] * 2)
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)] * 6
    record = [cmd.Command("attack")]
    engine.commands(["Kill a sheep."] * 2, [beliefs] * 2, [frames] * 2, "footage",
                    records=[record, None])  # fmt: skip
    with_record, without = (r["prompt"] for r in engine.llm.requests)
    assert "the keys and mouse you used over this second: attack." in with_record
    assert "record" not in without
    assert engine.llm.params["max_tokens"] == ve.COMMAND_MAX_TOKENS == 1000


def test_boxes_are_scaled_to_the_game_frame_not_the_menu_closeup():
    text = json.dumps({
        "nodes": [{"id": "n1", "type": "object", "text": "planks", "bbox_2d": [0, 0, 500, 500]}],
        "edges": [], "memory": "m",
    })  # fmt: skip
    body = text.removeprefix(prompts.BELIEF_PREFIX)
    engine = _engine("instruct", [_Done(body, [6])])
    game = np.zeros((360, 640, 3), dtype=np.uint8)
    closeup = np.zeros((492, 528, 3), dtype=np.uint8)  # a menu close-up comes last
    answer = engine.beliefs([[game, game, game, closeup]], ["Make planks."], ["m"])[0]
    assert answer.graph.nodes[0].box == (0.0, 0.0, 320.0, 180.0)


def test_the_choose_history_reaches_the_prompt():
    from mcgnn.graphs import commands as cmd

    beliefs = prompts.parse_belief(BELIEF, 64, 36).graph
    engine = _engine("instruct", [_Done("}", [6])] * 2)
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)] * 4
    engine.commands(["Kill a sheep."] * 2, [beliefs] * 2, [frames] * 2, "choose",
                    histories=[[[cmd.Command("attack")]], []])  # fmt: skip
    with_history, first = (r["prompt"] for r in engine.llm.requests)
    assert "1 s ago: attack." in with_history
    assert "What you chose" not in first


def test_ask_sends_its_images_and_the_text_without_a_prefix():
    engine = _engine("instruct", [_Done("A B", [6])])
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    assert engine.ask([[image]], ["Read the codes."], "legibility", 50) == ["A B"]
    request = engine.llm.requests[0]
    assert len(request["multi_modal_data"]["image"]) == 1
    assert request["prompt"].endswith("Read the codes.<|im_start|>assistant\n" + ve.THINK_OFF)
    assert engine.llm.params["max_tokens"] == 50


def test_the_lines_format_prefills_asks_and_reads_lines():
    body = "n1 | subgoal | kill\nEDGES\nvision | shows | n1\nMEMORY\nseen a sheep"
    engine = _engine("instruct", [_Done(body, [6] * 10)], answer_format="lines")
    answer = _beliefs(engine)
    assert answer.valid
    assert answer.text == prompts.LINES_PREFIX + body
    assert engine.llm.requests[0]["prompt"].endswith(prompts.LINES_PREFIX)
    assert "Reply in exactly this form" in engine.llm.requests[0]["prompt"]
    assert answer.graph.edges == [("vision", "n1", "shows")]
    assert answer.memory == "seen a sheep"

    engine = _engine("instruct", [_Done("c1 | command | attack\nEDGES\nn1 | guides | c1", [6])],
                     answer_format="lines")  # fmt: skip
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)] * 3
    out = engine.commands(["Kill a sheep."], [answer.graph], [frames], "footage")[0]
    assert [n.text for n in out.graph.nodes] == ["attack"]
    assert "n1 | subgoal | kill" in engine.llm.requests[0]["prompt"]  # beliefs shown as lines


def test_paired_calls_send_the_same_requests_and_settings_as_separate_calls():
    from mcgnn.graphs import commands as cmd

    beliefs = prompts.parse_belief(BELIEF, 64, 36).graph
    body = BELIEF.removeprefix(prompts.BELIEF_PREFIX)
    command = '"nodes": [{"id": "c1", "type": "command", "text": "attack"}], "edges": []}'
    frames = [np.zeros((36, 64, 3), dtype=np.uint8)] * 3
    record = [[cmd.Command("attack", ())]]
    separate = _engine("instruct", [_Done(command, [6]), _Done(body, [6])])
    written = separate.commands(["Kill a sheep."], [beliefs], [frames], "footage", records=record)
    footage_request, footage_params = separate.llm.requests, separate.llm.params
    separate.llm.generations = [_Done(body, [6])]
    believed = separate.beliefs([frames], ["Kill a sheep."], ["m"])
    belief_request, belief_params = separate.llm.requests, separate.llm.params

    paired = _engine("instruct", [_Done(command, [6]), _Done(body, [6])])
    written2, believed2 = paired.footage_and_beliefs(
        ["Kill a sheep."], [beliefs], [frames], record, ["Kill a sheep."], [frames], ["m"]
    )
    assert paired.llm.requests == footage_request + belief_request  # one batch, same prompts
    assert paired.llm.params == [footage_params, belief_params]  # each its own settings
    assert written2[0].graph.to_json() == written[0].graph.to_json()
    assert believed2[0].graph.to_json() == believed[0].graph.to_json()
    assert believed2[0].memory == believed[0].memory
    assert paired.stats["footage"].calls == paired.stats["belief"].calls == 1
    assert ve.PAIRED in paired.stats  # the shared batch's wall time


def test_the_attention_backend_is_passed_only_when_asked_for(monkeypatch):
    import transformers

    built = []
    sys.modules["vllm"].LLM = lambda **kwargs: built.append(kwargs)  # type: ignore[attr-defined]
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_: _Processor())
    ve.VllmEngine("weights", decoding="instruct")
    ve.VllmEngine("weights", decoding="instruct", attention_backend="FLASH_ATTN")
    assert "attention_backend" not in built[0]  # the default: vLLM's own choice, as before
    assert built[1]["attention_backend"] == "FLASH_ATTN"
    assert {k: v for k, v in built[1].items() if k != "attention_backend"} == built[0]
