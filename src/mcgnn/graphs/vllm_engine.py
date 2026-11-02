"""System 2 for E5 on vLLM: the calls of ``mcgnn.graphs.prompts``, batched.

Why vLLM (features/system2-graph/e5-design.md, "Speed"): the Hugging Face path
runs Qwen3.5's Gated DeltaNet layers on a slow PyTorch fallback (``fla`` does
not import on the simulator image's Python 3.10), about 1.5 s per 3-frame call
at batch 3 on an L4. vLLM supports Qwen3.5 from 0.17.0, with its own kernels
and continuous batching, but needs a newer PyTorch than MineStudio allows, so
it runs in its own image (``mcgnn.modal_e5``). The same engine is meant to
serve the annotation of training clips and the evaluation, so both get the
same model, revision, prompt rendering, image preprocessing and decoding.

FlashInfer's top-k/top-p sampler is switched off (``VLLM_USE_FLASHINFER_SAMPLER=0``,
``vllm/envs.py`` in 0.30.0). FlashInfer compiles it on first use with
``nvcc``, which the image does not have; the first launch failed on it in
vLLM's warmup (2026-10-13). Decoding is greedy, so vLLM's PyTorch sampler
picks the same tokens. FlashInfer's Gated DeltaNet prefill kernel ran in
that launch's profiling pass without compiling, so it is left as chosen.

Prompts are rendered by Qwen's own chat template (``AutoProcessor``), thinking
off, with the answer prefilled by the call's prefix: the same text the
Hugging Face path builds (``mcgnn.system2.Watcher.watch_text``). Decoding is
one of ``DECODINGS`` (below). Every call's prompt and answer lengths, and
whether it hit the token limit, are kept in ``stats`` for cost projections.

**Decodings** (stage 1, 2026-10-13). Greedy decoding looped on 20% of belief
answers, repeating one node until the token limit; the user asked to try
the model card's two recommended set-ups (huggingface.co/Qwen/Qwen3.5-9B,
"Best Practices", general tasks), each as one change against greedy:

- ``instruct``: thinking off; temperature 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5 (the card's setting against endless repetitions);
- ``thinking``: thinking on; temperature 1.0, top_p 0.95, top_k 20,
  presence_penalty 1.5. The chat template opens ``<think>`` and Qwen closes
  it before answering, so the answer cannot be prefilled: it is parsed from
  the text after ``</think>``, and a reasoning that never closes is an
  invalid answer (counted in ``think_cut``). The reasoning is kept in the
  answer's raw text for review.

Sampled decodings use one fixed seed per request, so a rerun of the same
request gives the same answer.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mcgnn.graphs import prompts

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from mcgnn.graphs import commands as cmd
    from mcgnn.graphs.schema import Graph

# Read by vLLM's engine-core process, which inherits this process's environment
# when the engine starts it, so it is set before ``LLM(...)`` (module docstring).
NO_JIT_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
THINK_OFF = "<think>\n\n</think>\n\n"  # what enable_thinking=False puts before the answer
THINK_ON = "<think>\n"  # what enable_thinking=True ends the prompt with
THINK_END = "</think>"
BELIEF_MAX_TOKENS = 1200  # a word-level graph plus up to 300 words (about 500 tokens) of memory
# Stage 1 (2026-10-13): at 400, a fifth of command answers were cut off. None looped: Qwen
# often restates its beliefs before the commands, and the parser drops the restatement.
COMMAND_MAX_TOKENS = 1000
THINK_TOKENS = 3000  # added to every call's answer limit when thinking (reasoning budget)
SAMPLING_SEED = 0
PAIRED = "paired"  # stats key for the wall time of batches holding two kinds of call


@dataclass(frozen=True)
class Decoding:
    """How Qwen decodes (see the module docstring, "Decodings").

    ``top_k`` 0 considers every token (vLLM's convention). ``think_tokens``
    is added to each call's answer limit and to the model length.
    """

    thinking: bool
    temperature: float
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    think_tokens: int = 0


DECODINGS = {
    "greedy": Decoding(thinking=False, temperature=0.0),
    "instruct": Decoding(
        thinking=False, temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5
    ),
    "thinking": Decoding(
        thinking=True, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
        think_tokens=THINK_TOKENS,
    ),
}  # fmt: skip


@dataclass
class CallStats:
    """Totals for one kind of call (``belief``, ``choose``, ``link``)."""

    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    truncated: int = 0  # answers that hit the token limit
    seconds: float = 0.0  # wall time of the batched generate calls
    think_tokens: int = 0  # reasoning tokens, ``</think>`` included (thinking only)
    think_cut: int = 0  # reasoning that never closed: no answer (thinking only)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready totals with per-call means."""
        n = max(self.calls, 1)
        return {
            "calls": self.calls,
            "prompt_tokens_mean": round(self.prompt_tokens / n, 1),
            "output_tokens_mean": round(self.output_tokens / n, 1),
            "truncated": self.truncated,
            "seconds": round(self.seconds, 2),
            "seconds_per_call": round(self.seconds / n, 4),
            "think_tokens_mean": round(self.think_tokens / n, 1),
            "think_cut": self.think_cut,
        }


@dataclass
class VllmEngine:
    """Qwen3.5 in vLLM, answering batches of belief and command calls.

    Args:
        model_dir: a local snapshot of the pinned revision.
        decoding: a key of ``DECODINGS``.
        answer_format: how Qwen writes its graphs, one of ``prompts.ANSWER_FORMATS``
            ("json", the default and preserved baseline; "lines", an option
            under comparison).
        max_model_len: prompt plus answer tokens per call, before the
            decoding's ``think_tokens`` are added.
        gpu_memory_utilization: vLLM's share of the GPU.
        attention_backend: vLLM's attention backend by name ("FLASH_ATTN"), or
            None to let vLLM choose (the default; on the H100 it chooses
            FlashAttention). On a B200 vLLM chooses FlashInfer's TRT-LLM
            kernels, which compile on first use with ``nvcc``, absent from
            the image (the first B200 launch failed on it, 2026-10-14).
    """

    model_dir: str
    decoding: str = "greedy"
    answer_format: str = "json"
    max_model_len: int = 6144
    gpu_memory_utilization: float = 0.90
    attention_backend: str | None = None
    stats: dict[str, CallStats] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Load the processor (chat template) and the model."""
        import os

        os.environ.update(NO_JIT_ENV)
        from transformers import AutoProcessor
        from vllm import LLM

        self.settings = DECODINGS[self.decoding]
        if self.answer_format not in prompts.ANSWER_FORMATS:
            raise ValueError(f"unknown answer format {self.answer_format!r}")
        self.belief_prefix, self.command_prefix = prompts.PREFIXES[self.answer_format]
        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        self.think_end_id = self.processor.tokenizer.convert_tokens_to_ids(THINK_END)
        self.llm = LLM(
            model=self.model_dir,
            dtype="bfloat16",
            max_model_len=self.max_model_len + self.settings.think_tokens,
            limit_mm_per_prompt={"image": 6},  # the footage call's frames (annotate.py)
            gpu_memory_utilization=self.gpu_memory_utilization,
            seed=0,
            # Only when set, so the default engine is built exactly as before.
            **({"attention_backend": self.attention_backend} if self.attention_backend else {}),
        )

    def render(self, messages: list[dict[str, Any]], prefix: str) -> str:
        """The prompt text from the chat template.

        Thinking off: the answer is prefilled with ``prefix``. Thinking on: the
        prompt ends with the opened ``<think>``, and nothing is prefilled.
        """
        thinking = self.settings.thinking
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        expected = THINK_ON if thinking else THINK_OFF
        if not text.endswith(expected):
            raise RuntimeError(f"expected the prompt to end with {expected!r}: {text[-40:]!r}")
        return text if thinking else text + prefix

    def _generate(
        self, kind: str, requests: list[dict[str, Any]], max_tokens: int
    ) -> list[tuple[str, str]]:
        """``(answer, raw)`` per request (vLLM prompt dicts), in order; updates ``stats``.

        ``answer`` is the text to parse: everything generated when thinking is
        off; the text after ``</think>`` when it is on ("" if the reasoning
        never closed). ``raw`` is everything generated.
        """
        return self._generate_parts([(kind, requests, max_tokens)])[0]

    def _generate_parts(
        self, parts: list[tuple[str, list[dict[str, Any]], int]]
    ) -> list[list[tuple[str, str]]]:
        """Several kinds of call in one vLLM batch: ``(kind, requests, max_tokens)`` each.

        Returns each part's ``(answer, raw)`` list, in order. With one part
        this is one ``generate`` call with one ``SamplingParams``, as before
        the paired calls existed. With several, each request gets its part's
        settings; calls and tokens are counted under each part's kind and the
        batch's wall time under ``PAIRED`` (one batch cannot be split by kind).
        """
        from vllm import SamplingParams

        d = self.settings

        def params(max_tokens: int) -> Any:
            return SamplingParams(
                temperature=d.temperature,
                top_p=d.top_p,
                top_k=d.top_k,
                presence_penalty=d.presence_penalty,
                seed=SAMPLING_SEED if d.temperature > 0 else None,
                max_tokens=max_tokens + d.think_tokens,
            )

        requests = [r for _, part, _ in parts for r in part]
        if len(parts) == 1:
            sampling: Any = params(parts[0][2])
        else:
            sampling = [params(limit) for _, part, limit in parts for _ in part]
        started = time.time()
        outputs = self.llm.generate(requests, sampling, use_tqdm=False)
        elapsed = time.time() - started
        timed = parts[0][0] if len(parts) == 1 else PAIRED
        self.stats.setdefault(timed, CallStats()).seconds += elapsed
        answers: list[list[tuple[str, str]]] = []
        notes = []
        position = 0
        for kind, part, _ in parts:
            s = self.stats.setdefault(kind, CallStats())
            texts, n_out, n_cut, n_think_cut = [], 0, 0, 0
            for out in outputs[position : position + len(part)]:
                done = out.outputs[0]
                s.calls += 1
                s.prompt_tokens += len(out.prompt_token_ids or [])
                s.output_tokens += len(done.token_ids)
                n_out += len(done.token_ids)
                n_cut += done.finish_reason == "length"
                answer = done.text
                if d.thinking:
                    ids = list(done.token_ids)
                    if self.think_end_id in ids:
                        s.think_tokens += ids.index(self.think_end_id) + 1
                        answer = done.text.split(THINK_END, 1)[1]
                    else:
                        s.think_tokens += len(ids)
                        n_think_cut += 1
                        answer = ""
                texts.append((answer, done.text))
            s.truncated += n_cut
            s.think_cut += n_think_cut
            position += len(part)
            answers.append(texts)
            notes.append(
                [kind, len(part), f"out_mean={n_out / max(len(part), 1):.0f}",
                 f"truncated={n_cut}", *([f"think_cut={n_think_cut}"] if d.thinking else [])]
            )  # fmt: skip
        # One line per batch, for watching a paid run live.
        if len(parts) == 1:
            kind, n, *rest = notes[0]
            print("BATCH", kind, n, f"{elapsed:.1f}s", *rest, flush=True)
        else:
            print("BATCH", PAIRED, f"{elapsed:.1f}s", *[" ".join(map(str, n)) for n in notes],
                  flush=True)  # fmt: skip
        return answers

    def _prefix(self, prefix: str) -> str:
        """What was prefilled before the generated answer ("" when thinking)."""
        return "" if self.settings.thinking else prefix

    def _belief_requests(
        self,
        images: list[list[npt.NDArray[np.uint8]]],
        tasks: list[str],
        memories: list[str],
    ) -> list[dict[str, Any]]:
        from PIL import Image

        requests = []
        for frames, task, memory in zip(images, tasks, memories, strict=True):
            messages = prompts.belief_messages(task, memory, len(frames), self.answer_format)
            text = self.render(messages, self.belief_prefix)
            pil = [Image.fromarray(f) for f in frames]
            requests.append({"prompt": text, "multi_modal_data": {"image": pil}})
        return requests

    def _read_beliefs(
        self, images: list[list[npt.NDArray[np.uint8]]], answers: list[tuple[str, str]]
    ) -> list[prompts.BeliefAnswer]:
        prefix = self._prefix(self.belief_prefix)
        out = []
        for frames, (answer, raw) in zip(images, answers, strict=True):
            h, w = frames[0].shape[:2]  # a game frame: a menu close-up may come last
            parsed = prompts.parse_belief(prefix + answer, w, h, self.answer_format)
            out.append(dataclasses.replace(parsed, text=prefix + raw))
        return out

    def beliefs(
        self,
        images: list[list[npt.NDArray[np.uint8]]],
        tasks: list[str],
        memories: list[str],
    ) -> list[prompts.BeliefAnswer]:
        """Belief calls, one per clip (``mcgnn.graphs.annotate.Engine``)."""
        requests = self._belief_requests(images, tasks, memories)
        return self._read_beliefs(images, self._generate("belief", requests, BELIEF_MAX_TOKENS))

    def _command_requests(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        mode: str,
        records: list[list[cmd.Command] | None] | None,
        histories: list[list[list[cmd.Command]]] | None,
    ) -> list[dict[str, Any]]:
        from PIL import Image

        requests = []
        per_clip = records if records is not None else [None] * len(tasks)
        earlier = histories if histories is not None else [[] for _ in tasks]
        for task, belief, frames, record, history in zip(
            tasks, beliefs, images, per_clip, earlier, strict=True
        ):
            messages = prompts.command_messages(
                task, belief, mode, len(frames), record, history, self.answer_format
            )
            text = self.render(messages, self.command_prefix)
            pil = [Image.fromarray(f) for f in frames]
            requests.append({"prompt": text, "multi_modal_data": {"image": pil}})
        return requests

    def _read_commands(
        self, beliefs: list[Graph], answers: list[tuple[str, str]]
    ) -> list[prompts.CommandAnswer]:
        prefix = self._prefix(self.command_prefix)
        return [
            dataclasses.replace(
                prompts.parse_command(prefix + a, b, self.answer_format), text=prefix + raw
            )
            for (a, raw), b in zip(answers, beliefs, strict=True)
        ]

    def commands(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        mode: str,
        kind: str | None = None,
        records: list[list[cmd.Command] | None] | None = None,
        histories: list[list[list[cmd.Command]]] | None = None,
    ) -> list[prompts.CommandAnswer]:
        """Command calls in ``mode`` (``prompts.COMMAND_MODES``), one per clip.

        Statistics are kept under ``kind`` (default: ``mode``). ``records``: per
        clip, the game's record for the footage call; ``histories``: per clip,
        the choose call's earlier commands (both ``prompts.command_text``).
        """
        requests = self._command_requests(tasks, beliefs, images, mode, records, histories)
        answers = self._generate(kind or mode, requests, COMMAND_MAX_TOKENS)
        return self._read_commands(beliefs, answers)

    def footage_and_beliefs(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        images: list[list[npt.NDArray[np.uint8]]],
        records: list[list[cmd.Command] | None],
        next_tasks: list[str],
        next_images: list[list[npt.NDArray[np.uint8]]],
        next_memories: list[str],
    ) -> tuple[list[prompts.CommandAnswer], list[prompts.BeliefAnswer]]:
        """One tick's footage calls and the next tick's belief calls, in one batch.

        Exactly the requests ``commands(..., "footage", records=records)`` and
        ``beliefs(next_images, next_tasks, next_memories)`` would send, with
        the same settings; only the batch they share differs, so the GPU is
        kept full while either kind's longest answers finish (e5-spec.md,
        "Data and staged generation": scheduling, same in distribution).
        """
        footage = self._command_requests(tasks, beliefs, images, "footage", records, None)
        believe = self._belief_requests(next_images, next_tasks, next_memories)
        written, believed = self._generate_parts(
            [("footage", footage, COMMAND_MAX_TOKENS), ("belief", believe, BELIEF_MAX_TOKENS)]
        )
        return self._read_commands(beliefs, written), self._read_beliefs(next_images, believed)

    def ask(
        self,
        images: list[list[npt.NDArray[np.uint8]]],
        texts: list[str],
        kind: str,
        max_tokens: int,
    ) -> list[str]:
        """Plain questions: per request its images, then its text; the answers, in order.

        For probes (``mcgnn.graphs.legibility``), with the same model, chat
        template and decoding as the annotation calls; nothing is prefilled.
        """
        from PIL import Image

        requests = []
        for frames, text in zip(images, texts, strict=True):
            content: list[dict[str, Any]] = [{"type": "image"} for _ in frames]
            content.append({"type": "text", "text": text})
            prompt = self.render([{"role": "user", "content": content}], "")
            pil = [Image.fromarray(f) for f in frames]
            requests.append({"prompt": prompt, "multi_modal_data": {"image": pil}})
        return [answer for answer, _ in self._generate(kind, requests, max_tokens)]

    def stats_dict(self) -> dict[str, Any]:
        """``stats`` as JSON."""
        return {k: v.as_dict() for k, v in self.stats.items()}
