"""System 2 for E5 on vLLM: the two calls of ``mcgnn.graphs.prompts``, batched.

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
greedy. Every call's prompt and answer lengths, and whether it hit the token
limit, are kept in ``stats`` for cost projections.
"""

from __future__ import annotations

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
BELIEF_MAX_TOKENS = 1200  # a word-level graph plus up to 350 words of memory
COMMAND_MAX_TOKENS = 400


@dataclass
class CallStats:
    """Totals for one kind of call (``belief``, ``choose``, ``link``)."""

    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    truncated: int = 0  # answers that hit the token limit
    seconds: float = 0.0  # wall time of the batched generate calls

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
        }


@dataclass
class VllmEngine:
    """Qwen3.5 in vLLM, answering batches of belief and command calls.

    Args:
        model_dir: a local snapshot of the pinned revision.
        max_model_len: prompt plus answer tokens per call.
        gpu_memory_utilization: vLLM's share of the GPU.
    """

    model_dir: str
    max_model_len: int = 6144
    gpu_memory_utilization: float = 0.90
    stats: dict[str, CallStats] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Load the processor (chat template) and the model."""
        import os

        os.environ.update(NO_JIT_ENV)
        from transformers import AutoProcessor
        from vllm import LLM

        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        self.llm = LLM(
            model=self.model_dir,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            limit_mm_per_prompt={"image": 3},
            gpu_memory_utilization=self.gpu_memory_utilization,
            seed=0,
        )

    def render(self, messages: list[dict[str, Any]], prefix: str) -> str:
        """The prompt text: chat template, thinking off, answer prefilled with ``prefix``."""
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not text.endswith(THINK_OFF):
            raise RuntimeError(f"thinking is not switched off; prompt ends with {text[-40:]!r}")
        return text + prefix

    def _generate(self, kind: str, requests: list[dict[str, Any]], max_tokens: int) -> list[str]:
        """Greedy answers to ``requests`` (vLLM prompt dicts), in order; updates ``stats``."""
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        started = time.time()
        outputs = self.llm.generate(requests, params, use_tqdm=False)
        s = self.stats.setdefault(kind, CallStats())
        s.seconds += time.time() - started
        texts, n_out, n_cut = [], 0, 0
        for out in outputs:
            done = out.outputs[0]
            s.calls += 1
            s.prompt_tokens += len(out.prompt_token_ids or [])
            s.output_tokens += len(done.token_ids)
            n_out += len(done.token_ids)
            n_cut += done.finish_reason == "length"
            texts.append(done.text)
        s.truncated += n_cut
        # One line per batch, for watching a paid run live.
        print(
            "BATCH", kind, len(requests), f"{time.time() - started:.1f}s",
            f"out_mean={n_out / max(len(requests), 1):.0f}", f"truncated={n_cut}", flush=True,
        )  # fmt: skip
        return texts

    def beliefs(
        self,
        images: list[list[npt.NDArray[np.uint8]]],
        tasks: list[str],
        memories: list[str],
    ) -> list[prompts.BeliefAnswer]:
        """Belief calls, one per clip (``mcgnn.graphs.annotate.Engine``)."""
        from PIL import Image

        requests = []
        for frames, task, memory in zip(images, tasks, memories, strict=True):
            text = self.render(
                prompts.belief_messages(task, memory, len(frames)), prompts.BELIEF_PREFIX
            )
            pil = [Image.fromarray(f) for f in frames]
            requests.append({"prompt": text, "multi_modal_data": {"image": pil}})
        answers = self._generate("belief", requests, BELIEF_MAX_TOKENS)
        out = []
        for frames, answer in zip(images, answers, strict=True):
            h, w = frames[-1].shape[:2]
            out.append(prompts.parse_belief(prompts.BELIEF_PREFIX + answer, w, h))
        return out

    def commands(
        self,
        tasks: list[str],
        beliefs: list[Graph],
        given: list[list[cmd.Command] | None],
    ) -> list[prompts.CommandAnswer]:
        """Command calls (``given`` None chooses, else links); text only."""
        requests = [
            {"prompt": self.render(prompts.command_messages(t, b, g), prompts.COMMAND_PREFIX)}
            for t, b, g in zip(tasks, beliefs, given, strict=True)
        ]
        kind = "choose" if all(g is None for g in given) else "link"
        answers = self._generate(kind, requests, COMMAND_MAX_TOKENS)
        return [
            prompts.parse_command(prompts.COMMAND_PREFIX + a, b, g)
            for a, b, g in zip(answers, beliefs, given, strict=True)
        ]

    def stats_dict(self) -> dict[str, Any]:
        """``stats`` as JSON."""
        return {k: v.as_dict() for k, v in self.stats.items()}
