"""System 2: Qwen3.5 points at the task's targets in one Minecraft frame (features/system2-graph).

Used twice, through the same code: by the pointing probe (E2,
``scripts/modal_qwen_probe.py``) and by the online agent (E3), which calls
``Pointer.point`` every System 2 tick. Each call is **causal**: the current
frame and the task only, no history.

The model answers with one JSON object::

    {"entity": {"label": "sheep", "point_2d": [x, y]} | null,
     "clicks": [{"label": "oak planks", "point_2d": [x, y]}, ...]}

- ``entity``: the thing in the world to go to or attack next (or null);
- ``clicks``: if a menu is open, the next mouse clicks (at most
  ``MAX_CLICKS``), in order; otherwise empty.

**Coordinates.** Qwen3-VL changed the grounding convention from Qwen2.5-VL's
absolute pixels to **relative coordinates from 0 to 1000** on each axis,
independent of the resized image (QwenLM/Qwen3-VL ``cookbooks/2d_grounding.ipynb``,
commit 0dcc180: "relative coordinates ranging from 0 to 1000", rescaled with
``x / 1000 * width``). ms-swift's best-practice guide states the same for
Qwen3.5 ("Qwen3.5's bbox output uses normalized relative coordinates with a
scale of 1000"; ``docs/source_en/BestPractices/Qwen3_8-Best-Practice.md``,
commit c5f907b). The Qwen3.5 model card itself gives no convention. The
prompt states this convention too, and ``to_frame_px`` maps it to pixels of
the frame given (640×360 for this project), the unit of the targets.

**Thinking off.** Qwen3.5 thinks by default and has no ``/no_think`` soft
switch; the chat template's ``enable_thinking=False`` instead opens the
answer with an empty ``<think></think>`` block (``THINK_OFF``) (model card; chat
template of the pinned revisions). ``Pointer`` checks that the rendered
prompt contains it.

**Forcing JSON.** transformers' ``generate`` has no JSON-schema constrained
decoding without an extra library (outlines, xgrammar), so the answer is
*prefilled* with ``ANSWER_PREFIX`` (the model continues an object that has
already started), decoding is greedy, and ``parse_answer``
validates the schema; invalid answers are counted, never repaired into
points.

Importing this module is cheap: torch, transformers and PIL are imported
inside the functions that need them.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

COORD_SCALE = 1000.0  # Qwen3-VL / Qwen3.5 relative grounding coordinates span [0, 1000]
MAX_CLICKS = 3  # = TargetConfig.max_targets: System 2 supplies at most three menu clicks
ANSWER_PREFIX = '{"entity":'  # prefilled start of the assistant's answer
THINK_OFF = "<think>\n\n</think>\n\n"  # what enable_thinking=False puts before the answer
# Pinned Hub commits (checked 2026-10-12); the probe and the online agent load these.
PINNED_REVISIONS = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}


def snapshot_dir(root: str, model_id: str, revision: str) -> str:
    """Where a model snapshot is cached under ``root`` (the layout the E2 probe writes)."""
    return f"{root}/{model_id.replace('/', '--')}--{revision}"


def cache_snapshot(root: str, model_id: str, revision: str) -> tuple[Path, dict[str, Any]]:
    """Download ``model_id`` at ``revision`` into ``snapshot_dir``'s layout, once.

    Returns the snapshot directory and its manifest. ``.complete`` is written
    last, and only after every file the Hub lists for that revision is on disk
    at its listed size (bytes), so a download that stopped part way is never
    taken for a whole one: every reader (``modal_e5``, ``stages.evaluate``,
    Colab) checks only that the marker exists. The manifest (repo, revision,
    file count, bytes, seconds) is the marker's contents. An existing marker
    returns at once, without contacting the Hub.
    """
    from huggingface_hub import HfApi, snapshot_download

    target = Path(snapshot_dir(root, model_id, revision))
    done = target / ".complete"
    if done.exists():
        return target, {"cached": True, **_read_manifest(done)}
    started = time.time()
    info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
    expected = {s.rfilename: s.size for s in info.siblings}
    snapshot_download(model_id, revision=revision, local_dir=target)
    problems = []
    for name, size in sorted(expected.items()):
        path = target / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif size is not None and path.stat().st_size != size:
            problems.append(f"{name}: {path.stat().st_size} bytes, expected {size}")
    if problems:
        raise RuntimeError(f"incomplete snapshot of {model_id}@{revision}: {problems}")
    manifest = {
        "repo": model_id,
        "revision": revision,
        "files": len(expected),
        "bytes": sum(size or 0 for size in expected.values()),
        "seconds": round(time.time() - started, 1),
    }
    done.write_text(json.dumps(manifest))
    return target, {"cached": False, **manifest}


def _read_manifest(done: Path) -> dict[str, Any]:
    """A ``.complete`` marker's manifest; older markers are empty or hold less."""
    try:
        loaded = json.loads(done.read_text() or "{}")
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


MAX_NEW_TOKENS = 128  # an answer with three labelled clicks is about 80 tokens

# Iterative Narrowing (Nguyen, arXiv 2411.13591; code ant-8/GUI-Grounding-via-
# Iterative-Narrowing): after the first answer, the window halves around the
# predicted point (width and height, for landscape images) and the model points
# again inside it, n = 3 predictions in all. Our frames are only 640 x 360, so
# unlike the paper each crop is upscaled back to 640 x 360 (nearest neighbour, to
# keep Minecraft's pixel edges) before it is shown; otherwise the last crop would
# be a 160 x 90 image of a few vision tokens.
NARROW_ROUNDS = 2
REFINE_PROMPT = """This is a zoomed-in part of a first-person Minecraft (Java Edition) \
screenshot. Point to: {query}.

Reply with one JSON object and nothing else: {{"point_2d": [x, y]}}, with coordinates \
relative to this image: x from 0 (left edge) to 1000 (right edge), y from 0 (top edge) \
to 1000 (bottom edge)."""
REFINE_PREFIX = '{"point_2d":'
# Referring-expression grounding (E2b, E3): the first prediction, on the whole frame,
# with the same instructions as a narrowing round. Unlike a narrowing round (whose
# crop was chosen around the object), the whole frame may not show the object at all,
# so the model may answer null. Without that option it had to point at something
# else, and the agent re-seeded its target there, discarding the tracker's bearing to
# the real object (E3, 2026-10-12).
GROUND_PROMPT = (
    REFINE_PROMPT.replace(
        "This is a zoomed-in part of a first-person Minecraft (Java Edition) screenshot.",
        "This is a first-person screenshot from Minecraft (Java Edition).",
    )
    + """ If there is no {query} in the image, reply {{"point_2d": null}}."""
)
Window = tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels


def narrow_window(window: Window, point: tuple[float, float], width: int, height: int) -> Window:
    """Half the window's width and height, centred on ``point``, shifted inside the frame.

    As the paper's ``region_traverser.py``: a window that crosses an edge is
    moved back inside rather than cut.
    """
    x1, y1, x2, y2 = window
    w, h = (x2 - x1) / 2, (y2 - y1) / 2
    nx1 = min(max(point[0] - w / 2, 0.0), width - w)
    ny1 = min(max(point[1] - h / 2, 0.0), height - h)
    return nx1, ny1, nx1 + w, ny1 + h


def crop_upscaled(frame: npt.NDArray[np.uint8], window: Window) -> npt.NDArray[np.uint8]:
    """The window of ``(H, W, 3)`` ``frame``, resized back to ``(H, W, 3)`` (nearest)."""
    from PIL import Image

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = window
    crop = Image.fromarray(frame, mode="RGB").crop((round(x1), round(y1), round(x2), round(y2)))
    return np.asarray(crop.resize((w, h), Image.Resampling.NEAREST))


# Event keys of the evaluation tasks (mcgnn.evaluation.tasks), as the player's goal.
TASK_TEXT = {
    "kill_entity:sheep": "kill a sheep",
    "craft_item:crafting_table": "craft a crafting table",
}

PROMPT = """This is a first-person screenshot from Minecraft (Java Edition). \
The crosshair is at the centre of the image. Your task: {task}.

Reply with one JSON object and nothing else, in this format:
{{"entity": {{"label": "<what it is>", "point_2d": [x, y]}} or null, \
"clicks": [{{"label": "<what to click>", "point_2d": [x, y]}}, ...]}}

- "entity": the one thing in the world you should go to, look at or attack next \
for the task, if you can see it in the image; otherwise null.
- "clicks": if an inventory, crafting or other menu is open, the next places to \
click with the mouse to make progress on the task, in order (at most {max_clicks}); \
otherwise [].
- Coordinates are relative to the image: x from 0 (left edge) to 1000 (right edge), \
y from 0 (top edge) to 1000 (bottom edge)."""


def task_text(event_key: str) -> str:
    """The task in words for a GameWAM event key, e.g. ``kill_entity:sheep`` → "kill a sheep"."""
    if event_key in TASK_TEXT:
        return TASK_TEXT[event_key]
    family, _, item = event_key.partition(":")
    thing = item.replace("_", " ")
    verbs = {"kill_entity": "kill a", "craft_item": "craft", "mine_block": "mine"}
    if family not in verbs or not thing:
        raise ValueError(f"no task text for event key {event_key!r}")
    return f"{verbs[family]} {thing}"


def build_messages(frame: npt.NDArray[np.uint8], task: str) -> list[dict[str, Any]]:
    """The chat for one call: the current frame, then the instructions.

    Args:
        frame: ``(H, W, 3)`` uint8 RGB, the frame as the agent sees it.
        task: the task in words (``task_text``).

    Returns:
        A one-message conversation in the transformers chat format; the image
        is a PIL image, which the processor resizes itself.
    """
    from PIL import Image

    image = Image.fromarray(frame, mode="RGB")
    text = PROMPT.format(task=task, max_clicks=MAX_CLICKS)
    return [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": text}],
        }
    ]


def to_frame_px(point: tuple[float, float], width: int, height: int) -> tuple[float, float]:
    """Relative ``[0, 1000]`` model coordinates → pixels of a ``width`` × ``height`` frame.

    Points outside the range are clamped to the frame's edge.
    """
    x = min(max(point[0], 0.0), COORD_SCALE) / COORD_SCALE * width
    y = min(max(point[1], 0.0), COORD_SCALE) / COORD_SCALE * height
    return x, y


@dataclass
class Answer:
    """One parsed model answer, with points in frame pixels.

    ``valid`` is False when the text is not one JSON object of the expected
    schema; then ``entity`` is None, ``clicks`` is empty and ``error`` says why.
    ``clamped`` counts coordinates that fell outside ``[0, 1000]``.
    """

    valid: bool
    entity: tuple[float, float] | None = None
    clicks: list[tuple[float, float]] = field(default_factory=list)
    entity_label: str | None = None
    click_labels: list[str | None] = field(default_factory=list)
    error: str | None = None
    clamped: int = 0


def _number(value: Any) -> float:
    """A JSON coordinate (a number, or a numeric string as Qwen2.5-VL sometimes wrote)."""
    if isinstance(value, bool):
        raise ValueError("a boolean is not a coordinate")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("coordinate is not finite")
    return out


def _point(item: Any) -> tuple[float, float]:
    """``{"point_2d": [x, y]}``, ``{"point": [x, y]}`` or a bare ``[x, y]`` → ``(x, y)``."""
    if isinstance(item, dict):
        key = "point_2d" if "point_2d" in item else "point"
        if key not in item:
            raise ValueError("no point_2d")
        item = item[key]
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        raise ValueError("a point must be [x, y]")
    return _number(item[0]), _number(item[1])


def _first_object(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` (markdown fences and trailing text ignored)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def parse_answer(text: str, width: int, height: int) -> Answer:
    """Parse a full answer (``ANSWER_PREFIX`` + generated text) into frame pixels.

    Args:
        text: the answer, including the prefilled ``ANSWER_PREFIX``.
        width: width in pixels of the frame the points refer to (640 here).
        height: its height in pixels (360 here).

    Returns:
        An ``Answer``; ``valid`` only if the object has both keys, ``entity``
        is null or holds a point, and ``clicks`` is a list of points. Extra
        clicks beyond ``MAX_CLICKS`` are dropped (not an error).
    """
    try:
        obj = _first_object(text)
        if "entity" not in obj or "clicks" not in obj:
            raise ValueError("missing 'entity' or 'clicks'")
        raw: list[tuple[float, float]] = []
        entity, label = obj["entity"], None
        if entity is not None:
            raw.append(_point(entity))
            label = str(entity.get("label")) if isinstance(entity, dict) else None
        if not isinstance(obj["clicks"], list):
            raise ValueError("'clicks' is not a list")
        raw += [_point(c) for c in obj["clicks"][:MAX_CLICKS]]
        click_labels = [
            str(c["label"]) if isinstance(c, dict) and "label" in c else None
            for c in obj["clicks"][:MAX_CLICKS]
        ]
    except (ValueError, TypeError, KeyError, AttributeError) as e:  # json errors are ValueErrors
        return Answer(valid=False, error=f"{type(e).__name__}: {e}"[:200])
    clamped = sum(not (0 <= v <= COORD_SCALE) for p in raw for v in p)
    px = [to_frame_px(p, width, height) for p in raw]
    has_entity = obj["entity"] is not None
    return Answer(
        valid=True,
        entity=px[0] if has_entity else None,
        clicks=px[1:] if has_entity else px,
        entity_label=label,
        click_labels=click_labels,
        clamped=clamped,
    )


@dataclass
class Generation:
    """One raw model call's output, for the probe's bookkeeping."""

    text: str  # ANSWER_PREFIX + the generated text (special tokens removed)
    answer: Answer
    n_input_tokens: int  # prompt tokens, image tokens included (padding excluded)
    n_output_tokens: int  # generated tokens up to and including the stop token
    truncated: bool  # hit max_new_tokens without a stop token


def linear_attention_backend(device: str) -> str:
    """Make sure transformers can use flash-linear-attention, else fall back to PyTorch.

    Qwen3.5's Gated DeltaNet layers call ``fla``'s Triton kernels when the
    package imports (transformers ``use_kernel_func_from_hub_with_fallback``),
    and otherwise a reference PyTorch implementation that transformers warns
    is much slower. A Triton kernel that fails at run time (no C compiler, an
    unsupported GPU) would crash every call, so it is tried once on a tiny
    input first. On failure ``fla`` is hidden from the import system, so the
    reference path is used. Must run before the Qwen3.5 modeling module is
    imported (the choice is made at import).

    Returns:
        ``"fla <version>"`` or ``"torch reference (<reason>)"``.
    """
    if not device.startswith("cuda"):
        sys.modules["fla"] = None  # type: ignore[assignment]  # Triton kernels need CUDA
        return "torch reference (no CUDA)"
    try:
        import torch
        from fla import __version__ as fla_version
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        gen = torch.Generator(device=device).manual_seed(0)
        b, t, h, d = 1, 16, 2, 64  # [B, T, H, K] layout
        q, k, v = (
            torch.randn(b, t, h, d, device=device, generator=gen, dtype=torch.bfloat16)
            for _ in range(3)
        )
        g = -torch.rand(b, t, h, device=device, generator=gen)  # log decay, negative
        beta = torch.rand(b, t, h, device=device, generator=gen, dtype=torch.bfloat16)
        out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError("non-finite output")
        return f"fla {fla_version}"
    except Exception as e:  # any failure means: use the reference implementation
        for name in [m for m in sys.modules if m == "fla" or m.startswith("fla.")]:
            del sys.modules[name]
        sys.modules["fla"] = None  # type: ignore[assignment]  # makes `import fla` fail
        return f"torch reference ({type(e).__name__}: {str(e)[:120]})"


class Pointer:
    """Qwen3.5 as System 2: loaded once, then batched, greedy ``point`` calls.

    Args:
        model_id: Hugging Face repository, e.g. ``"Qwen/Qwen3.5-4B"``.
        revision: the commit hash to load (pinned for reproducibility).
        device: ``"cuda"`` (or ``"cpu"`` for tests with tiny models).
        weights_dir: a local snapshot of ``model_id`` at ``revision`` to load
            instead of the Hub (e.g. on the Modal Volume).
        max_new_tokens: generation budget per answer.
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str = "cuda",
        *,
        weights_dir: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ):
        """Load the processor and the model (bf16, eval mode) onto ``device``."""
        self.linear_attention = linear_attention_backend(device)
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        source = weights_dir or model_id
        pinned = {} if weights_dir else {"revision": revision}
        processor = AutoProcessor.from_pretrained(source, **pinned)
        # Moved with .to(): device_map= needs the accelerate package, which the
        # image does not have (the first E2 launch failed on it, 2026-10-12).
        model = AutoModelForImageTextToText.from_pretrained(
            source, dtype=torch.bfloat16, attn_implementation="sdpa", **pinned
        ).to(device)
        self._setup(model, processor, device, max_new_tokens)
        self.model_id, self.revision = model_id, revision

    @classmethod
    def from_loaded(
        cls, model: Any, processor: Any, device: str, max_new_tokens: int = MAX_NEW_TOKENS
    ) -> Pointer:
        """Wrap an already loaded model and processor (tests use a tiny random model)."""
        self = cls.__new__(cls)
        self.linear_attention = "as loaded"
        self._setup(model, processor, device, max_new_tokens)
        self.model_id, self.revision = type(model).__name__, "local"
        return self

    def _setup(self, model: Any, processor: Any, device: str, max_new_tokens: int) -> None:
        tok = processor.tokenizer
        self.model = model.eval()
        self.processor = processor
        self.device = device
        self.max_new_tokens = max_new_tokens
        # The pinned revisions ship no generation_config.json, and config.json's
        # eos_token_id is <|endoftext|>; a chat answer ends with <|im_end|>
        # (the tokenizer's eos_token). Both stop generation, explicitly.
        stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        self.stop_ids = sorted(int(i) for i in stop if i is not None and i >= 0)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else self.stop_ids[0])

    def prompt_text(self, frame: npt.NDArray[np.uint8], event_key: str) -> str:
        """The rendered prompt for one call (image placeholder unexpanded), answer prefilled."""
        text = self.processor.apply_chat_template(
            build_messages(frame, task_text(event_key)),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not text.endswith(THINK_OFF):  # the template ignored enable_thinking=False
            raise RuntimeError(f"thinking is not switched off; prompt ends with {text[-40:]!r}")
        return text + ANSWER_PREFIX

    def refine_text(self, query: str, prompt: str = REFINE_PROMPT) -> str:
        """The rendered prompt of one narrowing round (or ``GROUND_PROMPT``), answer prefilled."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt.format(query=query)},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not text.endswith(THINK_OFF):
            raise RuntimeError(f"thinking is not switched off; prompt ends with {text[-40:]!r}")
        return text + REFINE_PREFIX

    def _complete(self, texts: list[str], frames: list[Any]) -> list[tuple[str, int, int, bool]]:
        """Batched greedy completion: per prompt (text, input tokens, output tokens, truncated).

        ``frames``: per prompt, one ``(H, W, 3)`` uint8 frame, or a list of
        them (in the order of the prompt's image placeholders).
        """
        import torch
        from PIL import Image

        images = [
            [Image.fromarray(f, mode="RGB") for f in (fs if isinstance(fs, list) else [fs])]
            for fs in frames
        ]
        inputs = self.processor(
            text=texts, images=images, padding=True, padding_side="left", return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # greedy
                eos_token_id=self.stop_ids,
                pad_token_id=self.pad_id,
            )
        new = out[:, inputs["input_ids"].shape[1] :].cpu()  # (B, T_new) generated ids
        n_in = inputs["attention_mask"].sum(1).cpu()  # (B,) prompt tokens without padding
        results = []
        for b in range(len(texts)):
            ids = new[b].tolist()
            stops = [i for i, t in enumerate(ids) if t in self.stop_ids]
            n_out = stops[0] + 1 if stops else len(ids)
            text = self.processor.tokenizer.decode(ids[:n_out], skip_special_tokens=True)
            results.append((text, int(n_in[b]), n_out, not stops))
        return results

    def refine(
        self,
        frames: list[npt.NDArray[np.uint8]],
        queries: list[str],
        points: list[tuple[float, float]],
        rounds: int = NARROW_ROUNDS,
        history: list[list[tuple[float, float]]] | None = None,
    ) -> list[tuple[float, float]]:
        """Iterative Narrowing of ``points`` (frame pixels): ``rounds`` zoom-and-repoint steps.

        A round whose answer does not parse keeps that item's previous point
        and stops refining it. If ``history`` is given, the points after each
        round are appended to it (``rounds`` lists of ``len(frames)`` points).
        """
        h, w = frames[0].shape[:2]
        windows: list[Window] = [(0.0, 0.0, float(w), float(h)) for _ in frames]
        current = list(points)
        active = list(range(len(frames)))
        for _ in range(rounds):
            if not active:
                if history is not None:
                    history.append(list(current))
                continue
            windows = [
                narrow_window(windows[i], current[i], w, h) if i in active else windows[i]
                for i in range(len(frames))
            ]
            crops = [crop_upscaled(frames[i], windows[i]) for i in active]
            texts = [self.refine_text(queries[i]) for i in active]
            still = []
            for i, (text, *_rest) in zip(active, self._complete(texts, crops), strict=True):
                try:
                    x, y = _point(_first_object(REFINE_PREFIX + text))
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                x1, y1, x2, y2 = windows[i]
                # Relative [0, 1000] in the window → frame pixels.
                rx = min(max(x, 0.0), COORD_SCALE) / COORD_SCALE
                ry = min(max(y, 0.0), COORD_SCALE) / COORD_SCALE
                current[i] = (x1 + rx * (x2 - x1), y1 + ry * (y2 - y1))
                still.append(i)
            active = still
            if history is not None:
                history.append(list(current))
        return current

    def ground(
        self,
        frames: list[npt.NDArray[np.uint8]],
        queries: list[str],
        rounds: int = NARROW_ROUNDS,
    ) -> list[list[tuple[float, float] | None]]:
        """Point at a described object (``GROUND_PROMPT``), then narrow ``rounds`` times.

        Args:
            frames: ``B`` frames, each ``(H, W, 3)`` uint8 RGB.
            queries: ``B`` referring expressions, e.g. "a sheep".
            rounds: narrowing rounds after the first prediction.

        Returns:
            Per frame, ``rounds + 1`` points in frame pixels: the first
            prediction, then the point after each narrowing round. A first
            answer of null ("not in the image") or one that does not parse
            gives ``None`` for every round.
        """
        h, w = frames[0].shape[:2]
        texts = [self.refine_text(q, GROUND_PROMPT) for q in queries]
        first: list[tuple[float, float] | None] = []
        for text, *_rest in self._complete(texts, frames):
            try:
                answer = _first_object(REFINE_PREFIX + text)
                if answer.get("point_2d", ...) is None:  # "not in the image"
                    first.append(None)
                    continue
                x, y = _point(answer)
                first.append(to_frame_px((x, y), w, h))
            except (ValueError, TypeError, KeyError, AttributeError):
                first.append(None)  # unparsable: also no point
        ok = [i for i, p in enumerate(first) if p is not None]
        out: list[list[tuple[float, float] | None]] = [[p] for p in first]
        if ok and rounds:
            history: list[list[tuple[float, float]]] = []
            self.refine(
                [frames[i] for i in ok],
                [queries[i] for i in ok],
                [first[i] for i in ok],  # type: ignore[misc]  # not None by construction
                rounds,
                history,
            )
            for r in range(rounds):
                for j, i in enumerate(ok):
                    out[i].append(history[r][j])
        for i in range(len(frames)):
            if first[i] is None:
                out[i] += [None] * rounds
        return out

    def narrow(
        self,
        frames: list[npt.NDArray[np.uint8]],
        event_keys: list[str],
        gens: list[Generation],
        rounds: int = NARROW_ROUNDS,
    ) -> None:
        """Refine each answer's entity and first click by Iterative Narrowing, in place.

        The query of each refinement is the label the model gave in its first
        answer (the task's object, or "the next place to click", if it gave none).
        """
        items: list[tuple[int, str, str, tuple[float, float]]] = []  # (frame, kind, query, point)
        for b, g in enumerate(gens):
            a = g.answer
            if a.entity is not None:
                items.append((b, "entity", a.entity_label or task_text(event_keys[b]), a.entity))
            if a.clicks:
                label = a.click_labels[0] if a.click_labels else None
                items.append((b, "click", label or "the next place to click", a.clicks[0]))
        if not items:
            return
        refined = self.refine(
            [frames[b] for b, *_ in items],
            [query for _, _, query, _ in items],
            [start for *_, start in items],
            rounds,
        )
        for (b, kind, _, _), point in zip(items, refined, strict=True):
            answer = gens[b].answer
            if kind == "entity":
                answer.entity = point
            else:
                answer.clicks = [point, *answer.clicks[1:]]

    def point_narrowed(
        self,
        frames: list[npt.NDArray[np.uint8]],
        event_keys: list[str],
        rounds: int = NARROW_ROUNDS,
    ) -> list[tuple[tuple[float, float] | None, list[tuple[float, float]]]]:
        """``point``, with the entity and the first click refined by Iterative Narrowing."""
        gens = self.generate(frames, event_keys)
        self.narrow(frames, event_keys, gens, rounds)
        return [(g.answer.entity, list(g.answer.clicks)) for g in gens]

    def generate(
        self, frames: list[npt.NDArray[np.uint8]], event_keys: list[str]
    ) -> list[Generation]:
        """One batched, greedy call: an answer per frame.

        Args:
            frames: ``B`` frames, each ``(H, W, 3)`` uint8 RGB.
            event_keys: ``B`` GameWAM event keys (the task of each frame).

        Returns:
            ``B`` generations, in input order.
        """
        import torch
        from PIL import Image

        if len(frames) != len(event_keys):
            raise ValueError("one event key per frame")
        texts = [self.prompt_text(f, k) for f, k in zip(frames, event_keys, strict=True)]
        images = [[Image.fromarray(f, mode="RGB")] for f in frames]
        inputs = self.processor(
            text=texts, images=images, padding=True, padding_side="left", return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # greedy
                eos_token_id=self.stop_ids,
                pad_token_id=self.pad_id,
            )
        new = out[:, inputs["input_ids"].shape[1] :].cpu()  # (B, T_new) generated ids
        n_in = inputs["attention_mask"].sum(1).cpu()  # (B,) prompt tokens without padding
        results: list[Generation] = []
        for b, frame in enumerate(frames):
            ids = new[b].tolist()
            stops = [i for i, t in enumerate(ids) if t in self.stop_ids]
            n_out = stops[0] + 1 if stops else len(ids)
            text = ANSWER_PREFIX + self.processor.tokenizer.decode(
                ids[:n_out], skip_special_tokens=True
            )
            h, w = frame.shape[:2]
            results.append(
                Generation(
                    text=text,
                    answer=parse_answer(text, w, h),
                    n_input_tokens=int(n_in[b]),
                    n_output_tokens=n_out,
                    truncated=not stops,
                )
            )
        return results

    def point(
        self, frames: list[npt.NDArray[np.uint8]], event_keys: list[str]
    ) -> list[tuple[tuple[float, float] | None, list[tuple[float, float]]]]:
        """System 2's answer per frame: ``(entity point or None, next menu clicks)``.

        Args:
            frames: ``B`` frames, each ``(360, 640, 3)`` uint8 RGB.
            event_keys: ``B`` event keys, e.g. ``"kill_entity:sheep"``.

        Returns:
            Per frame, the entity's pixel ``(x, y)`` (or None) and up to
            ``MAX_CLICKS`` click pixels in order, in that frame's pixels. An
            invalid answer gives ``(None, [])``: given to ``TargetSet.refresh``,
            it keeps the tracked entity and clears the menu targets.
        """
        return [(g.answer.entity, g.answer.clicks) for g in self.generate(frames, event_keys)]


# What System 2 is told to find, per task, when it is not left to plan (E2b, E3).
GROUND_QUERIES = {"kill_entity:sheep": "a sheep"}


class GroundedPointer:
    """System 2 told what to find: ``Pointer.ground`` on tasks with a query, else ``point``.

    Has the same ``point`` interface as ``Pointer``, so the agent does not
    know which protocol it gets. On a task in ``GROUND_QUERIES`` the answer
    is the entity only (no menu clicks): the last round's point, or None if
    the answer did not parse (``TargetSet.refresh`` then keeps the tracked
    entity). Other tasks are passed to ``Pointer.point`` unchanged.

    Args:
        pointer: a loaded ``Pointer``.
        rounds: Iterative Narrowing rounds after the first grounding answer.
    """

    def __init__(self, pointer: Pointer, rounds: int = 0):
        """Wrap ``pointer``; ``rounds`` as ``Pointer.ground``."""
        self.pointer = pointer
        self.rounds = rounds

    def point(
        self, frames: list[npt.NDArray[np.uint8]], event_keys: list[str]
    ) -> list[tuple[tuple[float, float] | None, list[tuple[float, float]]]]:
        """Per frame, ``(entity point or None, menu clicks)`` in frame pixels, input order."""
        out: list[Any] = [None] * len(frames)
        grounded = [i for i, k in enumerate(event_keys) if k in GROUND_QUERIES]
        planned = [i for i in range(len(frames)) if i not in grounded]
        if grounded:
            points = self.pointer.ground(
                [frames[i] for i in grounded],
                [GROUND_QUERIES[event_keys[i]] for i in grounded],
                self.rounds,
            )
            for i, per_round in zip(grounded, points, strict=True):
                out[i] = (per_round[-1], [])
        if planned:
            answers = self.pointer.point(
                [frames[i] for i in planned], [event_keys[i] for i in planned]
            )
            for i, answer in zip(planned, answers, strict=True):
                out[i] = answer
        return out


# -- E4-min: System 2 watching the frames since its last call, with a memory -------------------
# The answer is a box, not a point (2026-10-13): its height says how close the target is,
# which decides "Attack." against "Walk forward." (mcgnn.instructions.CLOSE_HEIGHT_PX). Boxes
# as [x1, y1, x2, y2] on a 0-1000 scale are the Qwen-VL family's grounding format (Qwen3-VL
# docs); that Qwen3.5 answers in it is checked by the sanity run's JSON-valid rate.
WATCH_FRAMES = 3  # images per call: steps t-4, t-2 and t of the 5 since the last call
# Calls per forward pass. G1 (2026-10-12): the 9B peaked at 19.55 GiB at 6 calls of 3
# images on an L4 (22.5 GiB); the evaluation also holds DINOv3 and the policy there.
WATCH_BATCH = 3
WATCH_PROMPT = """These are {n} consecutive first-person screenshots from Minecraft \
(Java Edition), oldest first, about half a second apart. The crosshair is at the centre \
of each. You are looking for {query}.
Your note from your previous look: "{memory}"

Reply with one JSON object and nothing else, for example:
{{"in_last_image": false, "bbox_2d": null, "left_view_toward": "left", \
"memory": "The sheep went out of view on the left."}}

- "in_last_image": whether {query} is visible in the LAST image.
- "bbox_2d": the box around it in the LAST image, [x1, y1, x2, y2] (x from 0 at the left \
edge to 1000 at the right edge, y from 0 at the top to 1000 at the bottom), or null if it \
is not visible there.
- "left_view_toward": one of "left", "right", "up", "down", or null. If it was visible in \
an earlier image (or your note says where it went) but is not visible in the last image, \
the edge of the view it went out by; else null.
- "memory": where it is now, or which way it went, for your next look."""
WATCH_PREFIX = '{"in_last_image":'
NO_MEMORY = "nothing yet"


@dataclass
class WatchAnswer:
    """One watch call's answer, in the last frame's pixels.

    ``point`` (the box's centre) is None when the target is not in the last
    frame (or the answer did not parse: ``valid`` False); ``exit_side`` is one of
    ``mcgnn.instructions.EXIT_SIDES`` or None; ``memory`` is carried to
    the next call (``NO_MEMORY`` if the answer gave none).
    """

    point: tuple[float, float] | None
    exit_side: str | None
    memory: str
    valid: bool
    text: str
    box: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) pixels, if given


def parse_watch(text: str, width: int, height: int) -> WatchAnswer:
    """Parse a watch answer (``WATCH_PREFIX`` + generated text); never raises."""
    from mcgnn.instructions import EXIT_SIDES

    try:
        obj = _first_object(text)
    except (ValueError, TypeError):
        return WatchAnswer(None, None, NO_MEMORY, False, text)
    point, box = None, None
    if obj.get("in_last_image") is True:
        try:
            if obj.get("bbox_2d") is not None:
                box = _box(obj["bbox_2d"], width, height)
                point = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            elif obj.get("point_2d") is not None:  # a point instead of the box asked for
                point = to_frame_px(_point(obj["point_2d"]), width, height)
        except (ValueError, TypeError):
            point, box = None, None
    side = obj.get("left_view_toward")
    side = side if isinstance(side, str) and side in EXIT_SIDES and point is None else None
    memory = obj.get("memory")
    memory = memory.strip()[:200] if isinstance(memory, str) and memory.strip() else NO_MEMORY
    return WatchAnswer(point, side, memory, True, text, box)


def _box(item: Any, width: int, height: int) -> tuple[float, float, float, float]:
    """``[x1, y1, x2, y2]`` on the 0-1000 scale → frame pixels, corners in order."""
    if not isinstance(item, (list, tuple)) or len(item) != 4:
        raise ValueError("a box must be [x1, y1, x2, y2]")
    x1, y1 = to_frame_px((_number(item[0]), _number(item[1])), width, height)
    x2, y2 = to_frame_px((_number(item[2]), _number(item[3])), width, height)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


class Watcher:
    """System 2 for E4-min: sees the frames since its last call and its own note.

    Same ``point`` interface as ``Pointer`` (for the targets), plus ``watch``,
    which also returns the side the target left the view by and the note to
    keep. Tasks without a query in ``GROUND_QUERIES`` are passed to
    ``Pointer.point``.
    """

    def __init__(self, pointer: Pointer):
        """Wrap a loaded ``Pointer``."""
        self.pointer = pointer

    def watch_text(self, query: str, memory: str, n: int) -> str:
        """The rendered prompt of one call with ``n`` images, answer prefilled."""
        content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n)]
        content.append(
            {"type": "text", "text": WATCH_PROMPT.format(n=n, query=query, memory=memory)}
        )
        text = self.pointer.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not text.endswith(THINK_OFF):
            raise RuntimeError(f"thinking is not switched off; prompt ends with {text[-40:]!r}")
        return text + WATCH_PREFIX

    def watch(
        self,
        clips: list[list[npt.NDArray[np.uint8]]],
        event_keys: list[str],
        memories: list[str],
    ) -> list[WatchAnswer]:
        """One batched call; ``clips[i]`` holds ``WATCH_FRAMES`` frames, oldest first.

        Every task here must have a query in ``GROUND_QUERIES``.
        """
        texts = [
            self.watch_text(GROUND_QUERIES[k], m, len(c))
            for c, k, m in zip(clips, event_keys, memories, strict=True)
        ]
        out = []
        for b in range(0, len(clips), WATCH_BATCH):  # bounded GPU memory (WATCH_BATCH)
            chunk = clips[b : b + WATCH_BATCH]
            done = self.pointer._complete(texts[b : b + WATCH_BATCH], chunk)
            for clip, (text, *_rest) in zip(chunk, done, strict=True):
                h, w = clip[-1].shape[:2]
                out.append(parse_watch(WATCH_PREFIX + text, w, h))
        return out
