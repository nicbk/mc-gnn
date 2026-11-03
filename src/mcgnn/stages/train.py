"""Stage 3: train the behavioural-cloning policy on the extracted 8-bit tokens.

Reads the shards of one or more extract results (``mcgnn.stages.extract``)
into host memory, with each result's continuous camera labels
(``mcgnn.stages.labels``): a few large files, which the Volume reads fast
(about 80 GB of int8 per 5,700 clips). Each batch is a set of random
``window_steps``-step windows; it is gathered on the CPU by a background
thread, copied to the GPU as int8 and dequantised there, so the transfer is a
quarter of float32's.

Every random draw of an epoch (clip order, window starts, task dropout, and
the global generator used by dropout layers) is derived from (seed, epoch) and
made on the main thread before the epoch's batches are gathered. A run resumed
at an epoch therefore draws exactly what an uninterrupted run would, whatever
the gathering thread's timing.

With ``TrainConfig.fusion`` one of E5's arms (``mcgnn.qwen_fusion.QWEN_ARMS``),
each step reads instead the graph Qwen wrote for its clip (``graphs``: the
annotation's ``GraphTable`` and its text vectors; ``add_graphs``). Only
annotated clips are used, and there is no task token: the task reaches the
policy through Qwen's nodes.

With ``TrainConfig.fusion`` set to an E1–E4 arm, each source also has a targets result
(``mcgnn.stages.targets``), whose per-step targets are gathered with each
window (with training-time noise, ``mcgnn.targets.batch``) and fed to the
policy's graph. Validation adds the aiming metrics of ``mcgnn.aim``.

Writes ``policy.pt`` (best validation checkpoint, with ``window_steps``, the
agent's context) and ``metrics.json``. ``work/state.pt``, written every
epoch, lets a preempted run resume.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch

from mcgnn.aim import AIM_KEYS, aim_metrics, aim_sums
from mcgnn.configs.targets import TargetConfig
from mcgnn.data.gamewam import TARGET_EVENTS
from mcgnn.data_card import data_card
from mcgnn.features.quantize import dequantize
from mcgnn.objectives import BCCounts, CameraLookup, bc_terms, eval_sums
from mcgnn.policy import Policy, PolicyConfig
from mcgnn.qwen_fusion import QWEN_ARMS, TASK_TEXT_ARMS, QwenGraph, to_device
from mcgnn.targets import batch as target_batch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from mcgnn.configs.train import TrainConfig
    from mcgnn.graphs.tensors import GraphTable


@dataclass
class Shards:
    """Every extracted clip, in host memory, as the extract stage wrote it."""

    features: list[npt.NDArray[np.int8]]  # per shard (N_steps, T, D)
    scales: list[npt.NDArray[np.float16]]  # per shard (N_steps, T)
    buttons: list[npt.NDArray[np.int16]]  # per shard (N_steps, ticks)
    camera: list[npt.NDArray[np.int16]]  # per shard (N_steps, ticks)
    camera_deg: list[npt.NDArray[np.float32]]  # per shard (N_steps, ticks, 2) [pitch, yaw] degrees
    clip_shard: npt.NDArray[np.int64]  # per clip: which shard
    clip_start: npt.NDArray[np.int64]  # per clip: first step's row in its shard
    clip_steps: npt.NDArray[np.int64]  # per clip: number of steps (22-24)
    events: list[str]  # per clip
    is_val: npt.NDArray[np.bool_]  # per clip
    clip_ids: list[str]  # per clip
    targets: list[dict[str, np.ndarray]] | None = None  # per shard, as the targets stage wrote
    # E4-min: per shard (N_steps,) int64 hindsight instructions (``add_instructions``).
    instruction: list[npt.NDArray[np.int64]] | None = None
    # E5: Qwen's graphs (``add_graphs``): the table, and per shard (N_steps,) int64 the
    # table row each step reads (-1: no graph).
    graph_table: GraphTable | None = None
    graph_tick: list[npt.NDArray[np.int64]] | None = None
    # Experiment 6 (``qwen_fusion.TASK_TEXT_ARMS``): per clip, its task sentence's vector
    # ``(N_clips, TEXT_DIM)`` float32 (``add_task_text``).
    graph_task_text: npt.NDArray[np.float32] | None = None
    # The proposal's runs: per shard DINOv3's CLS token of every step, in the patches' int8
    # format with one token, (N_steps, 1, D) and (N_steps, 1) scales (stages.cls_extract).
    # A batch puts it before the patches, as token 0 (``_gather``).
    cls: list[npt.NDArray[np.int8]] | None = None
    cls_scales: list[npt.NDArray[np.float16]] | None = None


def add_graphs(data: Shards, table: GraphTable, period: int) -> npt.NDArray[np.bool_]:
    """Give every step of every annotated clip its held graph, in place; which clips are.

    A clip the annotation does not hold keeps -1 on every step and is
    reported False, so E5 trains and validates on annotated clips only.
    ``graphs.tensors.step_ticks`` checks each clip's ticks against its steps.
    """
    from mcgnn.graphs.tensors import step_ticks

    ticks = [np.full(len(c), -1, dtype=np.int64) for c in data.camera]
    annotated = np.zeros(len(data.clip_ids), dtype=bool)
    for clip, clip_id in enumerate(data.clip_ids):
        if clip_id not in table.clip_rows:
            continue
        shard, start = int(data.clip_shard[clip]), int(data.clip_start[clip])
        n = int(data.clip_steps[clip])
        ticks[shard][start : start + n] = step_ticks(table, clip_id, n, period)
        annotated[clip] = True
    data.graph_table, data.graph_tick = table, ticks
    return annotated


def add_task_text(data: Shards, texts: Sequence[str], vectors: npt.NDArray[Any]) -> None:
    """Give every clip its task sentence's vector, in place (experiment 6's backup task node).

    The sentence is what Qwen is told (``graphs.annotate.task_sentence``). Its
    vector comes as an evaluation's would (``text_embedding.TextVectors``): the
    table's stored vector if the table holds the string, else embedded with the
    same recipe and rounded to float16. ``texts``, ``vectors``: the graph table's.
    """
    from mcgnn.graphs.annotate import task_sentence
    from mcgnn.text_embedding import TextVectors, embed

    sentences = sorted({task_sentence(e) for e in data.events})
    by_sentence = dict(zip(sentences, TextVectors(texts, vectors, embed)(sentences), strict=True))
    data.graph_task_text = np.stack([by_sentence[task_sentence(e)] for e in data.events])


def add_instructions(data: Shards, period: int, actions: bool = False) -> None:
    """Label every clip's steps with hindsight instructions (``mcgnn.instructions``), in place.

    Each clip's ticks are its steps ``0, period, …``, as its targets are
    refreshed. With ``actions``, each step gets two (camera, action):
    ``(N_steps, 2)`` per shard instead of ``(N_steps,)``.
    """
    from mcgnn.instructions import button_masks, clip_action_instructions, clip_instructions

    masks = button_masks() if actions else None
    shape = (lambda n: (n, 2)) if actions else (lambda n: (n,))
    out = [np.zeros(shape(len(c)), dtype=np.int64) for c in data.camera]
    for clip in range(len(data.clip_ids)):
        shard, start = int(data.clip_shard[clip]), int(data.clip_start[clip])
        rows = slice(start, start + int(data.clip_steps[clip]))
        camera = clip_instructions(data.camera_deg[shard][rows], period)
        if masks is None:
            out[shard][rows] = camera
        else:
            out[shard][rows, 0] = camera
            out[shard][rows, 1] = clip_action_instructions(
                data.buttons[shard][rows], period, *masks
            )
    data.instruction = out


def load(
    sources: list[tuple[Path, ...]],
    only: set[str] | None = None,
    cls_dirs: list[Path] | None = None,
) -> Shards:
    """Read every shard of each ``(extract result, camera labels[, targets])`` directory tuple.

    Large sequential reads, in parallel. Each labels and targets file is
    checked against its shard's step count. Targets must be given for every
    source or for none.

    ``only``: keep just these clips (by id). Each shard's features are then
    memory-mapped and only those clips' rows copied, so a small subset (e.g.
    an annotated sample) loads in minutes instead of reading every shard.

    ``cls_dirs``: one per source, the CLS results of its extraction
    (``stages.cls_extract``); each shard's CLS is checked against its step count.
    """
    pairs: list[tuple[Path, Path, Path | None, Path | None]] = []
    with_targets = {len(src) == 3 for src in sources}
    if len(with_targets) != 1:
        raise ValueError("give targets for every source or for none")
    if cls_dirs is not None and len(cls_dirs) != len(sources):
        raise ValueError(f"{len(cls_dirs)} CLS results for {len(sources)} sources")
    for i, (features_dir, labels_dir, *targets_dir) in enumerate(sources):
        found = sorted((features_dir / "shards").glob("shard-*.labels.npz"))
        if not found:
            raise FileNotFoundError(f"no shards under {features_dir / 'shards'}")
        pairs += [
            (
                path,
                labels_dir / "shards" / path.name.replace(".labels.npz", ".camera_deg.npy"),
                targets_dir[0] / "shards" / path.name.replace(".labels.npz", ".targets.npz")
                if targets_dir
                else None,
                cls_dirs[i] / "shards" / path.name.replace(".labels.npz", ".cls.npy")
                if cls_dirs is not None
                else None,
            )
            for path in found
        ]

    def read(pair: tuple[Path, Path, Path | None, Path | None]) -> dict[str, Any]:
        path, degrees, targets, cls = pair
        base = str(path).removesuffix(".labels.npz")
        with np.load(path) as z:
            out = {name: z[name] for name in z.files}
        mode = None if only is None else "r"  # memory-mapped when only some clips are kept
        out["features"] = np.load(base + ".features.npy", mmap_mode=mode)
        out["scales"] = np.load(base + ".scales.npy", mmap_mode=mode)
        out["camera_deg"] = np.load(degrees, mmap_mode=mode)
        if out["camera_deg"].shape[:2] != out["camera"].shape:
            raise ValueError(f"{degrees} does not match {path}")
        if targets is not None:
            with np.load(targets) as z:
                out["targets"] = {name: z[name] for name in z.files}
            if len(out["targets"]["kind"]) != len(out["camera"]):
                raise ValueError(f"{targets} does not match {path}")
        if cls is not None:
            out["cls"] = np.load(cls, mmap_mode=mode)
            out["cls_scales"] = np.load(str(cls).replace(".cls.npy", ".cls_scales.npy"))
            if len(out["cls"]) != len(out["camera"]) or len(out["cls_scales"]) != len(out["cls"]):
                raise ValueError(f"{cls} does not match {path}")
        return out if only is None else _keep_clips(out, only)

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(read, pairs))
    return Shards(
        features=[p["features"] for p in parts],
        scales=[p["scales"] for p in parts],
        buttons=[p["buttons"] for p in parts],
        camera=[p["camera"] for p in parts],
        camera_deg=[p["camera_deg"] for p in parts],
        clip_shard=np.concatenate([np.full(len(p["starts"]), i) for i, p in enumerate(parts)]),
        clip_start=np.concatenate([p["starts"] for p in parts]),
        clip_steps=np.concatenate([p["n_steps"] for p in parts]),
        events=[str(e) for p in parts for e in p["events"]],
        is_val=np.concatenate([p["is_val"] for p in parts]),
        clip_ids=[str(c) for p in parts for c in p["clip_ids"]],
        targets=[p["targets"] for p in parts] if with_targets == {True} else None,
        cls=[p["cls"] for p in parts] if cls_dirs is not None else None,
        cls_scales=[p["cls_scales"] for p in parts] if cls_dirs is not None else None,
    )


def _keep_clips(shard: dict[str, Any], only: set[str]) -> dict[str, Any]:
    """One shard's arrays with only the clips in ``only``, rows copied into memory."""
    keep = [i for i, c in enumerate(shard["clip_ids"]) if str(c) in only]
    rows = np.concatenate(
        [np.arange(shard["starts"][i], shard["starts"][i] + shard["n_steps"][i]) for i in keep]
        or [np.zeros(0, dtype=np.int64)]
    )
    per_step = ("features", "scales", "camera_deg", "buttons", "camera", "gui_open", "cls",
                "cls_scales")  # fmt: skip
    out = {k: np.ascontiguousarray(shard[k][rows]) for k in per_step if k in shard}
    for k in ("clip_ids", "events", "is_val", "n_steps"):
        out[k] = shard[k][keep]
    out["starts"] = (np.cumsum(out["n_steps"]) - out["n_steps"]).astype(np.int64)
    if "targets" in shard:
        out["targets"] = {k: v[rows] for k, v in shard["targets"].items()}
    return out


Noise = tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]  # drop (B, K), shift (B, K, 2)


def _gather(
    data: Shards,
    clips: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    width: int,
    noise: Noise | None = None,
    instr_drop: npt.NDArray[np.bool_] | None = None,
    command_drop: npt.NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """CPU tensors for windows of ``width`` steps: clip ``clips[i]`` from step ``starts[i]``.

    Returns ``q`` (B, W, T, D) int8, ``scale`` (B, W, T) fp16, ``buttons`` and
    ``camera`` (B, W, ticks) int64, and ``camera_deg`` (B, W, ticks, 2) float32;
    with targets loaded, also the ``mcgnn.targets.batch`` fields (``t_*``),
    with ``noise`` applied if given; with instructions, ``instruction``
    (B, W) int64, with the ticks in ``instr_drop`` (B, n_ticks) set to none;
    with Qwen's graphs, ``graph``: the ``B × W`` steps' graphs, collated
    (``mcgnn.graphs.batch.GraphBatch``, in (window, step) order), the commands of
    the ticks in ``command_drop`` (B, n_ticks) removed (``graphs.command_drop``).
    """
    windows = []
    out: dict[str, list[np.ndarray]] = {
        "q": [],
        "scale": [],
        "buttons": [],
        "camera": [],
        "camera_deg": [],
    }
    for clip, start in zip(clips.tolist(), starts.tolist(), strict=True):
        shard = int(data.clip_shard[clip])
        rows = slice(int(data.clip_start[clip]) + start, int(data.clip_start[clip]) + start + width)
        if data.cls is not None and data.cls_scales is not None:
            # The CLS first, as token 0 of every step: (W, 1 + T, D) and (W, 1 + T).
            out["q"].append(np.concatenate([data.cls[shard][rows], data.features[shard][rows]], 1))
            out["scale"].append(
                np.concatenate([data.cls_scales[shard][rows], data.scales[shard][rows]], 1)
            )
        else:
            out["q"].append(data.features[shard][rows])
            out["scale"].append(data.scales[shard][rows])
        out["buttons"].append(data.buttons[shard][rows])
        out["camera"].append(data.camera[shard][rows])
        out["camera_deg"].append(data.camera_deg[shard][rows])
        if data.targets is not None:
            i = len(windows)
            drop, shift = (noise[0][i], noise[1][i]) if noise is not None else (None, None)
            windows.append(target_batch.window(data.targets[shard], rows, drop, shift))
    targets = {f"t_{k}": v for k, v in target_batch.stack(windows).items()} if windows else {}
    if data.instruction is not None:
        from mcgnn.instructions import dropped

        rows = [
            data.instruction[int(data.clip_shard[c])][
                int(data.clip_start[c]) + s : int(data.clip_start[c]) + s + width
            ]
            for c, s in zip(clips.tolist(), starts.tolist(), strict=True)
        ]
        instr = np.stack(rows)
        if instr_drop is not None:
            instr = dropped(instr, starts, TargetConfig().period_steps, instr_drop)
        targets["instruction"] = torch.from_numpy(instr)
    graph: dict[str, Any] = {}
    if data.graph_tick is not None:
        from mcgnn.graphs.batch import collate

        assert data.graph_table is not None
        steps = np.stack(
            [
                data.graph_tick[int(data.clip_shard[c])][
                    int(data.clip_start[c]) + s : int(data.clip_start[c]) + s + width
                ]
                for c, s in zip(clips.tolist(), starts.tolist(), strict=True)
            ]
        )  # (B, W) table rows
        graph["graph"] = collate(data.graph_table, steps)
        if command_drop is not None:
            from mcgnn.graphs.command_drop import drop_commands, dropped_steps

            period = TargetConfig().period_steps
            graph["graph"] = drop_commands(
                graph["graph"], dropped_steps(starts, width, period, command_drop)
            )
        if data.graph_task_text is not None:  # one row per step, in (window, step) order
            graph["graph"].task_text = np.repeat(data.graph_task_text[clips], width, axis=0)
    return {
        **graph,
        **targets,
        "q": torch.from_numpy(np.stack(out["q"])),
        "scale": torch.from_numpy(np.stack(out["scale"])),
        "buttons": torch.from_numpy(np.stack(out["buttons"]).astype(np.int64)),
        "camera": torch.from_numpy(np.stack(out["camera"]).astype(np.int64)),
        "camera_deg": torch.from_numpy(np.stack(out["camera_deg"]).astype(np.float32)),
    }


def _prefetch(
    plan: list[tuple[Any, ...]], data: Shards, width: int
) -> Generator[dict[str, Any], None, None]:
    """Gather the planned batches on a background thread, two ahead, in plan order.

    Each plan item is ``(clips, starts)`` or ``(clips, starts, noise)``.
    Producer failures are raised on the consumer thread. Callers use
    ``closing`` so an early exit also releases a producer waiting on a full
    queue. An in-flight gather cannot be interrupted, so cleanup is bounded.
    """
    ready: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue(maxsize=2)
    cancelled = threading.Event()

    def put(item: dict[str, Any] | BaseException | None) -> bool:
        while not cancelled.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work() -> None:
        try:
            for item in plan:
                if cancelled.is_set():
                    return
                if not put(_gather(data, *item[:2], width, *item[2:])):
                    return
        except BaseException as error:
            put(error)  # include the original traceback, not just a silent end sentinel
        else:
            put(None)

    worker = threading.Thread(target=work, daemon=True, name="training-prefetch")
    worker.start()
    try:
        while (batch := ready.get()) is not None:
            if isinstance(batch, BaseException):
                raise batch
            yield batch
    finally:
        cancelled.set()
        worker.join(timeout=1.0)


def _to_device(
    batch: dict[str, Any],
    device: torch.device,
    texts: torch.Tensor | None = None,
    node_vectors: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Move a gathered batch to ``device``; tokens dequantised to float32 there.

    With targets, adds ``targets`` (``mcgnn.fusion.Targets``) and ``cursor``;
    with Qwen's graphs, ``graph`` (``mcgnn.qwen_fusion.QwenGraph``), its text
    indices looked up in ``texts`` (the text table's vectors, on ``device``),
    or for a JSON view its nodes' rows in ``node_vectors`` (on the CPU;
    ``qwen_fusion.to_device``).
    """
    q = batch["q"].to(device, non_blocking=True)
    scale = batch["scale"].to(device, non_blocking=True)
    out: dict[str, Any] = {
        "features": dequantize(q, scale),
        "buttons": batch["buttons"].to(device),
        "camera": batch["camera"].to(device),
        "camera_deg": batch["camera_deg"].to(device),
        "targets": None,
        "cursor": None,
        "instruction": batch["instruction"].to(device) if "instruction" in batch else None,
        "graph": None,
    }
    if "graph" in batch:
        if texts is None:
            raise ValueError("a batch with Qwen's graphs needs the text vectors")
        out["graph"] = to_device(batch["graph"], texts, node_vectors)
    if "t_kind" in batch:
        stacked = {k.removeprefix("t_"): v for k, v in batch.items() if k.startswith("t_")}
        out["targets"], out["cursor"] = target_batch.to_device(stacked, device)
    return out


def _slice_targets(targets: Any, part: slice) -> Any:
    """The windows ``part`` of a ``Targets`` batch (None stays None)."""
    if targets is None:
        return None
    return type(targets)(*(t[part] for t in vars(targets).values()))


def _slice_graph(graph: QwenGraph | None, part: slice, width: int, n: int) -> QwenGraph | None:
    """The graphs of windows ``part`` (of ``n``), each ``width`` steps (None stays None)."""
    if graph is None:
        return None
    first, stop, _ = part.indices(n)
    return graph.graphs(first * width, stop * width)


VAL_GRAPH_SEED = 12345  # fixed random patch sets for validating the graph_random arm


def _unit_hash(text: str) -> float:
    """A deterministic number in [0, 1) for ``text`` (selects the learning-curve subsets)."""
    import hashlib

    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2**64


def _lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr_fraction`` of the peak."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    floor = cfg.min_lr_fraction
    return cfg.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def _val_windows(
    data: Shards, clips: np.ndarray, width: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fixed validation windows: each clip's first, middle and last ``width`` steps."""
    pairs = [
        (clip, start)
        for clip in clips.tolist()
        for start in sorted(
            {0, (int(data.clip_steps[clip]) - width) // 2, int(data.clip_steps[clip]) - width}
        )
    ]
    arr = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return [(arr[i : i + 32, 0], arr[i : i + 32, 1]) for i in range(0, len(arr), 32)]


@torch.no_grad()
def _evaluate(
    policy: Policy,
    data: Shards,
    clips: np.ndarray,
    task_ids: np.ndarray,
    width: int,
    lookup: CameraLookup,
    device: torch.device,
    texts: torch.Tensor | None = None,
    node_vectors: torch.Tensor | None = None,
    micro_batch: int | None = None,
) -> dict[str, float]:
    """Validation metrics over fixed windows of ``clips`` (see ``mcgnn.objectives``).

    Each metric is averaged over the ticks it is defined on (buttons: all
    ticks; camera: ticks where the camera moved), not over batches.

    ``micro_batch``: windows per forward pass, as in training (``TrainConfig``);
    the outputs are joined before the sums, so the metrics do not depend on it.
    Without it, a validation batch of 32 windows of the JSON arm's documents
    (up to about 1,000 tokens a step) overflowed a CUDA kernel's 32-bit
    indexing (an illegal memory access, 2026-11-03).
    """
    policy.eval()
    sums = dict.fromkeys(("b_nll", "b_hit", "b_n", "c_loss", "c_hit", "c_abs_deg", "c_n"), 0.0)
    sums |= dict.fromkeys(AIM_KEYS, 0.0)
    plan = _val_windows(data, clips, width)
    generator = torch.Generator(device=device).manual_seed(VAL_GRAPH_SEED)  # graph_random arm
    with closing(_prefetch(plan, data, width)) as batches:
        for (batch_clips, _), raw in zip(plan, batches, strict=True):
            b = _to_device(raw, device, texts, node_vectors)
            task = torch.from_numpy(task_ids[batch_clips]).to(device)
            n = len(task)
            step = micro_batch or n
            outs = []
            for m in range(0, n, step):
                part = slice(m, m + step)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    outs.append(policy(
                        b["features"][part], task[part], _slice_targets(b["targets"], part),
                        generator, None if b["instruction"] is None else b["instruction"][part],
                        _slice_graph(b["graph"], part, width, n),
                    ))  # fmt: skip
            bl = torch.cat([o[0] for o in outs])
            co = torch.cat([o[1] for o in outs])
            for k, v in eval_sums(policy, bl, co, b, lookup).items():
                sums[k] += v
            if policy.cfg.camera_head == "joint":
                aim = aim_sums(
                    bl, co, b["camera_deg"], b["camera"], lookup, b["targets"], b["cursor"]
                )
                for k, v in aim.items():
                    sums[k] += v
    policy.train()
    b_n, c_n = max(sums["b_n"], 1.0), max(sums["c_n"], 1.0)
    metrics = {
        "button_nll": sums["b_nll"] / b_n,
        "camera_loss": sums["c_loss"] / c_n,
        "button_acc": sums["b_hit"] / b_n,
        "camera_acc": sums["c_hit"] / c_n,
        "camera_mae_deg": sums["c_abs_deg"] / c_n,
    }
    aim = aim_metrics(sums) if policy.cfg.camera_head == "joint" else {}
    return {"loss": metrics["button_nll"] + metrics["camera_loss"], **metrics, **aim}


def _majority_baseline(data: Shards, null_cam: int) -> dict[str, float | None]:
    """Accuracy of always predicting the most common training class, on validation ticks."""

    def ticks(name: str, val: bool) -> np.ndarray:
        parts = getattr(data, name)
        chunks = [
            parts[int(s)][int(a) : int(a) + int(n)]
            for s, a, n, v in zip(
                data.clip_shard, data.clip_start, data.clip_steps, data.is_val, strict=True
            )
            if bool(v) == val
        ]
        return np.concatenate(chunks).reshape(-1)

    tb, vb = ticks("buttons", False), ticks("buttons", True)
    tc, vc = ticks("camera", False), ticks("camera", True)
    moved_t, moved_v = tc[tc != null_cam], vc[vc != null_cam]
    camera = None  # undefined when no tick has camera movement on either side
    if len(moved_t) and len(moved_v):
        camera = float((moved_v == np.bincount(moved_t).argmax()).mean())
    return {"button_acc": float((vb == np.bincount(tb).argmax()).mean()), "camera_acc": camera}


def run(
    cfg: TrainConfig,
    sources: list[tuple[Path, Path]],
    result_dir: Path,
    device: torch.device,
    commit: Callable[[], None] = lambda: None,
    graphs: tuple[Path, Path] | None = None,
    cls_dirs: list[Path] | None = None,
) -> dict[str, object]:
    """Train on ``(extract result, camera labels)`` pairs; keep the best checkpoint.

    ``commit`` persists the checkpoints after every epoch (the Volume's commit).
    ``graphs``: E5's arms only: the annotation's ``GraphTable`` (``.npz``) and its
    text vectors (``.npy``, one row per ``GraphTable.texts``).
    ``cls_dirs``: with ``cfg.cls_token``, each source's CLS results
    (``stages.cls_extract``), read as every step's token 0.
    Returns the metrics written to ``metrics.json`` (without the per-epoch history).
    """
    torch.manual_seed(cfg.seed)
    loaded_at = time.time()
    if cfg.cls_token != (cls_dirs is not None):
        raise ValueError("give the CLS results exactly when the config reads the CLS token")
    data = load(sources, cls_dirs=cls_dirs)
    load_seconds = round(time.time() - loaded_at, 1)
    period = TargetConfig().period_steps  # System 2's tick: targets and instructions
    if cfg.instructions:
        add_instructions(data, period, cfg.action_instructions)
    ticks = int(data.buttons[0].shape[-1])
    tokens, dim = int(data.features[0].shape[1]), int(data.features[0].shape[2])
    width = cfg.window_steps
    if width > int(data.clip_steps.min()):
        raise ValueError(
            f"window_steps={width} exceeds the shortest clip ({data.clip_steps.min()} steps)"
        )
    qwen = cfg.fusion in QWEN_ARMS
    if qwen != (graphs is not None):
        raise ValueError(f"fusion {cfg.fusion!r}: give Qwen's graphs exactly for E5's arms")
    texts: torch.Tensor | None = None
    node_vectors: torch.Tensor | None = None  # a JSON view's per-token vectors (CPU)
    usable = np.ones(len(data.clip_ids), dtype=bool)
    if graphs is not None:
        from mcgnn.graphs.tensors import GraphTable
        from mcgnn.graphs.views import is_json

        table = GraphTable.load(graphs[0])
        if table.view != cfg.graph_view:
            raise ValueError(f"graph table holds the {table.view!r} view, the arm reads "
                             f"{cfg.graph_view!r}")  # fmt: skip
        usable = add_graphs(data, table, period)
        stored = np.load(graphs[1])
        if cfg.fusion in TASK_TEXT_ARMS:
            add_task_text(data, table.texts, stored)
        texts = torch.from_numpy(stored.astype(np.float32)).to(device)
        if is_json(table.view):
            # One vector per token occurrence (graphs.json_vectors), beside the table:
            # about 35 GB for the full view, kept in float16 on the CPU and gathered
            # per batch (qwen_fusion.to_device).
            node_vectors = torch.from_numpy(np.load(graphs[0].parent / "node_vectors.npy"))
    # E5 has no task token (the task reaches the policy through Qwen's nodes).
    events = [] if qwen else [e for e, v in zip(data.events, data.is_val, strict=True) if not v]
    vocab = ["<none>", *sorted(set(events))]
    task_of = {e: i for i, e in enumerate(vocab)}
    task_ids = np.array([task_of.get(e, 0) for e in data.events], dtype=np.int64)
    held_out = np.array([e in cfg.exclude_events for e in data.events], dtype=bool)
    usable &= ~held_out
    train_clips = np.nonzero(~data.is_val & usable)[0]
    if cfg.train_fraction < 1.0:  # the learning-curve arms: a fixed subset of clips
        keep = np.array([_unit_hash(data.clip_ids[c]) < cfg.train_fraction for c in train_clips])
        train_clips = train_clips[keep]
    val_clips = np.nonzero(data.is_val & usable)[0]
    if (cfg.fusion not in ("none", *QWEN_ARMS)) != (data.targets is not None):
        raise ValueError(f"fusion {cfg.fusion!r} and the sources disagree on targets")
    lookup = CameraLookup.build(device)
    null_cam = lookup.null_joint

    pcfg = PolicyConfig(
        n_tasks=len(vocab),
        tokens_per_step=tokens,
        feature_dim=dim,
        ticks_per_step=ticks,
        camera_head=cfg.camera_head,
        fusion=cfg.fusion,
        graph_layers=cfg.graph_layers,
        graph_view=cfg.graph_view,
        cls_token=cfg.cls_token,
        max_targets=int(data.targets[0]["kind"].shape[1]) if data.targets else 3,
        instructions=cfg.instructions,
        instruction_skip=cfg.instruction_skip,
        instruction_vocab=8 if cfg.action_instructions else 6,
        instruction_slots=2 if cfg.action_instructions else 1,
    )
    policy = Policy(pcfg).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_clips) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs

    work = result_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    start_epoch, best, history = 0, float("inf"), []
    if (work / "state.pt").exists():  # resume after preemption
        state = torch.load(work / "state.pt", map_location=device)
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["opt"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]

    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        # The epoch's draws, all made here (see the module docstring).
        seed = cfg.seed * 1_000_003 + epoch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        order = train_clips[rng.permutation(len(train_clips))]
        starts = rng.integers(0, data.clip_steps[order] - width + 1)
        drop = rng.random(len(order)) < cfg.task_dropout
        k = pcfg.max_targets
        t_drop, t_shift = target_batch.draw_noise(
            rng, len(order), k, cfg.target_drop, cfg.target_shift
        )
        # Instruction dropout from its own generator, so the draws above are the
        # same with and without instructions (one change per comparison).
        instr_rng = np.random.default_rng([seed, 7919])
        n_ticks = int(data.clip_steps.max()) // period + 2  # every tick a window can reach
        slots = (2,) if cfg.action_instructions else ()  # each slot dropped independently
        i_drop = instr_rng.random((len(order), n_ticks, *slots)) < cfg.instruction_drop
        # Command dropout (experiment 6) from its own generator too, drawn only when used, so
        # every other arm's draws are unchanged. One draw per window and tick.
        c_drop = None
        if cfg.command_drop > 0:
            command_rng = np.random.default_rng([seed, 104729])
            c_drop = command_rng.random((len(order), n_ticks)) < cfg.command_drop
        plan = [
            (
                order[i : i + cfg.batch_size],
                starts[i : i + cfg.batch_size],
                (t_drop[i : i + cfg.batch_size], t_shift[i : i + cfg.batch_size]),
                i_drop[i : i + cfg.batch_size],
                None if c_drop is None else c_drop[i : i + cfg.batch_size],
            )
            for i in range(0, len(order), cfg.batch_size)
        ]
        graph_gen = torch.Generator(device=device).manual_seed(seed)  # graph_random arm
        loss_sum = torch.zeros((), device=device)  # summed on device: no sync per step
        epoch_started = time.time()
        with closing(_prefetch(plan, data, width)) as batches:
            for i, raw in enumerate(batches):
                for g in opt.param_groups:
                    g["lr"] = _lr_at(epoch * steps_per_epoch + i, total, cfg)
                sel = slice(i * cfg.batch_size, (i + 1) * cfg.batch_size)
                task_np = np.where(drop[sel], 0, task_ids[order[sel]])
                b = _to_device(raw, device, texts, node_vectors)
                task = torch.from_numpy(task_np).to(device)
                counts = BCCounts.from_batch(b, lookup)
                opt.zero_grad(set_to_none=True)
                n = len(task)
                # Each piece contributes sums divided by the effective batch's
                # counts: all button ticks, but only moved-camera ticks.
                for m in range(0, n, cfg.micro_batch):
                    part = slice(m, m + cfg.micro_batch)
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        bl, co = policy(
                            b["features"][part],
                            task[part],
                            _slice_targets(b["targets"], part),
                            graph_gen,
                            None if b["instruction"] is None else b["instruction"][part],
                            _slice_graph(b["graph"], part, width, n),
                        )
                        piece = {k: b[k][part] for k in ("buttons", "camera", "camera_deg")}
                        loss = bc_terms(policy, bl, co, piece, lookup, counts=counts)["loss"]
                    loss.backward()
                    loss_sum += loss.detach()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                opt.step()
        train_loss = float(loss_sum) / len(plan)  # waits for the GPU, so the timing is real
        val_started = time.time()
        val = _evaluate(
            policy,
            data,
            val_clips,
            task_ids,
            width,
            lookup,
            device,
            texts,
            node_vectors,
            cfg.micro_batch,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **val,
                "optimizer_steps": len(plan),
                "train_seconds": round(val_started - epoch_started, 2),
                "val_seconds": round(time.time() - val_started, 2),
            }
        )
        # A compact line per epoch for watching a run live: the arm, and the aim
        # metrics on the two benchmark tasks' held-out clips (a few seconds).
        watch: dict[str, Any] = {"arm": f"{cfg.fusion}@{cfg.train_fraction}", "epoch": epoch}
        watch["val_loss"] = round(val["loss"], 4)
        for event, short in (
            ("kill_entity:sheep", "sheep"),
            ("craft_item:crafting_table", "craft"),
        ):
            sel = np.array([c for c in val_clips if data.events[c] == event], dtype=np.int64)
            if len(sel) and cfg.camera_head == "joint":
                m = _evaluate(
                    policy,
                    data,
                    sel,
                    task_ids,
                    width,
                    lookup,
                    device,
                    texts,
                    node_vectors,
                    cfg.micro_batch,
                )
                never = m["aim_never_move_err_deg"] or 1.0
                watch[f"{short}_err_ratio"] = round(m["aim_step_err_deg"] / never, 4)
                watch[f"{short}_dir_cos"] = m["aim_dir_cos"]
                watch[f"{short}_click_cos"] = m["click_cos"]
        print("EPOCH", json.dumps(history[-1]), flush=True)
        print("WATCH", json.dumps(watch), flush=True)
        if val["loss"] < best:
            best = val["loss"]
            torch.save(
                {
                    "policy": policy.state_dict(),
                    "config": asdict(pcfg),
                    "vocab": vocab,
                    "window_steps": width,  # the agent's context at evaluation
                },
                result_dir / "policy.pt",
            )
        torch.save(
            {
                "policy": policy.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch,
                "best": best,
                "history": history,
            },
            work / "state.pt",
        )
        commit()

    best_state = torch.load(result_dir / "policy.pt", map_location=device)
    policy.load_state_dict(best_state["policy"])
    per_event = {}
    for event in TARGET_EVENTS:
        sel = np.array([c for c in val_clips if data.events[c] == event], dtype=np.int64)
        if len(sel):
            per_event[event] = {
                "n_val_clips": len(sel),
                **_evaluate(
                    policy,
                    data,
                    sel,
                    task_ids,
                    width,
                    lookup,
                    device,
                    texts,
                    node_vectors,
                    cfg.micro_batch,
                ),
            }
    metrics = {
        "best_val_loss": best,
        "majority_baseline_val": _majority_baseline(data, null_cam),
        "history": history,
        "per_target_event_val": per_event,
        "n_train": len(train_clips),
        "n_val": len(val_clips),
        "n_held_out": int(held_out.sum()),
        "data": data_card(data.events, data.clip_steps, train_clips, val_clips),
        "n_params": sum(p.numel() for p in policy.parameters()),
        "load_seconds": load_seconds,
        "train_seconds": round(time.time() - t0, 1),
    }
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {k: v for k, v in metrics.items() if k != "history"}
