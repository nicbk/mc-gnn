"""Modal functions of E5 (features/system2-graph/e5-design.md): annotating clips with Qwen graphs.

A separate app file (AGENTS.md, "Manage complexity through folder structure").
It includes the base app and reads the cached extractions it made.

    uv run modal run --detach src/mcgnn/modal_e5.py::e5_stage1 --decodings instruct,thinking

``e5_stage1`` runs the two halves of a staged annotation and prints one
summary per decoding:

1. ``e5_sample`` (CPU, the base image): about 20 training clips across event
   groups, decoded and checked against the stored labels
   (``mcgnn.stages.graph_sample``);
2. ``e5_annotate`` (one H100 per decoding, its own vLLM image): every tick
   through the belief call and the two command calls (from footage, and by
   choice), then a throughput check (``mcgnn.stages.graph_annotate``).

Both are cached by key (config, code, inputs, model revision); a record is
written last. Each has a timeout as its hard stop and ``retries=0``. The
review is local: download ``records.jsonl`` and ``sample.npz``, then
``scripts/review_graphs.py``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from mcgnn import costs, modal_app, runs
from mcgnn.configs.pack import PackConfig
from mcgnn.modal_app import VOLUME_MOUNT, Resources

app = modal.App("mcgnn-e5", image=modal_app.image)
app.include(modal_app.app)

# vLLM 0.30.0 (2026-09-22; Qwen3.5 is supported from 0.17.0) brings its own PyTorch,
# newer than MineStudio's, hence a separate image. Python 3.12: no fla import problem.
VLLM_VERSION = "0.30.0"
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "pillow")
    .pip_install_from_requirements("locks/vllm-image.txt")  # as built on the user's workspace
    .add_local_python_source("mcgnn")
)
SYSTEM2_MODEL = "Qwen/Qwen3.5-9B"
SAMPLE_RES = Resources(cpu=4.0, memory_mb=16 * 1024)
# Generation dominates (a word-level graph plus memory is several hundred output tokens),
# so a GPU with more memory bandwidth and room for larger batches may cost less per call
# despite its rate: H100 by default, measured by the throughput check before any full run.
ANNOTATE_RES = Resources(cpu=4.0, memory_mb=32 * 1024, gpu="H100")
# The attention backend asked of vLLM per GPU type; unlisted: vLLM's own choice. On the
# H100 vLLM chooses FlashAttention; on the B200 it chooses FlashInfer's TRT-LLM kernels,
# which need nvcc (not in the image), so FlashAttention is asked for there too.
ATTENTION_BACKENDS = {"B200": "FLASH_ATTN"}
EXTRACT_SHARDS = (8, 4)  # the base extraction's shards, the kill supplement's
OUT_ROOT = modal_app.VOLUME_ROOT / "e5"


def _sources() -> dict[str, Any]:
    """The cached extractions (and their labels and packs) that training uses."""
    from mcgnn.modal_s2 import data_keys

    keys = data_keys()
    return {
        "extracts": list(keys["extracts"]),
        "labels": [modal_app._labels_key(k) for k in keys["extracts"]],
        "packs": list(keys["packs"]),
    }


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=SAMPLE_RES.cpu,
    memory=SAMPLE_RES.memory_mb,
    timeout=40 * 60,  # stage 2: about 400 clips at about 1 s each, plus the rollouts
    retries=0,
)
def e5_sample(seed: int = 0, stage: int = 1) -> dict[str, Any]:
    """The sample of stage ``stage`` (``mcgnn.stages.graph_sample.STAGES``), cached by key."""
    from dataclasses import replace

    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.stages import graph_sample

    cfg = replace(graph_sample.STAGES[stage], seed=seed)
    src = _sources()
    key = runs.cache_key(
        "e5_sample", cfg, runs.stage_code_hash("mcgnn.stages.graph_sample"),
        ",".join(src["extracts"] + src["labels"]),
    )[:16]  # fmt: skip
    out = OUT_ROOT / "samples" / key
    if (record := runs.read_record(out)) is not None:
        return {"key": key, **record["summary"], "cached": True}
    started = time.time()
    summary = graph_sample.run(
        cfg,
        [modal_app._result_dir(k) for k in src["extracts"]],
        [modal_app._result_dir(k) for k in src["labels"]],
        [modal_app._result_dir(k) for k in src["packs"]],
        list(EXTRACT_SHARDS),
        [PackConfig().n_packs] * 2,
        FeatureConfig().ticks_per_step,
        out,
        modal_app.VOLUME_ROOT,
    )
    seconds = time.time() - started
    summary["full_ticks"] = _full_ticks(src["extracts"], cfg.period)
    summary["cost_usd_est"] = costs.estimate_cost(
        seconds, None, SAMPLE_RES.cpu, SAMPLE_RES.memory_mb / 1024
    )
    runs.write_record(out, {"stage": "e5_sample", "config": asdict(cfg), "sources": src,
                            "summary": summary})  # fmt: skip
    modal_app.volume.commit()
    return {"key": key, **summary}


def _full_ticks(extract_keys: list[str], period: int) -> int:
    """System 2 ticks over every training clip: the size of a full annotation."""
    import numpy as np

    total = 0
    for k in extract_keys:
        for path in sorted((modal_app._result_dir(k) / "shards").glob("shard-*.labels.npz")):
            with np.load(path) as z:
                n = z["n_steps"][~z["is_val"].astype(bool)]
                total += int(sum(math.ceil(int(s) / period) for s in n))
    return total


@app.function(
    image=vllm_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=ANNOTATE_RES.gpu,
    cpu=ANNOTATE_RES.cpu,
    memory=ANNOTATE_RES.memory_mb,
    # Stage 2: about 2,000 ticks; a stage-3 shard about 8,000 (about 35-45 min). A shard
    # that stops resumes from its finished chunks (graph_annotate.run).
    timeout=60 * 60,
    retries=0,
)
def e5_annotate(
    sample_key: str,
    period: int = 5,
    decoding: str = "greedy",
    compare_frames: tuple[int, ...] = (),
    shard: int = 0,
    n_shards: int = 1,
    answer_format: str = "json",
    paired: bool = False,
    measure_bulk: bool = True,
    gpu: str = ANNOTATE_RES.gpu,
    max_frames: int = 0,
    memory_mb: int = ANNOTATE_RES.memory_mb,
) -> dict[str, Any]:
    """Annotate a sample with Qwen's graphs on vLLM (``mcgnn.stages.graph_annotate``).

    ``decoding``: a key of ``mcgnn.graphs.vllm_engine.DECODINGS``.
    ``answer_format``: how Qwen writes its graphs (``mcgnn.graphs.prompts.ANSWER_FORMATS``):
    "json", the default and preserved baseline, or "lines", under comparison.
    ``paired``, ``measure_bulk``: ``graph_annotate.run``'s options (off and on
    by default: the run that passed stage 2). ``gpu``: the GPU this call runs
    on, which the caller must also request (``e5_annotate.with_options(gpu=...)``);
    it prices the run and is checked against the device actually given.
    ``max_frames``: frames per chunk (0: ``graph_annotate.CHUNK_FRAMES``);
    ``memory_mb``: the container's memory, which the caller must also request
    (``with_options(memory=...)``): stage 3's window shard holds all 300
    windows in one chunk (about 31 GB of frames) so they run in full batches.
    ``compare_frames``: extra footage calls with these frame counts, for
    comparison. ``shard`` of ``n_shards``: this GPU's share of the clips
    (every ``n_shards``-th), so several GPUs annotate one sample in
    parallel. All are part of the key.

        uv run modal run src/mcgnn/modal_e5.py::e5_annotate --sample-key <key> --decoding instruct
    """
    from mcgnn.graphs.vllm_engine import DECODINGS, VllmEngine
    from mcgnn.stages import graph_annotate
    from mcgnn.system2 import PINNED_REVISIONS, snapshot_dir

    revision = PINNED_REVISIONS[SYSTEM2_MODEL]
    config = {
        "model": SYSTEM2_MODEL, "revision": revision, "vllm": VLLM_VERSION, "period": period,
        "engine_code": runs.stage_code_hash("mcgnn.graphs.vllm_engine"),
        "decoding": decoding, "decoding_settings": asdict(DECODINGS[decoding]),
        "compare_frames": list(compare_frames), "shard": shard, "n_shards": n_shards,
        "answer_format": answer_format, "paired": paired, "measure_bulk": measure_bulk,
        "gpu": gpu, "attention_backend": ATTENTION_BACKENDS.get(gpu),
        **({"max_frames": max_frames, "memory_mb": memory_mb} if max_frames else {}),
    }  # fmt: skip
    key = runs.cache_key(
        "e5_annotate", config, runs.stage_code_hash("mcgnn.stages.graph_annotate"), sample_key
    )[:16]
    out = OUT_ROOT / "annotations" / key
    if (record := runs.read_record(out)) is not None:
        return {"key": key, **record["summary"], "cached": True}
    weights = snapshot_dir(str(modal_app.VOLUME_ROOT / "hf-cache"), SYSTEM2_MODEL, revision)
    if not (Path(weights) / ".complete").exists():  # cached by the E2 probe
        raise FileNotFoundError(f"no cached weights at {weights}")
    started = time.time()
    device = _device_name()
    if gpu.lower() not in device.lower():  # priced as one GPU, given another: stop before paying
        raise RuntimeError(f"asked to run on {gpu} but the device is {device}")
    engine = VllmEngine(
        weights, decoding=decoding, answer_format=answer_format,
        attention_backend=ATTENTION_BACKENDS.get(gpu),
    )  # fmt: skip
    loaded = time.time() - started
    print("LOADED", round(loaded, 1), "s on", device, flush=True)
    summary = graph_annotate.run(
        OUT_ROOT / "samples" / sample_key, out, engine, period, tuple(compare_frames),
        shard, n_shards, max_frames or graph_annotate.CHUNK_FRAMES, paired=paired,
        measure_bulk=measure_bulk, commit=modal_app.volume.commit,
    )  # fmt: skip
    summary["device"] = device
    seconds = time.time() - started
    summary["load_seconds"] = round(loaded, 1)
    summary["cost_usd_est"] = costs.estimate_cost(seconds, gpu, ANNOTATE_RES.cpu, memory_mb / 1024)
    runs.write_record(out, {"stage": "e5_annotate", "config": config, "sample": sample_key,
                            "summary": summary})  # fmt: skip
    modal_app.volume.commit()
    return {"key": key, "decoding": decoding, "answer_format": answer_format, "gpu": gpu,
            "paired": paired, **summary}  # fmt: skip


def _device_name() -> str:
    """The name of the GPU this container was given (``nvidia-smi``)."""
    import subprocess

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.strip().splitlines()[0]


@app.function(
    image=vllm_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=ANNOTATE_RES.gpu,
    cpu=ANNOTATE_RES.cpu,
    memory=ANNOTATE_RES.memory_mb,
    timeout=15 * 60,  # a model load (about 2.5 min) and a few hundred short answers
    retries=0,
)
def e5_legibility(sample_key: str, period: int = 5, decoding: str = "instruct") -> dict[str, Any]:
    """Can Qwen read the slot letters? Known-answer questions on a sample's close-ups.

    ``mcgnn.graphs.legibility``: per tick, Qwen reads every letter code, names
    the inventory slots holding items (menus), and the highlighted hotbar slot
    (no menu). Cached by key like ``e5_annotate``.

        uv run modal run src/mcgnn/modal_e5.py::e5_legibility --sample-key <key>
    """
    from mcgnn.graphs import legibility
    from mcgnn.graphs.vllm_engine import DECODINGS, VllmEngine
    from mcgnn.stages.graph_annotate import load_clips
    from mcgnn.system2 import PINNED_REVISIONS, snapshot_dir

    revision = PINNED_REVISIONS[SYSTEM2_MODEL]
    config = {
        "model": SYSTEM2_MODEL, "revision": revision, "vllm": VLLM_VERSION, "period": period,
        "engine_code": runs.stage_code_hash("mcgnn.graphs.vllm_engine"),
        "decoding": decoding, "decoding_settings": asdict(DECODINGS[decoding]),
    }  # fmt: skip
    key = runs.cache_key(
        "e5_legibility", config, runs.stage_code_hash("mcgnn.graphs.legibility"), sample_key
    )[:16]
    out = OUT_ROOT / "legibility" / key
    if (record := runs.read_record(out)) is not None:
        return {"key": key, **record["summary"], "cached": True}
    weights = snapshot_dir(str(modal_app.VOLUME_ROOT / "hf-cache"), SYSTEM2_MODEL, revision)
    if not (Path(weights) / ".complete").exists():
        raise FileNotFoundError(f"no cached weights at {weights}")
    items = legibility.probe_items(load_clips(OUT_ROOT / "samples" / sample_key), period)
    started = time.time()
    engine = VllmEngine(weights, decoding=decoding)
    print("LOADED", round(time.time() - started, 1), "s", flush=True)
    answers = engine.ask(
        [[item["image"]] for item in items],
        [f"{legibility.INTRO} {legibility.QUESTIONS[item['question']]}" for item in items],
        "legibility",
        legibility.MAX_TOKENS,
    )
    rows = [legibility.score(item, answer) for item, answer in zip(items, answers, strict=True)]
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    seconds = time.time() - started
    summary = {
        "scores": legibility.summarise(rows),
        "calls": engine.stats_dict(),
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, ANNOTATE_RES.gpu, ANNOTATE_RES.cpu, ANNOTATE_RES.memory_mb / 1024
        ),
    }
    runs.write_record(out, {"stage": "e5_legibility", "config": config, "sample": sample_key,
                            "summary": summary})  # fmt: skip
    modal_app.volume.commit()
    print("LEGIBILITY", json.dumps(summary), flush=True)
    return {"key": key, **summary}


FULL_GPUS = 6  # GPUs the full annotation is planned on (status.md, 2026-10-14), one load each


def projection(
    sample: dict[str, Any],
    annotated: dict[str, Any],
    gpu: str = ANNOTATE_RES.gpu,
    gpus: int = FULL_GPUS,
) -> dict[str, Any]:
    """Cost of annotating every training clip, from this run's rates.

    A training tick needs the belief call and the footage call (the
    evaluation-time choice is not part of the annotation). Two estimates:

    - ``usd``: the bulk seconds per call (``graph_annotate.throughput``),
      which leaves out preparation and the tail of batches (stage 2 came
      in about 30% above it);
    - ``usd_at_measured_rate``: this run's own wall seconds per tick
      (``seconds_per_tick``), the one to plan on; ``usd_total`` adds a model
      load on each of ``gpus`` GPUs (of type ``gpu``, which sets the rate).

    ``usd`` is None when the run skipped the bulk measurement.

    Not included: building the full sample on CPU (about $1.2 estimated,
    status.md 2026-10-14) and any 30 s windows (not yet sampled).
    """
    rate = costs.estimate_cost(1.0, gpu, ANNOTATE_RES.cpu, ANNOTATE_RES.memory_mb / 1024)
    bulk = annotated.get("bulk") or {}
    seconds = None
    if "belief_bulk" in bulk and "footage_bulk" in bulk:
        per_tick = (
            bulk["belief_bulk"]["seconds_per_call"] + bulk["footage_bulk"]["seconds_per_call"]
        )
        seconds = per_tick * sample["full_ticks"]
    measured = annotated["seconds_per_tick"] * sample["full_ticks"]
    loads = annotated.get("load_seconds", 0.0) * gpus
    return {
        "full_ticks": sample["full_ticks"],
        "gpu": gpu,
        "gpus": gpus,
        "gpu_hours": round(seconds / 3600, 2) if seconds is not None else None,
        "usd": round(seconds * rate, 2) if seconds is not None else None,
        "gpu_hours_at_measured_rate": round(measured / 3600, 2),
        "usd_at_measured_rate": round(measured * rate, 2),
        "usd_model_loads": round(loads * rate, 2),
        "usd_total": round((measured + loads) * rate, 2),
        "wall_minutes": round((measured + loads) / gpus / 60, 1),
    }


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    timeout=90 * 60,
    retries=0,
)
def e5_stage1(seed: int = 0, decodings: str = "greedy") -> dict[str, Any]:
    """Stage 1: sample, annotate, print the summary and the projected full-annotation cost.

    A remote coordinator, so a detached launch runs both halves.
    ``decodings``: comma-separated keys of ``mcgnn.graphs.vllm_engine.DECODINGS``,
    each annotated on its own GPU in parallel, from the same sample.
    """
    names = [d.strip() for d in decodings.split(",") if d.strip()]
    sample = e5_sample.remote(seed)
    print("SAMPLE", json.dumps(sample), flush=True)
    calls = {name: e5_annotate.spawn(sample["key"], 5, name) for name in names}
    out: dict[str, Any] = {"sample": sample}
    for name, call in calls.items():
        try:  # one decoding failing must not lose the others' results
            annotated = call.get()
        except Exception as error:
            print("FAILED", name, repr(error), flush=True)
            out[name] = {"error": repr(error)}
            continue
        print("ANNOTATE", name, json.dumps(annotated), flush=True)
        projected = projection(sample, annotated)
        print("PROJECTION", name, json.dumps(projected), flush=True)
        out[name] = {"annotate": annotated, "projection": projected}
    return out


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    timeout=100 * 60,
    retries=0,
)
def e5_stage2(seed: int = 0, decoding: str = "instruct") -> dict[str, Any]:
    """Stage 2 (e5-plan.md): sample about 400 clips, annotate them, and check the gate.

    Prints the summary, the projected cost of the full annotation, and the
    gate (``mcgnn.stages.graph_gate``) that stage 3 refuses to start without.
    """
    from mcgnn.stages import graph_gate

    sample = e5_sample.remote(seed, 2)
    print("SAMPLE", json.dumps(sample), flush=True)
    annotated = e5_annotate.remote(sample["key"], 5, decoding)
    print("ANNOTATE", json.dumps(annotated), flush=True)
    projected = projection(sample, annotated)
    print("PROJECTION", json.dumps(projected), flush=True)
    gate = graph_gate.check(annotated["quality"])
    print("GATE", json.dumps(gate), flush=True)
    return {"sample": sample, "annotate": annotated, "projection": projected, "gate": gate}


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    timeout=60 * 60,
    retries=0,
)
def e5_speed_check(
    sample_key: str,
    decoding: str = "instruct",
    answer_format: str = "json",
    paired: bool = False,
    measure_bulk: bool = True,
    gpu: str = ANNOTATE_RES.gpu,
    full_gpus: int = FULL_GPUS,
) -> dict[str, Any]:
    """Annotate one sample on one GPU; print its measured rate, projected full cost and gate.

    For costing the full annotation from a measured rate (``seconds_per_tick``,
    ``gpu_busy``), not the throughput check's. A coordinator, like
    ``e5_stage2``, so a detached launch runs the annotation to the end.

        uv run modal run --detach src/mcgnn/modal_e5.py::e5_speed_check --sample-key <key>

    ``answer_format`` "lines" annotates the same sample in the line format, for the
    comparison against the JSON run (e5-spec.md, "Data and staged generation").
    ``paired``, ``measure_bulk``, ``gpu``: ``e5_annotate``'s options (the defaults
    are the run that passed stage 2); ``full_gpus``: GPUs the projection plans on.
    """
    from mcgnn.stages import graph_gate

    annotate = e5_annotate if gpu == ANNOTATE_RES.gpu else e5_annotate.with_options(gpu=gpu)
    annotated = annotate.remote(
        sample_key, 5, decoding, answer_format=answer_format, paired=paired,
        measure_bulk=measure_bulk, gpu=gpu,
    )  # fmt: skip
    print("ANNOTATE", json.dumps(annotated), flush=True)
    sample = runs.read_record(OUT_ROOT / "samples" / sample_key)["summary"]
    projected = projection(sample, annotated, gpu, full_gpus)
    print("PROJECTION", json.dumps(projected), flush=True)
    gate = graph_gate.check(annotated["quality"])
    print("GATE", json.dumps(gate), flush=True)
    return {"annotate": annotated, "projection": projected, "gate": gate}


# System 1's inputs and the dry run (features/system2-graph/e5-spec.md: "Before paying for
# stage 3, System 1's data path is dry-run on stage 2's annotation").
GRAPHS_RES = Resources(cpu=4.0, memory_mb=16 * 1024, gpu="L4")  # the text encoder (0.6B)
# The GPUs a table build may take, in order of preference (Modal schedules the first free
# one). The L4 alone left experiment 7's table queued for over an hour (2026-11-04); the user
# allowed another GPU. Every table built before used the L4; the device is logged.
GRAPHS_GPUS = ["L4", "A10G", "L40S", "A100-40GB"]
OVERFIT_RES = Resources(cpu=8.0, memory_mb=64 * 1024, gpu="A100-80GB")  # as training's GPU


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    secrets=[modal_app.hf_secret],
    gpu=GRAPHS_GPUS,
    cpu=GRAPHS_RES.cpu,
    memory=GRAPHS_RES.memory_mb,
    # A table of short texts takes minutes. The full JSON view embeds about 17M tokens
    # in float32 on the L4 (2e16 FLOPs, about 20 min at 20 TFLOPs): an hour and a half
    # is the hard stop.
    timeout=90 * 60,
    retries=0,
)
def e5_graphs(
    annotation_keys: str, view: str = "full", structure: bool = False, texts_from: str = ""
) -> dict[str, Any]:
    """System 1's graph table and text vectors for annotation runs, cached by key.

    ``annotation_keys``: comma-separated ``e5_annotate`` keys whose records are
    combined (e.g. stage 3's shards). Every row is re-read from its raw answers
    with the current parser (``graphs.reparse``), assembled and packed
    (``graphs.tensors.build``) in the ``view`` (``graphs.views``); every
    distinct text is embedded once (``mcgnn.text_embedding``). Writes
    ``graphs.npz`` and ``texts.npy``.

    A JSON view (experiment 4, ``graphs.json_document``) has no texts to
    embed: its nodes are document tokens, each with its own vector over its
    document (``graphs.json_vectors``), written as ``node_vectors.npy``
    (``(N_nodes, 1024)`` float16, one row per node), and ``texts.npy`` is
    empty.

    ``structure`` (experiment 5): also the structural encodings
    (``graphs.tensors.build``). ``texts_from``: the key of the same view's
    table without them (``_view_graphs``). The new table must equal it in
    every array but the encodings, and its ``texts.npy`` is copied from it,
    not embedded again, so experiments 2 and 5 read the same graphs and the
    same text vectors, and differ by the encodings alone.

        uv run modal run src/mcgnn/modal_e5.py::e5_graphs --annotation-keys <key>
    """
    print("GRAPHS_DEVICE", _device_name(), flush=True)  # which GPU (GRAPHS_GPUS)
    import numpy as np

    from mcgnn import text_embedding
    from mcgnn.graphs.reparse import reparse_row
    from mcgnn.graphs.tensors import GraphTable, build
    from mcgnn.graphs.views import is_json

    keys = [k.strip() for k in annotation_keys.split(",") if k.strip()]
    config = {"annotations": keys, "text_model": text_embedding.MODEL,
              "text_revision": text_embedding.REVISION, "view": view}  # fmt: skip
    if structure:  # only then, so the keys of tables without encodings are as they were
        config["structure"] = True
        config["texts_from"] = texts_from
    code = (
        runs.stage_code_hash("mcgnn.graphs.tensors")
        + runs.stage_code_hash("mcgnn.graphs.reparse")
        + runs.stage_code_hash("mcgnn.graphs.views")
    )  # each hash follows its module's imports (json_document and text_embedding included)
    if is_json(view):  # the token vectors' code, imported below only (so other keys stay)
        code += runs.stage_code_hash("mcgnn.graphs.json_vectors")
    key = runs.cache_key("e5_graphs", config, code, ",".join(keys))[:16]
    out = OUT_ROOT / "graphs" / key
    if (record := runs.read_record(out)) is not None:
        return {"key": key, **record["summary"], "cached": True}
    started = time.time()
    rows = []
    for k in keys:
        with (OUT_ROOT / "annotations" / k / "records.jsonl").open() as f:
            rows += [reparse_row(json.loads(line)) for line in f]
    table = build(rows, view, structure)
    base_dir = OUT_ROOT / "graphs" / texts_from
    if texts_from:
        _check_same_graphs(table, GraphTable.load(base_dir / "graphs.npz"), texts_from)
    out.mkdir(parents=True, exist_ok=True)
    table.save(out / "graphs.npz")
    if texts_from:  # the plain table's own vectors (docstring)
        vectors = np.load(base_dir / "texts.npy").astype(np.float32)
    elif is_json(view):
        from mcgnn.graphs import json_vectors

        node_vectors = np.lib.format.open_memmap(
            out / "node_vectors.npy", mode="w+", dtype=np.float16,
            shape=(len(table.node_text), text_embedding.DIM),
        )  # fmt: skip
        json_vectors.write(table, text_embedding.Embedder().token_states, node_vectors)
        node_vectors.flush()
        vectors = np.zeros((0, text_embedding.DIM), dtype=np.float32)
    else:
        vectors = text_embedding.embed(table.texts)
    np.save(out / "texts.npy", vectors.astype(np.float16))
    seconds = time.time() - started
    summary = {
        "view": view,
        "ticks": len(table.clip_ids), "clips": len(table.clip_rows), "texts": len(table.texts),
        "nodes": len(table.node_text), "seconds": round(seconds, 1),
        # A JSON view's nodes per tick are its document's tokens: the longest must fit the
        # JSON arm's positions (json_document.MAX_TOKENS), and is cut there otherwise.
        "max_nodes_per_tick": int(np.diff(table.node_ptr).max(initial=0)),
        "cost_usd_est": costs.estimate_cost(
            seconds, GRAPHS_RES.gpu, GRAPHS_RES.cpu, GRAPHS_RES.memory_mb / 1024
        ),
    }  # fmt: skip
    runs.write_record(out, {"stage": "e5_graphs", "config": config, "summary": summary})
    modal_app.volume.commit()
    print("GRAPHS", json.dumps(summary), flush=True)
    return {"key": key, **summary}


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=OVERFIT_RES.gpu,
    cpu=OVERFIT_RES.cpu,
    memory=OVERFIT_RES.memory_mb,
    timeout=40 * 60,
    retries=0,
)
def e5_overfit(graphs_key: str, steps: int = 300, windows: int = 16) -> dict[str, Any]:
    """Overfit one batch with each E5 arm on the real DINOv3 features (``stages.overfit``).

    The known-answer check of System 1's data path before stage 3: for each arm
    the button and camera losses on one fixed batch should fall towards zero.
    Loads only the annotated clips' feature rows. Prints one line per arm.

        uv run modal run src/mcgnn/modal_e5.py::e5_overfit --graphs-key <key>
    """
    import torch

    from mcgnn.configs.train import TrainConfig
    from mcgnn.modal_s2 import data_keys
    from mcgnn.qwen_fusion import E5_ARMS
    from mcgnn.stages.overfit import overfit

    started = time.time()
    graphs = (OUT_ROOT / "graphs" / graphs_key / "graphs.npz",
              OUT_ROOT / "graphs" / graphs_key / "texts.npy")  # fmt: skip
    sources = [
        (modal_app._result_dir(k), modal_app._result_dir(modal_app._labels_key(k)))
        for k in data_keys()["extracts"]
    ]
    results = {}
    for arm in E5_ARMS:  # the proposal's fabrics are checked by their own tests
        cfg = TrainConfig(fusion=arm)
        r = overfit(cfg, sources, graphs, torch.device("cuda"), steps, windows)
        results[arm] = {k: v for k, v in r.items() if k != "history"}
        results[arm]["loss_every_25"] = [h["loss"] for h in r["history"][::25]]
        print("OVERFIT", json.dumps(results[arm]), flush=True)
    seconds = time.time() - started
    cost = costs.estimate_cost(
        seconds, OVERFIT_RES.gpu, OVERFIT_RES.cpu, OVERFIT_RES.memory_mb / 1024
    )
    return {"graphs": graphs_key, "arms": results, "seconds": round(seconds, 1),
            "cost_usd_est": cost}  # fmt: skip


# Stage 3 (e5-plan.md, step 4): every clip, validation included, and the 30 s windows
# (user, 2026-10-14), annotated on several GPUs. The gate runs first.
STAGE2_RECORDS = ("af9d7fc6ae1a2c18", "dc53f78a9c49fbdc")  # stage 2, and its rerun at stage 3's
# batch sizes (the speed check): both must pass the gate, re-read with the current parser
STAGE3_PARTS = 16  # CPU containers building the sample in parallel
STAGE3_SHARDS = 8  # GPUs: 7 share the 4.8 s clips, the last annotates the windows
WINDOW_SHARD_FRAMES = 50_000  # all 300 windows (about 45,000 frames) in one chunk
WINDOW_SHARD_MEMORY_MB = 64 * 1024  # their frames, about 31 GB, held while they run


def _full_sources() -> dict[str, Any]:
    """Every cached extraction stage 3 annotates: the base, the kill supplement, the windows."""
    from mcgnn.modal_s2 import window_data_keys

    base, windows = _sources(), window_data_keys()
    return {
        "extracts": base["extracts"] + list(windows["extracts"]),
        "labels": base["labels"] + [modal_app._labels_key(k) for k in windows["extracts"]],
        "packs": base["packs"] + list(windows["packs"]),
        "n_shards": [*EXTRACT_SHARDS, modal_app.WINDOW_FEATURES.n_shards],
        "n_packs": [PackConfig().n_packs] * 2 + [modal_app.WINDOW_PACK.n_packs],
    }


def _full_sample_key(period: int) -> str:
    src = _full_sources()
    return runs.cache_key(
        "e5_sample_full", {"period": period, "parts": STAGE3_PARTS, **src},
        runs.stage_code_hash("mcgnn.stages.graph_sample"), ",".join(src["extracts"]),
    )[:16]  # fmt: skip


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=SAMPLE_RES.cpu,
    memory=SAMPLE_RES.memory_mb,
    timeout=60 * 60,  # about 750 clips per part at about 1.5 s each: about 20 min
    retries=0,
)
def e5_sample_part(part: int, period: int = 5) -> dict[str, Any]:
    """Part ``part`` of stage 3's sample (``graph_sample.run_full_part``); resumable."""
    from mcgnn.configs.extract import FeatureConfig
    from mcgnn.stages import graph_sample

    src = _full_sources()
    out = OUT_ROOT / "samples" / _full_sample_key(period)
    started = time.time()
    summary = graph_sample.run_full_part(
        [modal_app._result_dir(k) for k in src["extracts"]],
        [modal_app._result_dir(k) for k in src["labels"]],
        [modal_app._result_dir(k) for k in src["packs"]],
        src["n_shards"], src["n_packs"], FeatureConfig().ticks_per_step, period, out,
        part, STAGE3_PARTS, commit=modal_app.volume.commit,
    )  # fmt: skip
    summary["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, None, SAMPLE_RES.cpu, SAMPLE_RES.memory_mb / 1024
    )
    print("SAMPLE_PART", json.dumps(summary), flush=True)
    return summary


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    timeout=3 * 3600,
    retries=0,
)
def e5_stage3(period: int = 5, decoding: str = "instruct") -> dict[str, Any]:
    """Stage 3: the gate, the full sample, the annotation on ``STAGE3_SHARDS`` GPUs, the graphs.

    Refuses to start unless both stage-2 runs pass ``graph_gate`` re-read with
    the current parser. Every step is cached by key and resumable, so a rerun
    after a stop pays only for what is left. Prints one line per finished part.

        uv run modal run --detach src/mcgnn/modal_e5.py::e5_stage3
    """
    from mcgnn.stages import graph_gate, graph_sample

    for key in STAGE2_RECORDS:
        gate = graph_gate.check_stored(OUT_ROOT / "annotations" / key / "records.jsonl")
        print("GATE", key, json.dumps(gate), flush=True)
        if not gate["passed"]:
            return {"stopped": f"stage 2 run {key} fails the gate", "gate": gate}
    sample_key = _full_sample_key(period)
    out = OUT_ROOT / "samples" / sample_key
    parts = []
    for part in e5_sample_part.map(range(STAGE3_PARTS), kwargs={"period": period}):
        parts.append(part)
        print("PART", json.dumps(part), flush=True)
    modal_app.volume.reload()
    merged = graph_sample.merge_parts(out, STAGE3_PARTS)
    record = {"stage": "e5_sample_full", "summary": merged, "parts": parts}
    runs.write_record(out, record)
    modal_app.volume.commit()
    print("SAMPLE", sample_key, json.dumps(merged), flush=True)
    calls = []
    for shard in range(STAGE3_SHARDS):
        windows = shard == STAGE3_SHARDS - 1
        memory = WINDOW_SHARD_MEMORY_MB if windows else ANNOTATE_RES.memory_mb
        fn = e5_annotate.with_options(memory=memory) if windows else e5_annotate
        calls.append(fn.spawn(
            sample_key, period, decoding, shard=shard, n_shards=STAGE3_SHARDS,
            max_frames=WINDOW_SHARD_FRAMES if windows else 0, memory_mb=memory,
        ))  # fmt: skip
    annotated = []
    for shard, call in enumerate(calls):
        result = call.get()
        annotated.append(result)
        print("SHARD", shard, json.dumps({k: result.get(k) for k in (
            "key", "seconds_per_tick", "gpu_busy", "cost_usd_est", "chunks_resumed")}),
            flush=True)  # fmt: skip
    graphs = e5_graphs.remote(",".join(r["key"] for r in annotated))
    total = (
        sum(p["cost_usd_est"] for p in parts)
        + sum(r["cost_usd_est"] for r in annotated)
        + graphs.get("cost_usd_est", 0.0)
    )
    summary = {"sample": sample_key, "annotations": [r["key"] for r in annotated],
               "graphs": graphs["key"], "cost_usd_est": round(total, 2)}  # fmt: skip
    print("STAGE3", json.dumps(summary), flush=True)
    return summary


# System 1 training (e5-plan.md, step 5). The recipe is E4's T3 (modal_s2.e4_config: 12
# epochs, warmup 100, joint camera head, seed 0) with the graph arm in place of E4's
# targets and instructions, so E5 against E4-min changes what reads the graph only.
E5_GRAPHS = "d0ad0ece0b1d4f53"  # stage 3's graph table (status.md, 2026-10-14)
E5_HELD_OUT = ("kill_entity:zombie",)  # the held-out mob (user, 2026-10-14)
E5_TRAIN_RES = Resources(cpu=8.0, memory_mb=240 * 1024, gpu="H100")  # every feature in memory:
# the clips' 164 GB and the windows' 26 GB, with room to spare (training's default is 200 GB)
# The hard stop of one training run. E5's arms took 24-57 min; the proposal's patch
# transformer and JSON arms pass hundreds of tokens per step through their modules and are
# expected at 2-3 times arm A's 28 min (index.md of proposal-experiments): 3 hours.
E5_TRAIN_TIMEOUT = 3 * 3600
# A JSON view's per-token vectors are held in memory beside the features (about 35 GB for
# the full view, 10 GB for the commands view; graphs.json_vectors).
JSON_EXTRA_MEMORY_MB = 48 * 1024


def e5_train_resources(view: str) -> Resources:
    """What one arm's training asks for: ``E5_TRAIN_RES``, with more memory for a JSON view."""
    from dataclasses import replace

    from mcgnn.graphs.views import is_json

    if not is_json(view):
        return E5_TRAIN_RES
    return replace(E5_TRAIN_RES, memory_mb=E5_TRAIN_RES.memory_mb + JSON_EXTRA_MEMORY_MB)


# Rounds of message passing per arm (user, 2026-10-15): 4 for the graph arms, the smallest
# depth that reaches about 99% of the graphs' nodes, ticks, task nodes and patch routes
# (scripts/graph_reach.py); arm A the same 4 rounds, so that it differs from B only in
# attending to every node instead of along Qwen's edges (user, 2026-10-15).
E5_GRAPH_LAYERS = {"qwen_dense": 4, "qwen_transformer": 4, "qwen_gcn": 4}
# The proposal's fabrics (mcgnn.fabrics; features/proposal-experiments/index.md): 4 rounds
# each, as E5's arms.
E5_GRAPH_LAYERS |= {"gps_patches": 4, "gps_graph": 4, "gps_json": 4, "gps_structure": 4}
# Experiment 6: 4 rounds as every other arm (user, 2026-11-03; its past arrives in one hop).
E5_GRAPH_LAYERS["tconv_temporal"] = 4
E5_GRAPH_LAYERS["gps_dual"] = 4  # experiment 7: 4 rounds in each subsystem (user, 2026-11-04)
# The graph tables of the structure tests' views (graphs.views; user, 2026-10-15), built from
# stage 3's annotation (the same rows as E5_GRAPHS) by ``e5_train`` on first need. Listed
# here once built (status.md), so evaluation reads the table its arm was trained on.
E5_VIEW_GRAPHS: dict[str, str] = {
    "full": E5_GRAPHS,
    "phrases": "ede6dd585fab039a",
    "commands": "fb5c795a928f7381",
}


def split_arm(spec: str) -> tuple[str, str]:
    """``"qwen_dense:phrases"`` → (arm, view); a bare arm reads the full graph."""
    from mcgnn.graphs.views import GRAPH_VIEWS, is_json
    from mcgnn.qwen_fusion import QWEN_ARMS

    arm, _, view = spec.partition(":")
    view = view or "full"
    if arm not in QWEN_ARMS or view not in GRAPH_VIEWS:
        raise ValueError(f"unknown arm {spec!r}: arms {QWEN_ARMS}, views {GRAPH_VIEWS}")
    # The JSON fabric reads a document's tokens in order; every other arm a graph's nodes.
    if (arm == "gps_json") != is_json(view):
        raise ValueError(f"{spec!r}: gps_json reads the JSON views, and only it does")
    # Experiment 1's fabric reads no graph: the "none" view, and no other arm reads it.
    if (arm == "gps_patches") != (view == "none"):
        raise ValueError(f"{spec!r}: gps_patches reads the none view, and only it does")
    return arm, view


def reads_structure(arm: str) -> bool:
    """Whether ``arm`` reads its table's structural encodings (experiment 5)."""
    return arm in ("gps_structure", "gps_dual")  # experiment 7 reads the random-walk encodings


def _view_graphs(view: str, structure: bool = False) -> str:
    """The graph table key of ``view``: listed, else built now from stage 3's annotation.

    ``structure``: a table with the structural encodings (experiment 5), never
    one of the listed ones (built before encodings existed).
    """
    if view in E5_VIEW_GRAPHS and not structure:
        return E5_VIEW_GRAPHS[view]
    record = runs.read_record(OUT_ROOT / "graphs" / E5_GRAPHS)
    if record is None:
        raise FileNotFoundError(f"no record for the full graph table {E5_GRAPHS}")
    # With the encodings: the same view's table without them, whose graphs and text vectors
    # the new one must share (e5_graphs, ``texts_from``).
    plain = _view_graphs(view) if structure else ""
    built = e5_graphs.remote(",".join(record["config"]["annotations"]), view, structure, plain)
    print("VIEW_GRAPHS", view, "structure" if structure else "", json.dumps(built), flush=True)
    return built["key"]


# Windows per forward pass where the fabric's activations would not fit an H100 at the
# default 16 (the batch stays 64; gradients accumulate exactly, stages.train). Measured
# on the CPU (2026-11-03, the autograd-saved tensors of one forward at the trained size):
# experiment 1's fabric saves about 105 GB per 16 windows (577 tokens, MLPs 7,812 wide, in
# float32); experiments 2 and 5 about 27 and 29 GB. The JSON fabric was not measured (its
# tables were not built yet): up to about 990 tokens a step, so it gets 8 to be safe.
E5_MICRO_BATCH = {"gps_patches": 4, "gps_json": 8}
# Experiment 7 (2026-11-04, measured on the CPU at the trained size): about 69 GB per 16 windows
# (its vision subsystem is a 577-token GPS), too close to the H100's 80 GB.
E5_MICRO_BATCH["gps_dual"] = 8
# Probability that a training tick's commands are dropped (graphs.command_drop): experiment 6
# only (user, 2026-11-03: "let's do the 50%").
E5_COMMAND_DROP = {"tconv_temporal": 0.5}


def e5_config(arm: str, seed: int = 0, view: str = "full") -> Any:
    """The training config of one E5 arm (``qwen_fusion.QWEN_ARMS``) reading ``view``."""
    from mcgnn.configs.train import TrainConfig
    from mcgnn.modal_app import HEADS_TRAIN
    from mcgnn.modal_s2 import E4_EPOCHS
    from mcgnn.qwen_fusion import FABRIC_ARMS

    # The proposal's fabrics read DINOv3's CLS as the base transformer's first token (user,
    # 2026-11-03); E5's arms the learned token they were trained with.
    micro_batch = {"micro_batch": E5_MICRO_BATCH[arm]} if arm in E5_MICRO_BATCH else {}
    # Experiment 6 drops half the training ticks' commands (user, 2026-11-03).
    commands = {"command_drop": E5_COMMAND_DROP[arm]} if arm in E5_COMMAND_DROP else {}
    return TrainConfig(
        **{**HEADS_TRAIN, "epochs": E4_EPOCHS}, camera_head="joint", fusion=arm, seed=seed,
        exclude_events=E5_HELD_OUT, graph_layers=E5_GRAPH_LAYERS[arm], graph_view=view,
        cls_token=arm in FABRIC_ARMS, **micro_batch, **commands,
    )  # fmt: skip


def _e5_extracts() -> tuple[str, ...]:
    from mcgnn.modal_s2 import window_data_keys

    return tuple(_sources()["extracts"]) + tuple(window_data_keys()["extracts"])


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    # The graph tables a launch needs are built one after another before any training
    # starts (``_view_graphs``; up to six for the proposal's nine arms), then each training
    # may run to its own stop. A coordinator that stops cancels the trainings it started, so
    # its stop covers both; waiting costs about $0.06 an hour (``modal_app.COORD_RES``).
    timeout=E5_TRAIN_TIMEOUT + 3 * 3600,
    retries=0,
)
def e5_train(arms: str = "qwen_gcn", seed: int = 0, parallel: bool = True) -> dict[str, Any]:
    """Train E5's arms (comma-separated, in order) on one H100 each; cached by key.

    An arm is ``<arm>`` or ``<arm>:<view>`` (``split_arm``): ``qwen_dense:phrases``
    is arm A's module reading the "phrases" view (``graphs.views``). A view's
    graph table is built first if it is not listed (``_view_graphs``).
    ``parallel``: all at once, else one after another in the given order (to
    watch the workspace's usage limit between runs). A run that stops resumes
    from its last epoch when launched again (``stages.train``).

        uv run modal run --detach src/mcgnn/modal_e5.py::e5_train --arms qwen_gcn
    """
    names = [a.strip() for a in arms.split(",") if a.strip()]
    specs = {name: split_arm(name) for name in names}  # raises on an unknown arm or view
    graphs = {
        (view, reads_structure(arm)): _view_graphs(view, reads_structure(arm))
        for arm, view in specs.values()
    }
    extracts = _e5_extracts()
    resources = {name: e5_train_resources(view) for name, (_, view) in specs.items()}
    fns = {
        name: modal_app.train.with_options(
            gpu=res.gpu, memory=res.memory_mb, timeout=E5_TRAIN_TIMEOUT
        )
        for name, res in resources.items()
    }
    out: dict[str, Any] = {}

    def report(arm: str, result: dict[str, Any]) -> None:
        keep = ("key", "best_val_loss", "n_train", "n_val", "n_held_out", "train_seconds",
                "load_seconds", "cost_usd_est")  # fmt: skip
        out[arm] = {k: result.get(k, result.get("summary", {}).get(k)) for k in keep}
        print("TRAINED", arm, json.dumps(out[arm]), flush=True)

    def cls_keys(cfg: Any) -> tuple[str, ...]:  # the CLS result of each extraction, if read
        return tuple(modal_app.cls_key(k) for k in extracts) if cfg.cls_token else ()

    configs = {name: e5_config(arm, seed, view) for name, (arm, view) in specs.items()}
    args = {
        name: (
            configs[name],
            extracts,
            (),
            graphs[view, reads_structure(arm)],
            resources[name],
            cls_keys(configs[name]),
        )
        for name, (arm, view) in specs.items()
    }
    if parallel:
        calls = {a: fns[a].spawn(*args[a]) for a in names}
        for a in names:
            report(a, calls[a].get())
    else:
        for a in names:
            report(a, fns[a].remote(*args[a]))
    return out


# ---- Step 6: closed-loop evaluation (features/system2-graph/e5-evaluation.md) ---------------

# The trained arms' run keys (status.md). Read from the records, not recomputed from the
# current code, so a later code change cannot point an evaluation at a policy never trained.
# Seed 0. The first two arms trained with 2 rounds of message passing (before
# E5_GRAPH_LAYERS); an arm with 4 rounds is listed under its own name once trained.
E5_TRAINED = {
    "qwen_gcn@2": "de276ca181eb481ed512f48dfcc8f6bb44135cbed63a8bc6ae6d68df96223ff2",
    "qwen_transformer@2": "78ee3723fc53c5f236f626a742b1f412e785897fa0b7d14b1524224ac015f9c8",
    "qwen_transformer@4": "1f9e2401a15789155444b91a2d5dd7b08571c9f615de3f260c41ffc595083047",
    "qwen_dense@4": "2a143a4f26cc9e723762455fa05f8b11fe7ee22158b9a87b4c0823295dd740f5",
    "qwen_dense:phrases@4": "df3a4a01b9dfd1b894c9a8e89dda968054773a3178ff284fc3294ea5f28676d8",
    "qwen_transformer:commands@4": (
        "5d10ba44c1f9238ca8132b2ef4034400b65592d1cdfbbb397654cc0dd677ee20"
    ),
}
# The full evaluations behind E5's results (features/system2-graph/e5-results/index.md):
# arm -> evaluation key (results/<key>/ on the user's Volume). All 30 trials per task,
# each in its own world (the same worlds for every arm), 600-tick episodes, no command
# history, 8 workers; A and B also played the crafting table, the tests did not.
E5_EVALUATED = {
    "qwen_dense@4": "ff72c14a9f44e430f75904a1ad7cb22bad2c118c246a3f76d88cf186412708d6",
    "qwen_transformer@4": "991c680a4e63e444859d59d54287f1e1b89a09c29d3def658b53d4e3c95de3b5",
    "qwen_dense:phrases@4": "4a65b2ef898a6ee6799525e897d25e71def952ef3d877b97b70df185ac7dbaf5",
    "qwen_transformer:commands@4": (
        "797a121e9ceb1177a1c69fe15cbfefa9fc4f5623a1f20dcaa968799cc487c8cd"
    ),
}
E5_EVAL_TASKS = ("kill_entity:sheep", "craft_item:crafting_table", "kill_entity:zombie")
# Qwen's container: the annotation's GPU and settings (stage 3: H100, instruct decoding,
# JSON answers, vLLM's own attention backend). It stays up between ticks; this long idle
# after the last call ends it once the evaluation is over.
SYSTEM2_IDLE_S = 120
# The GPUs Qwen's evaluation container accepts. Modal may place an H100 request on an H200
# (it did for experiment 6, 2026-11-03); the user accepted it that day ("I don't mind using an
# H200"). Both are Hopper GPUs; experiments 1-5a's Qwen ran on H100s.
QWEN_EVAL_GPUS = ("H100", "H200")
SYSTEM2_DECODING = "instruct"
E5_EVAL_TIMEOUT = 3 * 3600  # Qwen's answers lengthen each episode; a hard stop all the same
_ENGINE: Any = None  # the loaded vLLM engine, kept by the warm container between ticks
_STARTED = time.time()  # this container's start, for its cost
# Downloading Qwen's weights only waits on the network and the Volume: two cores and
# a little memory. 18.0 GiB at the pinned revision (16 files, checked 2026-10-18).
FETCH_RES = Resources(cpu=2.0, memory_mb=4096)
FETCH_TIMEOUT_S = 30 * 60


@app.function(
    image=vllm_image,  # Qwen's own image: built here once, then reused by system2_tick
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=FETCH_RES.cpu,
    memory=FETCH_RES.memory_mb,
    secrets=[modal_app.hf_secret],  # not needed for Qwen (public); avoids anonymous rate limits
    timeout=FETCH_TIMEOUT_S,
    retries=0,
)
def e5_fetch_qwen() -> dict[str, Any]:
    """Cache the pinned Qwen3.5-9B on the Volume, where ``system2_tick`` loads it from.

    For a workspace whose Volume does not have it yet (the teammate's,
    2026-10-17; before that the E2 probe cached it). Writes
    ``hf-cache/Qwen--Qwen3.5-9B--<revision>/`` and its ``.complete`` marker
    only after checking every file's size against the Hub
    (``system2.cache_snapshot``). Already cached: returns at once. No GPU.
    Prints ``FETCHED`` with the manifest and the estimated cost.

        uv run modal run src/mcgnn/modal_e5.py::e5_fetch_qwen
    """
    from mcgnn.system2 import PINNED_REVISIONS, cache_snapshot

    root = str(modal_app.VOLUME_ROOT / "hf-cache")
    target, manifest = cache_snapshot(root, SYSTEM2_MODEL, PINNED_REVISIONS[SYSTEM2_MODEL])
    modal_app.volume.commit()  # a container that stops uncommitted loses its writes
    seconds = time.time() - _STARTED
    result = {
        "path": str(target),
        **manifest,
        "container_seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(
            seconds, None, FETCH_RES.cpu, FETCH_RES.memory_mb / 1024
        ),
    }
    print("FETCHED", json.dumps(result), flush=True)
    return result


@app.function(
    image=vllm_image,
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=ANNOTATE_RES.gpu,
    cpu=ANNOTATE_RES.cpu,
    memory=ANNOTATE_RES.memory_mb,
    timeout=E5_EVAL_TIMEOUT,
    scaledown_window=SYSTEM2_IDLE_S,
    max_containers=1,  # one engine answers every slot of the evaluation, in one batch per call
    retries=0,
)
def system2_tick(data: list[dict[str, Any]]) -> dict[str, Any]:
    """One System 2 tick for the evaluation's slots at it (``graphs.live.serve``).

    The engine is the annotation's (``e5_annotate``): the pinned Qwen3.5-9B
    from the Volume, ``SYSTEM2_DECODING``, JSON answers, vLLM's default
    attention backend on the H100. Loaded on the first call (the coordinator
    sends an empty one while the games launch) and kept while the container
    is warm. Returns the answers, the graph code's fingerprint, and how long
    this container has been up.
    """
    from mcgnn.graphs import live
    from mcgnn.graphs.vllm_engine import VllmEngine
    from mcgnn.system2 import PINNED_REVISIONS, snapshot_dir

    global _ENGINE
    if _ENGINE is None:
        device = _device_name()
        if not any(gpu.lower() in device.lower() for gpu in QWEN_EVAL_GPUS):
            raise RuntimeError(f"asked for {ANNOTATE_RES.gpu} but the device is {device}")
        print("QWEN_DEVICE", device, flush=True)  # which GPU answered, for the record
        revision = PINNED_REVISIONS[SYSTEM2_MODEL]
        weights = snapshot_dir(str(modal_app.VOLUME_ROOT / "hf-cache"), SYSTEM2_MODEL, revision)
        if not (Path(weights) / ".complete").exists():
            raise FileNotFoundError(f"no cached weights at {weights}")
        started = time.time()
        _ENGINE = VllmEngine(weights, decoding=SYSTEM2_DECODING)
        print("LOADED", round(time.time() - started, 1), "s on", device, flush=True)
    out = live.serve(_ENGINE, data)
    out["container_seconds"] = round(time.time() - _STARTED, 1)
    return out


def system2_settings(resources: dict[str, Any] | None = None) -> dict[str, Any]:
    """What decides Qwen's answers at evaluation (part of the evaluation's key).

    ``resources``: where Qwen runs; by default Modal's container
    (``ANNOTATE_RES``). The Colab runner passes its own (``mcgnn.colab.run``).
    """
    from mcgnn.graphs.live import code_fingerprint
    from mcgnn.graphs.vllm_engine import DECODINGS
    from mcgnn.system2 import PINNED_REVISIONS

    return {
        "model": SYSTEM2_MODEL,
        "revision": PINNED_REVISIONS[SYSTEM2_MODEL],
        "vllm": VLLM_VERSION,
        "decoding": SYSTEM2_DECODING,
        "decoding_settings": asdict(DECODINGS[SYSTEM2_DECODING]),
        "graph_code": code_fingerprint(),
        "resources": resources
        or {
            "gpu": ANNOTATE_RES.gpu,
            "cpu": ANNOTATE_RES.cpu,
            "memory_mb": ANNOTATE_RES.memory_mb,
            "idle_seconds": SYSTEM2_IDLE_S,
        },
    }


def e5_eval_config(
    tasks: str = ",".join(E5_EVAL_TASKS),
    trials: int = 30,
    workers: int = 8,
    videos: int = 30,
    max_steps: int = 0,
    vary_worlds: bool = True,
    history_ticks: int = 3,
    indices: str = "",
) -> Any:
    """The ``EvalConfig`` of an E5 evaluation (``e5_evaluate``'s arguments; also Colab's)."""
    from mcgnn.configs.evaluate import EvalConfig

    return EvalConfig(
        tasks=tuple(t.strip() for t in tasks.split(",") if t.strip()),
        trials=trials,
        workers=workers,
        videos_per_task=videos,
        trial_indices=tuple(int(i) for i in indices.split(",") if i.strip()),
        system2=SYSTEM2_MODEL,
        system2_prompt="graph",
        max_steps_override=max_steps or None,
        vary_worlds=vary_worlds,
        system2_history_ticks=history_ticks,
    )


def _check_same_graphs(table: Any, base: Any, base_key: str) -> None:
    """Raise unless ``table`` equals ``base`` in every array but the structural encodings."""
    from dataclasses import fields

    import numpy as np

    from mcgnn.graphs.tensors import STRUCTURE_FIELDS

    for f in fields(table):
        if f.name in STRUCTURE_FIELDS:
            continue
        mine, theirs = getattr(table, f.name), getattr(base, f.name)
        same = mine == theirs if isinstance(mine, (str, list)) else np.array_equal(mine, theirs)
        if not same:
            raise ValueError(f"the table differs from {base_key}'s in {f.name!r}")


def e5_graphs_key(arm: str) -> str:
    """The graph table an ``E5_TRAINED`` arm (``<arm>[:<view>]@<rounds>``) was trained on."""
    return E5_VIEW_GRAPHS[split_arm(arm.partition("@")[0])[1]]


def trained_graphs_key(train_key: str) -> str:
    """The graph table a training run read, from its own record.

    ``modal_app.train`` writes the record's ``upstream`` as the extractions
    followed by ``|graphs:<key>``. Reading it there means an evaluation always
    seeds its text vectors, and packs its live graphs, from the table its
    policy was trained on, including a view's table that ``e5_train`` built
    on first need and nobody has listed in ``E5_VIEW_GRAPHS`` yet.
    """
    record = runs.read_record(modal_app._result_dir(train_key))
    if record is None:
        raise FileNotFoundError(f"no completed training record for {train_key}")
    _, found, graphs = str(record.get("upstream", "")).partition("|graphs:")
    if not found:
        raise ValueError(f"training run {train_key} read no graph table")
    return graphs


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    cpu=modal_app.COORD_RES.cpu,
    memory=modal_app.COORD_RES.memory_mb,
    nonpreemptible=modal_app.COORD_RES.nonpreemptible,
    # The coordinator only waits. Its stop also counts the time the evaluation waits for a
    # GPU, which on 2026-11-03 passed 2 h and stopped three evaluations mid-run. The GPU
    # container keeps its own E5_EVAL_TIMEOUT from when it starts; waiting here costs about
    # $0.06 an hour (modal_app.COORD_RES).
    timeout=E5_EVAL_TIMEOUT + 9 * 3600,
    retries=0,
)
def e5_evaluate(
    arm: str = "qwen_gcn@2",
    tasks: str = ",".join(E5_EVAL_TASKS),
    trials: int = 30,
    workers: int = 8,
    videos: int = 30,
    minutes: int = E5_EVAL_TIMEOUT // 60,
    max_steps: int = 0,
    vary_worlds: bool = True,
    history_ticks: int = 3,
    train_key: str = "",
    indices: str = "",
) -> dict[str, Any]:
    """Closed-loop evaluation of a trained arm with Qwen's live graphs; cached by key.

    ``arm``: a name in ``E5_TRAINED`` (``<arm>[:<view>]@<rounds>``); its view's
    graph table (``E5_VIEW_GRAPHS``; with ``train_key``, the table that run's
    record names, ``trained_graphs_key``) seeds the text vectors and sets the
    view the live graphs are packed in. An arm of the ``none`` view reads no
    Qwen node and is evaluated without Qwen (``stages.evaluate.NO_QWEN``).

    ``max_steps``: a longer episode budget in game ticks for every task (0: each
    task's published cap); successes within the published cap are still
    reported from the same trials (``EvalConfig.max_steps_override``).
    ``vary_worlds``: each trial in its own world (``EvalConfig.vary_worlds``;
    user, 2026-10-14), the same worlds for every arm.
    ``history_ticks``: earlier choices shown to the choose call (0: none, the
    ablation without command history; ``EvalConfig.system2_history_ticks``).
    ``indices``: comma-separated trial indices to run alone, each recorded on
    video (a replay of particular trials, with their usual seeds and worlds).
    ``train_key``: the trained policy's run key (``e5_train`` prints it), for
    an arm not yet listed in ``E5_TRAINED``; else the arm's listed key.
    ``minutes``: the evaluation's hard stop (at most ``E5_EVAL_TIMEOUT``); Qwen's
    container stops ``SYSTEM2_IDLE_S`` after its last call, so a stopped or
    hung evaluation does not keep it billing.

    The E4 evaluation stage (``modal_app.evaluate``: the same tasks, worlds,
    trial seeds, caps and success checks) with System 2 answering in
    ``system2_tick``. Prints ``EVALUATED`` with each task's successes.

        uv run modal run --detach src/mcgnn/modal_e5.py::e5_evaluate --arm qwen_gcn
    """
    from mcgnn.stages.evaluate import NO_QWEN

    cfg = e5_eval_config(
        tasks, trials, workers, videos, max_steps, vary_worlds, history_ticks, indices
    )
    limit = min(minutes * 60, E5_EVAL_TIMEOUT)
    fn = modal_app.evaluate.with_options(timeout=limit)
    # A policy that reads no Qwen node (the "none" view, the proposal's experiment 1) is
    # evaluated without Qwen: its container is never started (stages.evaluate.NO_QWEN).
    reads_qwen = split_arm(arm.partition("@")[0])[1] != "none"
    result = fn.remote(
        cfg,
        train_key or E5_TRAINED[arm],
        system2_function_id=system2_tick.object_id if reads_qwen else "",
        system2_settings=system2_settings() if reads_qwen else NO_QWEN,
        graphs_key=trained_graphs_key(train_key) if train_key else e5_graphs_key(arm),
        timeout_s=limit,
    )
    summary = result.get("summary", result)
    rates = {
        task: f"{v['successes']}/{v['trials_scored']}"
        for task, v in summary.get("per_task", {}).items()
    }
    print("EVALUATED", arm, json.dumps({"key": result.get("key"), "successes": rates,
          "cost_usd_est": result.get("cost_usd_est")}), flush=True)  # fmt: skip
    return result
