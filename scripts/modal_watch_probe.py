"""Gate G1 of E4-min (features/system2-graph): does Qwen see which way the sheep left the view?

The agent's System 2 call in E4-min is ``mcgnn.system2.Watcher``: 3 frames
(steps t-4, t-2, t of the 5 since its last call) and its own note. This probe
asks it exactly that, on the 77 SAM 2 calibration clips
(``scripts/modal_target_check.py``), where SAM's masks give the truth:

- **exits:** SAM's sheep mask (≥ ``MIN_MASK_PX`` pixels) touches the left or
  right frame edge at step s and is empty at s + 1. The call is at t = s + 1,
  so the last image no longer shows the sheep. Truth: the exit side.
- **controls:** the sheep is in SAM's mask at t-4, t-2 and t, within
  ``CONTROL_NEAR_HIT`` steps before the hit step (where SAM is reliable;
  E2b's audit found SAM drifting away from it). Truth: in the last image,
  inside the mask (±10 px), no exit side.

Every call starts with no note (a first look), so this measures what one
call can see; the note's carry-over is exercised online.

Pass (fixed before the run): exit side right on ≥ 80% of exits. Also
reported: on controls, "in_last_image" true, the point within 10 px of
SAM's mask, a wrong exit side; JSON validity; latency per call and peak GPU
memory at the evaluation's batch (one call per running trial, up to 6).

One CPU container prepares the frames (decoded at full resolution from the
packs), one L4 runs the 9B. Keys hash the inputs and the scripts, so a
relaunch returns the stored result. Hard stops: 15 min each; ``retries=0``.

    uv run modal run scripts/modal_watch_probe.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal
import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_grounding_probe as gp
import modal_qwen_probe as e2
import modal_target_check as calib

from mcgnn import costs, runs
from mcgnn.modal_app import VOLUME_MOUNT, hf_secret, volume

HERE = Path(__file__).resolve().parent
image = gp.image.add_local_file(HERE / "modal_grounding_probe.py", "/root/modal_grounding_probe.py")
app = modal.App("mcgnn-watch-probe", image=image)

MODEL = "qwen3.5-9b"
MIN_MASK_PX = gp.MIN_MASK_PX
EDGE_PX = 20  # the mask touches the edge if it reaches within this many pixels
CONTROL_NEAR_HIT = 4  # controls end at most this many steps before the hit step
N_CONTROLS = 40
SEED = 0
BATCH = 6  # the evaluation's workers: at most one call per running trial
PASS = {"exit_side": 0.80}
OUT_ROOT = Path(VOLUME_MOUNT) / "checks" / "watch-probe"
LOCAL_OUT = Path("outputs") / "watch_probe"


def _scripts_sha256() -> str:
    h = hashlib.sha256()
    for name in (
        "modal_watch_probe.py", "modal_grounding_probe.py", "modal_qwen_probe.py",
        "modal_target_check.py",
    ):  # fmt: skip
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def exit_events(seen: npt.NDArray[np.bool_], masks: npt.NDArray[np.bool_]) -> list[tuple[int, str]]:
    """``(t, side)`` per exit: visible and touching an edge at t - 1, gone at t.

    Args:
        seen: ``(S,)`` whether SAM's mask has at least ``MIN_MASK_PX`` pixels.
        masks: ``(S, 360, 640)`` SAM's pixel masks.
    """
    out = []
    width = masks.shape[2]
    for t in range(1, len(seen)):
        if seen[t - 1] and not seen[t]:
            cols = np.nonzero(masks[t - 1].any(0))[0]
            if cols.min() < EDGE_PX:
                out.append((t, "left"))
            elif cols.max() >= width - EDGE_PX:
                out.append((t, "right"))
    return out


def control_steps(seen: npt.NDArray[np.bool_], hit: int) -> list[int]:
    """Steps t (at least 4) with the sheep seen at t-4, t-2 and t, shortly before the hit."""
    last = min(hit, len(seen) - 1)
    return [
        t
        for t in range(4, last + 1)
        if hit - t <= CONTROL_NEAR_HIT and seen[t - 4] and seen[t - 2] and seen[t]
    ]


def score(case: dict[str, Any], answer: Any, mask: npt.NDArray[np.bool_] | None) -> dict[str, Any]:
    """One case's scores against its truth."""
    if case["kind"] == "exit":
        return {
            "exit_side_ok": answer.exit_side == case["side"],
            "said_visible": answer.point is not None,
        }
    near = gp.score_point(gp.SHEEP, answer.point, mask, None)["sheep_10px"]
    return {"visible_ok": answer.point is not None, "point_10px": bool(near),
            "false_exit": answer.exit_side is not None}  # fmt: skip


@app.function(volumes={VOLUME_MOUNT: volume}, cpu=8.0, memory=16 * 1024, timeout=15 * 60,
              retries=0, scaledown_window=2)  # fmt: skip
def prepare() -> dict[str, Any]:
    """Build the cases (frames at full resolution, truths) and store them as one file."""
    started = time.time()
    sources = calib.load_sources()
    config = {"calibration": gp.CALIBRATION_KEY, "min_mask_px": MIN_MASK_PX, "edge_px": EDGE_PX,
              "near_hit": CONTROL_NEAR_HIT, "n_controls": N_CONTROLS, "seed": SEED,
              "scripts": _scripts_sha256()}  # fmt: skip
    key = runs.cache_key("watch_probe_cases", config, config["scripts"])[:16]
    path, meta_path = OUT_ROOT / f"cases-{key}.npz", OUT_ROOT / f"cases-{key}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    gp._check_calibration()
    sam = e2._read_npz(gp.CALIB_DIR / "sam_masks.npz")
    index = {s["name"]: i for i, s in enumerate(sources)}
    clips: list[tuple[str, int, int]] = []  # (clip id, source, shard), in SAM's order
    for split in calib.SPLITS:
        z = e2._read_npz(gp.CALIB_DIR / f"tokens-{split}.npz", ("clip_ids", "source", "shard"))
        for c, src, sh in zip(z["clip_ids"], z["source"], z["shard"], strict=True):
            clips.append((str(c), index[str(src)], int(sh)))
    assert [c[0] for c in clips] == [str(c) for c in sam["clip_ids"]], "clip order differs"
    ticks = sources[0]["ticks"]
    exits, controls = [], []
    for j in range(len(clips)):
        a, b = int(sam["step_offsets"][j]), int(sam["step_offsets"][j + 1])
        masks = np.unpackbits(sam["pixels_packed"][a:b], axis=-1).astype(bool)
        seen = masks.reshape(len(masks), -1).sum(1) >= MIN_MASK_PX
        exits += [
            {"kind": "exit", "clip": j, "t": t, "side": side, "row": a + t}
            for t, side in exit_events(seen, masks)
        ]
        controls += [
            {"kind": "control", "clip": j, "t": t, "side": None, "row": a + t}
            for t in control_steps(seen, int(sam["hit_step"][j]))
        ]
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(controls), min(N_CONTROLS, len(controls)), replace=False).tolist())
    cases = exits + [controls[i] for i in pick]
    read = gp._raw_reader(
        sources,
        sorted({(clips[c["clip"]][1], clips[c["clip"]][2], clips[c["clip"]][0]) for c in cases}),
    )

    def frames_of(case: dict[str, Any]) -> list[npt.NDArray[np.uint8]]:
        cid, src, _ = clips[case["clip"]]
        steps = [max(case["t"] - 4, 0), max(case["t"] - 2, 0), case["t"]]
        return e2.decode_frames(read(src, cid)[1], [s * ticks for s in steps])

    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(frames_of, cases))
    arrays = {
        "frames": np.stack([np.stack(f) for f in frames]),  # (N, 3, 360, 640, 3)
        "kind": np.array([c["kind"] for c in cases]),
        "side": np.array([c["side"] or "" for c in cases]),
        "clip_id": np.array([clips[c["clip"]][0] for c in cases]),
        "t": np.array([c["t"] for c in cases]),
        "mask_packed": np.stack([sam["pixels_packed"][c["row"]] for c in cases]),
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp()) / "cases.npz"
    np.savez(local, **arrays)
    shutil.copyfile(local, path.with_suffix(".partial"))
    os.replace(path.with_suffix(".partial"), path)
    seconds = time.time() - started
    meta = {
        "key": key, "path": str(path), "config": config, "n_exits": len(exits),
        "n_controls": len(pick), "n_controls_available": len(controls),
        "seconds": round(seconds, 1), "cost_usd_est": costs.estimate_cost(seconds, None, 8.0, 16.0),
    }  # fmt: skip
    meta_path.write_text(json.dumps(meta, indent=2))
    volume.commit()
    return meta


@app.function(volumes={VOLUME_MOUNT: volume}, secrets=[hf_secret], gpu="L4", cpu=4.0,
              memory=32 * 1024, timeout=15 * 60, retries=0, scaledown_window=2)  # fmt: skip
def probe(cases_meta: dict[str, Any]) -> dict[str, Any]:
    """Run the Watcher over every case; store and return the scores."""
    import torch

    from mcgnn import system2
    from mcgnn.modal_app import _environment

    started = time.time()
    repo, revision = e2.MODELS[MODEL]
    config = {"model": MODEL, "revision": revision, "cases": cases_meta["key"], "batch": BATCH,
              "prompt": system2.WATCH_PROMPT, "scripts": _scripts_sha256(),
              "system2_code": runs.stage_code_hash("mcgnn.system2")}  # fmt: skip
    key = runs.cache_key("watch_probe", config, config["scripts"], cases_meta["key"])[:12]
    out = OUT_ROOT / cases_meta["key"] / f"{MODEL}-{key}"
    if (out / "results.json").exists():
        return json.loads((out / "results.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = e2._read_npz(Path(cases_meta["path"]))
    pointer = system2.Pointer(repo, revision, "cuda", weights_dir=str(e2._weights(repo, revision)))
    watcher = system2.Watcher(pointer)
    clips = [list(f) for f in data["frames"]]
    watcher.watch(
        clips[:BATCH], ["kill_entity:sheep"] * BATCH, [system2.NO_MEMORY] * BATCH
    )  # warm-up
    torch.cuda.reset_peak_memory_stats()
    answers, call_seconds = [], []
    for b in range(0, len(clips), BATCH):
        chunk = clips[b : b + BATCH]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        answers += watcher.watch(
            chunk, ["kill_entity:sheep"] * len(chunk), [system2.NO_MEMORY] * len(chunk)
        )
        torch.cuda.synchronize()
        call_seconds.append(time.perf_counter() - t0)
    records = []
    for i, a in enumerate(answers):
        case = {"kind": str(data["kind"][i]), "side": str(data["side"][i]) or None}
        mask = np.unpackbits(data["mask_packed"][i], axis=-1).astype(bool)
        records.append({**case, "clip_id": str(data["clip_id"][i]), "t": int(data["t"][i]),
                        "valid": a.valid, "point": a.point, "exit_side": a.exit_side,
                        "memory": a.memory, "text": a.text, **score(case, a, mask)})  # fmt: skip
    ex = [r for r in records if r["kind"] == "exit"]
    co = [r for r in records if r["kind"] == "control"]
    observed = {
        "exit_side": e2._rate([r["exit_side_ok"] for r in ex]),
        "exit_said_visible": e2._rate([r["said_visible"] for r in ex]),
        "control_visible": e2._rate([r["visible_ok"] for r in co]),
        "control_point_10px": e2._rate([r["point_10px"] for r in co]),
        "control_false_exit": e2._rate([r["false_exit"] for r in co]),
        "json_valid": e2._rate([r["valid"] for r in records]),
    }
    seconds = time.time() - started
    result = {
        "key": key, "out_dir": str(out), "config": config, "cases": cases_meta,
        "observed": observed,
        "pass": {"exit_side": (observed["exit_side"]["rate"] or 0) >= PASS["exit_side"]},
        "latency": {"batch": BATCH, "call_s_median": round(float(np.median(call_seconds)), 2),
                    "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)},
        "linear_attention": pointer.linear_attention, "environment": _environment(),
        "seconds": round(seconds, 1),
        "cost_usd_est": costs.estimate_cost(seconds, "L4", 4.0, 32.0),
        "per_case": records,
    }  # fmt: skip
    (out / "results.json").write_text(json.dumps(result, indent=2, default=e2._jsonable))
    volume.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    """Prepare the cases, run the probe, print the verdict, download the results."""
    meta = prepare.remote()
    print(f"cases {meta['key']}: {meta['n_exits']} exits, {meta['n_controls']} controls "
          f"(cost ≈ ${meta['cost_usd_est']})")  # fmt: skip
    if meta["n_exits"] < 10:  # gate: too few exits to judge
        raise SystemExit("too few exit cases; not launching the GPU")
    r = probe.remote(meta)
    o = r["observed"]
    verdict = "PASS" if r["pass"]["exit_side"] else "FAIL"
    print(f"\n{MODEL}  G1 {verdict} (exit side ≥ {PASS['exit_side']})")
    for k, v in o.items():
        print(f"  {k:20s} {v['rate']} [{v.get('wilson95')}] n={v['n']}")
    print(f"  latency {r['latency']}; {r['linear_attention']}")
    print(f"  {r['seconds']} s, ≈ ${r['cost_usd_est']}")
    local = LOCAL_OUT / Path(r["out_dir"]).relative_to(OUT_ROOT)
    local.mkdir(parents=True, exist_ok=True)
    (local / "results.json").write_text(json.dumps(r, indent=2, default=str))
    print(f"  wrote {local}/results.json")
