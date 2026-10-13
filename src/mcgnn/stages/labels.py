"""Stage 2b: continuous camera labels, in degrees, for an existing extract result.

The extract stage stores camera actions only as VPT's 121 classes. The flow
camera head (``mcgnn.policy.FlowCameraHead``) learns continuous degrees, and
every head is scored in degrees, so this stage recovers them from the raw
clips in the packs (``mcgnn.stages.pack``). It needs no GPU and leaves the
extract result, and so its cache key, untouched.

For each extract shard it writes ``shards/shard-KKK.camera_deg.npy``:
``(N_steps, ticks, 2)`` float32 [pitch, yaw] degrees, row for row aligned
with that shard's labels.

**Check:** the degrees are re-quantised with the simulator's codec, exactly as
the extract stage did, and must reproduce every stored camera class. Any
mismatch (a misaligned clip, step or tick) stops the stage.
"""

from __future__ import annotations

import io
import json
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from mcgnn.stages.pack import read_pack

if TYPE_CHECKING:
    from pathlib import Path


def _clip_degrees(parquet: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Raw GameWAM actions → ``(T, 22)`` float32 vectors and ``(T, 2)`` camera degrees."""
    import pandas as pd

    table = pd.read_parquet(io.BytesIO(parquet))
    actions = np.stack(list(table["action"])).astype(np.float32)
    return actions, actions[:, 0:2].copy()


def run(extract_dir: Path, pack_dir: Path, result_dir: Path) -> dict[str, Any]:
    """Write camera-degree labels for every shard of ``extract_dir``; return a summary."""
    from mcgnn.actions import VPTActionCodec, gamewam_to_env

    started = time.time()
    codec = VPTActionCodec()
    shards = sorted((extract_dir / "shards").glob("shard-*.labels.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards under {extract_dir / 'shards'}")
    wanted: set[str] = set()
    for path in shards:
        with np.load(path) as z:
            wanted.update(str(c) for c in z["clip_ids"])

    # Every pack is read once, as a large file; only the parquet bytes are kept.
    actions: dict[str, np.ndarray] = {}
    for index in sorted((pack_dir / "packs").glob("pack-*.index.json")):
        pack = int(index.name.removeprefix("pack-").removesuffix(".index.json"))
        for row, parquet, _video in read_pack(pack_dir, pack):
            if str(row["clip_id"]) in wanted:
                actions[str(row["clip_id"])] = _clip_degrees(parquet)[0]
    if missing := wanted - set(actions):
        raise FileNotFoundError(
            f"{len(missing)} clips not in the packs, e.g. {sorted(missing)[:3]}"
        )

    (result_dir / "shards").mkdir(parents=True, exist_ok=True)
    n_steps_total = 0
    for path in shards:
        out = result_dir / "shards" / path.name.replace(".labels.npz", ".camera_deg.npy")
        with np.load(path) as z:
            camera, clip_ids = z["camera"], z["clip_ids"]
            starts, n_steps = z["starts"], z["n_steps"]
        ticks = camera.shape[1]
        degrees = np.zeros((len(camera), ticks, 2), dtype=np.float32)
        for clip, start, n in zip(clip_ids, starts, n_steps, strict=True):
            vectors = actions[str(clip)][: int(n) * ticks]
            _, classes = codec.env_to_policy(gamewam_to_env(vectors))
            stored = camera[int(start) : int(start) + int(n)].reshape(-1)
            if not np.array_equal(classes, stored.astype(np.int64)):
                bad = int((classes != stored).sum())
                raise ValueError(f"{path.name}: clip {clip} has {bad} camera classes that differ")
            degrees[int(start) : int(start) + int(n)] = vectors[:, 0:2].reshape(int(n), ticks, 2)
        partial = out.with_suffix(".partial")
        with partial.open("wb") as f:
            np.save(f, degrees)
        os.replace(partial, out)
        n_steps_total += len(camera)
    summary = {
        "n_shards": len(shards),
        "n_clips": len(wanted),
        "n_steps": n_steps_total,
        "classes_checked": "all equal",
        "seconds": round(time.time() - started, 1),
    }
    (result_dir / "labels_summary.json").write_text(json.dumps(summary))
    return summary
