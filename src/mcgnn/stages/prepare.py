"""Stage 1: select GameWAM clips and download them to the Volume.

Writes ``clips.json`` (the selected clips, each marked train or validation)
into the stage's result directory. Clip files are stored once under
``<volume>/gamewam/`` in the dataset's own layout, so later stages and reruns
reuse them.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import TYPE_CHECKING

from mcgnn.data import gamewam

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.configs.prepare import PrepareConfig


def run(cfg: PrepareConfig, volume_root: Path, result_dir: Path) -> dict[str, object]:
    """Select, split and download clips; return a summary for the run record."""
    from huggingface_hub import hf_hub_download

    cache_dir = volume_root / "hf-cache"
    index = [c for split in cfg.splits for c in gamewam.load_index(split, cache_dir, cfg.revision)]
    clips = gamewam.select_clips(index, cfg.n_family_extra, cfg.seed)

    data_root = volume_root / "gamewam"

    def fetch(repo_path: str) -> None:
        if not (data_root / repo_path).exists():  # idempotent: skip existing files
            hf_hub_download(
                gamewam.REPO_ID,
                repo_path,
                repo_type="dataset",
                revision=cfg.revision,
                local_dir=str(data_root),
            )

    paths = [p for clip in clips for p in (clip.parquet_path, clip.video_path)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(fetch, paths))

    rows = [
        {
            **asdict(c),
            "clip_id": c.clip_id,
            "parquet": c.parquet_path,
            "video": c.video_path,
            "player": gamewam.player_of(c),
            "is_validation": gamewam.is_validation(c, cfg.val_fraction),
        }
        for c in clips
    ]
    (result_dir / "clips.json").write_text(json.dumps(rows))
    n_val = sum(1 for r in rows if r["is_validation"])
    per_target = {
        event: sum(1 for c in clips if c.event_key == event) for event in gamewam.TARGET_EVENTS
    }
    return {"n_clips": len(rows), "n_validation": n_val, "target_counts": per_target}
