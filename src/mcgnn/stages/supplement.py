"""Stage 1b: add more GameWAM clips to an existing selection, without changing it.

Selects every clip of ``SupplementConfig.families`` that the base prepare
config did not select, downloads it to ``<volume>/gamewam/``, and writes
``clips.json`` in the prepare stage's format, so the pack and extract stages
run on it unchanged. Training then combines the base and supplement extract
results; the base result stays cached.

The validation split is the base one, by player (``gamewam.is_validation``):
a hash of the player's alias, so a player is on the same side in both
selections.

**Downloads** are one direct request per file. The Hub allows a free account
5,000 file requests per 5 minutes
(https://huggingface.co/docs/hub/en/rate-limits, September 2025), and
``hf_hub_download`` makes about two per file, which is why the base prepare
took 30 min for 11,400 files. On HTTP 429 the downloader waits as long as
the ``RateLimit`` header says, then retries; temporary server errors (408,
5xx; a 504 stopped the first launch on 2026-10-12) are retried with backoff.
Downloaded files are committed to the Volume every minute (``commit``), so a
failed run keeps them and a rerun skips them.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from mcgnn.data import gamewam

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mcgnn.configs.supplement import SupplementConfig

DOWNLOAD_THREADS = 16
MAX_ATTEMPTS = 8
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
COMMIT_EVERY_S = 60.0


def select(index: list[gamewam.Clip], cfg: SupplementConfig) -> list[gamewam.Clip]:
    """The clips of ``cfg.families`` that the base selection does not contain."""
    base = {c.clip_id for c in gamewam.select_clips(index, cfg.base.n_family_extra, cfg.base.seed)}
    added = [c for c in index if c.event_key.startswith(cfg.families) and c.clip_id not in base]
    return sorted(added, key=lambda c: c.clip_id)


def _wait_seconds(headers: Any, attempt: int) -> float:
    """Seconds to wait after a 429: the ``RateLimit`` header's ``t=``, else back off."""
    match = re.search(r"t=(\d+)", str(headers.get("RateLimit", "")))
    if match:
        return float(match.group(1)) + 1.0
    retry_after = headers.get("Retry-After")
    return float(retry_after) if retry_after else min(60.0, 2.0**attempt)


def _download(url: str, dest: Path, token: str | None) -> None:
    """Fetch ``url`` to ``dest`` (written via a temporary name), retrying when throttled.

    Uses the Hub library's own HTTP session. The Hub answers a resolve request
    with a redirect to its storage; the redirect is followed by hand, without
    the token, which belongs to the Hub only.
    """
    from huggingface_hub import get_session

    session = get_session()
    auth = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(url, headers=auth, follow_redirects=False, timeout=120)
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers["Location"]
                if location.startswith("/"):  # a redirect within the Hub keeps the token
                    response = session.get(
                        f"https://huggingface.co{location}", headers=auth,
                        follow_redirects=True, timeout=120,
                    )  # fmt: skip
                else:
                    response = session.get(location, follow_redirects=True, timeout=120)
        except Exception:  # any transport error: back off and retry
            time.sleep(min(60.0, 2.0**attempt))
            continue
        if response.status_code == 429:
            time.sleep(_wait_seconds(response.headers, attempt))
            continue
        if response.status_code in RETRYABLE_STATUS:
            time.sleep(min(60.0, 2.0**attempt))
            continue
        response.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".partial")
        partial.write_bytes(response.content)
        os.replace(partial, dest)
        return
    raise RuntimeError(f"gave up on {url} after {MAX_ATTEMPTS} attempts")


def run(
    cfg: SupplementConfig,
    volume_root: Path,
    result_dir: Path,
    commit: Callable[[], None] = lambda: None,
) -> dict[str, object]:
    """Select, download and split the added clips; return a summary for the run record.

    ``commit`` persists what has been written so far (the Volume's commit).
    """
    started = time.time()
    cache_dir = volume_root / "hf-cache"
    index = [
        c
        for split in cfg.base.splits
        for c in gamewam.load_index(split, cache_dir, cfg.base.revision)
    ]
    clips = select(index, cfg)
    data_root = volume_root / "gamewam"
    base_url = f"https://huggingface.co/datasets/{gamewam.REPO_ID}/resolve/{cfg.base.revision}"
    token = os.environ.get("HF_TOKEN")
    todo = [
        p
        for c in clips
        for p in (c.parquet_path, c.video_path)
        if not (data_root / p).exists()  # idempotent: skip files already on the Volume
    ]
    last_commit = time.time()
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        futures = [pool.submit(_download, f"{base_url}/{p}", data_root / p, token) for p in todo]
        for future in as_completed(futures):
            future.result()  # a file that failed every retry stops the stage
            if time.time() - last_commit > COMMIT_EVERY_S:
                commit()
                last_commit = time.time()
    commit()

    rows = [
        {
            **asdict(c),
            "clip_id": c.clip_id,
            "parquet": c.parquet_path,
            "video": c.video_path,
            "player": gamewam.player_of(c),
            "is_validation": gamewam.is_validation(c, cfg.base.val_fraction),
        }
        for c in clips
    ]
    (result_dir / "clips.json").write_text(json.dumps(rows))
    families: dict[str, int] = {}
    for c in clips:
        families[c.event_key.split(":")[0]] = families.get(c.event_key.split(":")[0], 0) + 1
    return {
        "n_clips": len(rows),
        "n_validation": sum(1 for r in rows if r["is_validation"]),
        "n_downloaded_files": len(todo),
        "families": families,
        "n_events": len({c.event_key for c in clips}),
        "download_seconds": round(time.time() - started, 1),
    }
