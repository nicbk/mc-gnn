"""Stage 1c: cut 30 s windows from the raw VPT segments for a few hundred GameWAM clips.

The user's option 3 (features/system2-graph/e5-design.md, "Window length"):
keep GameWAM's 4.8 s clips and add a few hundred 30 s windows for multi-step
tasks. This stage chooses the source clips (``WindowConfig``;
``mcgnn.stages.window_select``), cuts each window from OpenAI's raw segment
with ``mcgnn.data.vpt_windows.cut_window``, writes it in GameWAM's format
under ``<volume>/gamewam/vpt_event/<split>-w30/``, and writes ``clips.json``
in the prepare stage's format, so ``pack`` takes this stage's key in place of
a prepare key and pack → extract → labels run on the windows unchanged.

**Split.** By player, as every other stage (``gamewam.is_validation``): a
window keeps its source clip's player, so it is on the same side. The rows
are checked against their stratum's side before ``clips.json`` is written,
and the stage fails rather than write a mislabelled row.

**Ids.** A window's split is its source's plus ``-w30`` (``7xx-w30``), never
one of GameWAM's splits, so its clip id and files never collide with a
GameWAM clip's; also checked before writing.

**Resumable.** Each attempt's outcome is stored under ``work/windows/``
after the window's files, and the Volume is committed every minute; a rerun
reuses stored outcomes and never downloads a window twice. Network failures
are retried inside ``cut_window`` (``segments._retrying``); a segment that
answers 404 is skipped and counted, and so is one that does not reproduce
GameWAM's clip. Any other error stops the stage (a rerun resumes).

**Cost estimate** (written 2026-10-14, before any run). Measured by the
cutter's checks, one window at a time on a laptop CPU through a proxy
(features/system2-graph/status.md, "30 s window cutter" and the window
stage's entry): 7–98 s per window (median 58 s on the last 12), 6–83 MB
downloaded (median 30–34 MB), MP4s of 0.7–13.5 MB (median 6.4 MB). Here 8
windows are cut at once on 4 cores (CPU_RES, about $0.25 per hour). About
330 attempts (300 windows plus segments that are gone; 3 of 20 were in an
earlier check, 0 of 52 in later ones): at 58–98 s each and 4–8 at a time,
0.7–2.2 h, **about $0.15–0.55**; the Modal timeout (3 h) caps it at about
$0.76. Downloads are about 11 GB (ingress is not billed); the windows are
about 2 GB on the Volume, and their packs as much again (within the free
1 TiB). Packing, DINOv3 extraction and camera labels of the windows
(``mcgnn.modal_app.window_data``) add about $0.55–0.75: see
``mcgnn.modal_app.WINDOW_FEATURES``.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

from mcgnn.data import gamewam
from mcgnn.data.vpt_windows import STEP_FRAMES, SourceClip, cut_window, prepared_row
from mcgnn.stages import window_select
from mcgnn.stages.window_select import CUT, MISMATCH, MISSING, Attempt, Outcome

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mcgnn.configs.windows import WindowConfig
    from mcgnn.data.vpt_windows import VptWindow

CUT_THREADS = 8  # downloads wait on the network; decoding and encoding share 4 cores
COMMIT_EVERY_S = 60.0

# Checks fixed before the first run (agent's choice, awaiting the user's review):
# ``window_data`` packs and extracts the windows only if the summary passes all.
MIN_FILLED_SHARE = 0.9  # windows cut / windows asked for
MAX_MISMATCH_SHARE = 0.02  # mismatched segments / attempts: more means the converter disagrees
MIN_MEDIAN_LENGTH_SHARE = 0.9  # median window length / window_frames


def load_sources(cfg: WindowConfig, cache_dir: Path) -> list[SourceClip]:
    """Every GameWAM clip of ``cfg.base.splits``, with the fields a window needs.

    Reads the same ``meta/episodes.jsonl`` files at the same revision and
    into the same cache as ``gamewam.load_index``, which keeps fewer fields.
    """
    from huggingface_hub import hf_hub_download

    sources: list[SourceClip] = []
    for split in cfg.base.splits:
        path = hf_hub_download(
            gamewam.REPO_ID,
            f"vpt_event/{split}/meta/episodes.jsonl",
            repo_type="dataset",
            revision=cfg.base.revision,
            cache_dir=str(cache_dir),
        )
        with open(path) as lines:
            sources.extend(SourceClip.from_row(split, json.loads(line)) for line in lines)
    return sources


def attempt_window(
    source: SourceClip,
    cfg: WindowConfig,
    data_root: Path,
    work_dir: Path,
    cut: Callable[[SourceClip, int], VptWindow],
) -> Outcome:
    """Cut one source clip's window and store it; reuse the stored outcome if there is one.

    The window's parquet and MP4 are written first, each through a temporary
    name, then the outcome file, which marks the attempt as done.

    Args:
        source: the GameWAM clip.
        cfg: the window config (``window_frames``, ``base.val_fraction``).
        data_root: ``<volume>/gamewam``, where GameWAM's files are.
        work_dir: where outcome files are kept (one JSON per source clip).
        cut: the cutter: ``cut(source, n_frames)`` (``cut_window``).
    """
    marker = work_dir / f"{source.clip_id}.json"
    if marker.exists():
        stored = json.loads(marker.read_text())
        return Outcome(stored["status"], stored["detail"])
    started = time.time()
    try:
        window = cut(source, cfg.window_frames)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        outcome = Outcome(MISSING, {"reason": f"HTTP 404: {error.filename}"})
    except ValueError as error:
        outcome = Outcome(MISMATCH, {"reason": str(error)})
    else:
        for relative, data in (
            (window.clip.parquet_path, window.parquet),
            (window.clip.video_path, window.video),
        ):
            _write(data_root / relative, data)
        outcome = Outcome(
            CUT,
            {
                "row": prepared_row(window.clip, cfg.base.val_fraction),
                "record": window.record,
                "bytes_downloaded": sum(window.bytes_downloaded.values()),
                "bytes_written": len(window.parquet) + len(window.video),
                "seconds": round(time.time() - started, 1),
            },
        )
    _write(marker, json.dumps({"status": outcome.status, "detail": outcome.detail}).encode())
    return outcome


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def run(
    cfg: WindowConfig,
    volume_root: Path,
    result_dir: Path,
    commit: Callable[[], None] = lambda: None,
    cut: Callable[[SourceClip, int], VptWindow] | None = None,
    sources: list[SourceClip] | None = None,
) -> dict[str, Any]:
    """Choose, cut and store the windows; write ``clips.json``; return a summary.

    Args:
        cfg: the window config.
        volume_root: the Volume's root.
        result_dir: this stage's result directory.
        commit: persists what has been written so far (the Volume's commit).
        cut: the cutter, ``cut(source, n_frames)``; ``cut_window`` (reading
            OpenAI's storage) when None.
        sources: GameWAM's clips; read from the Hub (``load_sources``) when None.
    """
    started = time.time()
    cut = cut or cut_window
    if sources is None:
        sources = load_sources(cfg, volume_root / "hf-cache")
    plan = window_select.strata(sources, cfg)
    data_root = volume_root / "gamewam"
    work_dir = result_dir / "work" / "windows"
    last_commit = [time.time()]

    def run_wave(wave: list[SourceClip]) -> list[Outcome]:
        pool = ThreadPoolExecutor(CUT_THREADS)
        futures = [pool.submit(attempt_window, s, cfg, data_root, work_dir, cut) for s in wave]
        try:
            for future in as_completed(futures):
                future.result()  # an unexpected error stops the stage
                if time.time() - last_commit[0] > COMMIT_EVERY_S:
                    commit()
                    last_commit[0] = time.time()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            commit()  # keep every finished window, also when stopping
            last_commit[0] = time.time()
        return [f.result() for f in futures]  # in submission order, not completion order

    attempts = window_select.fill(plan, run_wave)
    windows = [a for a in attempts if a.outcome.status == CUT]
    # Strata in config order, each in rank order: the same order on every run.
    order = {id(s): i for i, s in enumerate(plan)}
    windows.sort(key=lambda a: (order[id(a.stratum)], a.stratum.candidates.index(a.source)))
    rows = [a.outcome.detail["row"] for a in windows]
    check_rows(windows, cfg)
    (result_dir / "clips.json").write_text(json.dumps(rows))
    (result_dir / "windows.jsonl").write_text(
        "".join(json.dumps(a.outcome.detail["record"]) + "\n" for a in windows)
    )
    commit()
    return summarise(plan, attempts, windows, cfg, time.time() - started)


def check_rows(windows: list[Attempt], cfg: WindowConfig) -> None:
    """Refuse rows whose split or id is wrong (leaking validation, or colliding with GameWAM).

    Raises:
        ValueError: a row's side differs from its stratum's or its source
            clip's, a row is filed under one of GameWAM's own splits, or two
            rows share an id or a raw segment.
    """
    ids: set[str] = set()
    segments: set[str] = set()
    for attempt in windows:
        row = attempt.outcome.detail["row"]
        source_side = window_select.is_validation(attempt.source, cfg.base.val_fraction)
        if (
            row["is_validation"] != attempt.stratum.validation
            or row["is_validation"] != source_side
        ):
            raise ValueError(f"{row['clip_id']}: split differs from its source clip's player")
        if row["split"] in gamewam.SPLITS or row["clip_id"] in ids:
            raise ValueError(f"{row['clip_id']}: id collides with a GameWAM clip or a window")
        if row["raw_file_name"] in segments:
            raise ValueError(f"{row['clip_id']}: a second window from {row['raw_file_name']}")
        ids.add(row["clip_id"])
        segments.add(row["raw_file_name"])


def summarise(
    plan: list[window_select.Stratum],
    attempts: list[Attempt],
    windows: list[Attempt],
    cfg: WindowConfig,
    seconds: float,
) -> dict[str, Any]:
    """The run record's summary: counts by group and side, what was skipped, sizes and time."""
    lengths = [int(a.outcome.detail["row"]["length"]) for a in windows]
    rows = [a.outcome.detail["row"] for a in windows]
    by_stratum = {
        f"{s.group} / {s.side}": {
            "quota": s.quota,
            "candidates": len(s.candidates),
            "windows": sum(1 for a in windows if a.stratum is s),
        }
        for s in plan
    }
    skipped = {
        status: sorted(a.source.clip_id for a in attempts if a.outcome.status == status)
        for status in (MISSING, MISMATCH)
    }
    cut_seconds = [float(a.outcome.detail["seconds"]) for a in windows]
    return {
        "n_windows": len(windows),
        "n_asked": sum(g.count for g in cfg.groups),
        "n_validation": sum(1 for r in rows if r["is_validation"]),
        "n_attempts": len(attempts),
        "n_missing": len(skipped[MISSING]),
        "n_mismatch": len(skipped[MISMATCH]),
        "missing": skipped[MISSING],
        "mismatch": skipped[MISMATCH],
        "strata": by_stratum,
        "events": dict(Counter(r["event_key"] for r in rows).most_common()),
        "splits": dict(Counter(r["split"] for r in rows).most_common()),
        "n_players": len({r["player"] for r in rows}),
        "n_validation_players": len({r["player"] for r in rows if r["is_validation"]}),
        "frames": sum(lengths),
        "decision_steps": sum(n // STEP_FRAMES for n in lengths),  # extract's 4-frame steps
        "median_length": statistics.median(lengths) if lengths else 0,
        "n_short": sum(1 for n in lengths if n < cfg.window_frames),
        "bytes_downloaded": sum(int(a.outcome.detail["bytes_downloaded"]) for a in windows),
        "bytes_written": sum(int(a.outcome.detail["bytes_written"]) for a in windows),
        "median_cut_seconds": statistics.median(cut_seconds) if cut_seconds else 0,
        "max_cut_seconds": max(cut_seconds, default=0),
        "seconds": round(seconds, 1),
    }


def gate(summary: dict[str, Any], cfg: WindowConfig) -> list[str]:
    """The checks a window result must pass before it is packed and extracted (paid, on GPUs).

    Fixed before the first run (the thresholds above). Returns the failed
    checks; empty means pass.
    """
    failures = []
    if summary["n_windows"] < MIN_FILLED_SHARE * summary["n_asked"]:
        failures.append(f"only {summary['n_windows']} of {summary['n_asked']} windows cut")
    if summary["n_validation"] == 0:
        failures.append("no validation windows")
    if summary["n_mismatch"] > MAX_MISMATCH_SHARE * max(summary["n_attempts"], 1):
        failures.append(
            f"{summary['n_mismatch']} of {summary['n_attempts']} segments do not reproduce "
            "GameWAM's clip"
        )
    if summary["median_length"] < MIN_MEDIAN_LENGTH_SHARE * cfg.window_frames:
        failures.append(f"median window length {summary['median_length']} frames")
    return failures
