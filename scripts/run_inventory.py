"""List every run record on the ``mcgnn-data`` Modal Volumes as one table (features/run-inventory).

Every paid stage writes ``record.json`` last, as its completion marker
(``runs.write_record``): stage, key, upstream key, the full config, the code
tree hash, the environment, seconds, resources, the estimated cost and a
summary. This reads all of them, so the project's list of runs is generated
from what actually ran rather than retyped from the status logs.

Both workspaces are read (``WORKSPACES``): the user's, and the teammate's,
where some of the proposal's evaluations run (features/proposal-experiments).
Each workspace's keys are read from the environment, under the names the
cloud environment stores them; a workspace whose keys are not set is
skipped, with a message. A run copied from the user's Volume to the
teammate's (``scripts/copy_to_workspace.py``, so an evaluation there can
read it) has the same record in both: it is listed once more as a ``copy``
and not counted again, since it ran, and was billed, on the user's.

    python scripts/run_inventory.py features/run-inventory

Writes ``runs.md`` (one row per run, newest first) and ``runs.jsonl`` (each
record with its config, and its summary's scalar fields only; the full
record stays on the Volume). A result directory without ``record.json`` is
listed as ``incomplete``: a run that failed, was stopped, or is still
running. Reads only; nothing is computed or launched.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

VOLUME = "mcgnn-data"
# Workspace -> the environment variables holding its Modal keys (id, secret).
WORKSPACES = {
    "nicbk": ("MODAL_API_TOKEN_ID", "MODAL_API_TOKEN_SECRET"),
    "koa-lanakila-chang": ("MODAL_API_TOKEN_ID_2", "MODAL_API_TOKEN_SECRET_2"),
}
# Where stages write their result directories (modal_app._result_dir, modal_e5.OUT_ROOT).
ROOTS = ("results", "e5/samples", "e5/annotations", "e5/graphs", "e5/legibility")
RECORD_FILE = "record.json"
# Summary fields shown in the table when a record has them: the stage's headline.
HEADLINES = ("successes", "best_val_loss", "n_clips", "clips", "ticks", "nodes", "key_metric")


def list_result_dirs(volume: Any) -> list[str]:
    """Every result directory under ``ROOTS`` (paths relative to the Volume root)."""
    dirs = []
    for root in ROOTS:
        try:
            entries = volume.listdir(root)
        except Exception:  # a root this Volume never had (e.g. a fresh workspace)
            continue
        dirs += [e.path for e in entries if e.type.name == "DIRECTORY"]
    return sorted(dirs)


def read_record(volume: Any, result_dir: str, attempts: int = 4) -> dict[str, Any] | None:
    """``result_dir/record.json`` as a dict, or None only when the file does not exist.

    Any other error is retried, then raised: listing a run as incomplete
    because one read failed in transit would misreport what ran.
    """
    for attempt in range(attempts):
        try:
            data = b"".join(volume.read_file(f"{result_dir}/{RECORD_FILE}"))
        except FileNotFoundError:
            return None
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
            continue
        return json.loads(data)
    raise AssertionError("unreachable")


def headline(record: dict[str, Any]) -> str:
    """A few words from the summary: per-task successes, best loss, or sizes."""
    summary = record.get("summary") or {}
    per_task = summary.get("per_task")
    if isinstance(per_task, dict):  # an evaluation
        return ", ".join(
            f"{task.split(':')[-1]} {v.get('successes')}/{v.get('trials_scored')}"
            for task, v in per_task.items()
        )
    parts = [
        f"{k} {summary[k]}"
        for k in HEADLINES
        if k in summary and not isinstance(summary[k], (dict, list))
    ]
    return ", ".join(parts)


def row(result_dir: str, record: dict[str, Any] | None, workspace: str = "") -> dict[str, Any]:
    """One inventory entry: the record's identifying fields, its config and scalar summary."""
    if record is None:
        return {"workspace": workspace, "dir": result_dir, "status": "incomplete"}
    summary = record.get("summary") or {}
    config = record.get("config") or {}
    # The E5 stages (modal_e5: sample, annotate, graphs, legibility) call runs.write_record
    # directly, with a smaller record: no key, status, resources or code tree; the key is
    # the directory's name, the upstream the "sample" field or the config's annotations,
    # and seconds and cost sit in the summary. The fallbacks below read those.
    upstream = record.get("upstream") or record.get("sample")
    if upstream is None and isinstance(config.get("annotations"), (list, tuple)):
        upstream = ",".join(config["annotations"])
    return {
        "workspace": workspace,
        "dir": result_dir,
        # record.json is written last as the completion marker (runs.write_record), so its
        # presence means complete even where the record has no "status" field.
        "status": record.get("status") or "complete",
        "stage": record.get("stage"),
        "key": record.get("key") or result_dir.rsplit("/", 1)[-1],
        "upstream": upstream,
        "written_at": record.get("written_at"),
        "seconds": record.get("seconds", summary.get("seconds")),
        "cost_usd_est": record.get("cost_usd_est", summary.get("cost_usd_est")),
        "gpu": (record.get("resources") or {}).get("gpu") or config.get("gpu"),
        "code_tree": record.get("code_tree"),
        "git_commit": record.get("git_commit"),
        "config": record.get("config"),
        "summary": {k: v for k, v in summary.items() if not isinstance(v, (dict, list))},
        "headline": headline(record),
    }


def short(value: Any, n: int = 8) -> str:
    """A key or hash cut to ``n`` characters (``-`` when missing)."""
    return str(value)[:n] if value else "-"


def write_outputs(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """``runs.jsonl`` (full rows) and ``runs.md`` (one line per run, newest first)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r.get("written_at") or "", reverse=True)
    with (out_dir / "runs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    complete = [r for r in rows if r["status"] == "complete"]
    copies = [r for r in rows if r["status"] == "copy"]
    total = sum(r.get("cost_usd_est") or 0 for r in complete)
    lines = [
        "# Run Inventory (generated)",
        "",
        "Generated by `scripts/run_inventory.py` from the `record.json` of every",
        "result directory on the `mcgnn-data` Volume of each workspace read. Do not",
        "edit by hand: rerun the script. Costs are each record's own estimate",
        "(`cost_usd_est`); Modal's bill is the authority (see [index.md](./index.md)).",
        "",
        f"{len(complete)} complete runs, {len(rows) - len(complete) - len(copies)} incomplete "
        f"directories, {len(copies)} copies; estimated cost of the complete runs ${total:.2f}.",
        "",
    ]
    for workspace in sorted({r["workspace"] for r in rows}):
        spent = sum(r.get("cost_usd_est") or 0 for r in complete if r["workspace"] == workspace)
        lines.append(f"- `{workspace}`: ${spent:.2f} estimated.")
    lines += [
        "",
        "| Written (UTC) | Workspace | Stage | Key | Upstream | GPU | Minutes | Est. $ "
        "| Code tree | Result |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] == "copy":
            lines.append(
                f"| {short(r.get('written_at'), 16)} | {r['workspace']} | copy | `{r['dir']}` "
                "| | | | | | copied from the first workspace; not counted again |"
            )
            continue
        if r["status"] != "complete":
            lines.append(
                f"| - | {r['workspace']} | incomplete | `{r['dir']}` | | | | | | no record.json |"
            )
            continue
        minutes = f"{r['seconds'] / 60:.0f}" if r.get("seconds") else "-"
        cost = f"{r['cost_usd_est']:.2f}" if r.get("cost_usd_est") is not None else "-"
        when, stage = short(r.get("written_at"), 16), r.get("stage") or "-"
        key, upstream = short(r.get("key"), 16), short(r.get("upstream"), 16)
        lines.append(
            f"| {when} | {r['workspace']} | {stage} | `{key}` | `{upstream}` "
            f"| {r.get('gpu') or '-'} | {minutes} "
            f"| {cost} | `{short(r.get('code_tree'))}` | {r['headline'] or '-'} |"
        )
    (out_dir / "runs.md").write_text("\n".join(lines) + "\n")


def mark_copies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark a complete record found again in a later workspace as a ``copy`` of the first.

    The same directory with the same ``written_at`` is the same run: records
    are copied, never rewritten (``scripts/copy_to_workspace.py``). The first
    workspace in ``WORKSPACES`` order holding it is where it ran.
    """
    seen: set[tuple[str, str]] = set()
    for r in rows:
        if r["status"] != "complete":
            continue
        run = (r["dir"], str(r.get("written_at")))
        if run in seen:
            r["status"] = "copy"
        seen.add(run)
    return rows


def read_workspace(workspace: str) -> list[dict[str, Any]]:
    """Every result directory's row on one workspace's Volume ([] if its keys are not set)."""
    import modal

    names = WORKSPACES[workspace]
    if not all(os.environ.get(n) for n in names):
        print(f"{workspace}: skipped, {' and '.join(names)} not set")
        return []
    client = modal.Client.from_credentials(*(os.environ[n] for n in names))
    volume = modal.Volume.from_name(VOLUME, client=client)
    dirs = list_result_dirs(volume)
    with ThreadPoolExecutor(max_workers=8) as pool:  # each read is one round trip to Modal
        records = list(pool.map(lambda d: read_record(volume, d), dirs))
    print(f"{workspace}: {len(dirs)} result directories")
    return [row(d, r, workspace) for d, r in zip(dirs, records, strict=True)]


def main() -> None:
    """Read every record on each workspace's Volume and write the inventory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="where runs.md and runs.jsonl are written")
    args = parser.parse_args()
    rows = mark_copies([r for workspace in WORKSPACES for r in read_workspace(workspace)])
    write_outputs(rows, args.out_dir)
    print(f"{len(rows)} result directories -> {args.out_dir}")


if __name__ == "__main__":
    main()
