"""Copy what an evaluation reads from the user's Modal Volume to the teammate's (free, no compute).

The proposal's experiments train on the user's workspace, where the DINOv3
features are (about 190 GB), and some evaluate on the teammate's
(features/proposal-experiments/index.md, "Budget"). An evaluation reads only:

- the trained policy: ``results/<train key>/`` (``policy.pt``, about 242 MB,
  ``metrics.json``, ``record.json``);
- the graph table it was trained on: ``e5/graphs/<key>/`` (``graphs.npz``,
  ``texts.npy``, ``record.json``), named in the training record's upstream.

Qwen's weights are fetched into the teammate's Volume separately
(``modal_e5.e5_fetch_qwen``).

    python scripts/copy_to_workspace.py <train key> [<train key> ...]

Reads with the user's keys (``MODAL_API_TOKEN_ID``, ``MODAL_API_TOKEN_SECRET``)
and writes with the teammate's (the same names ending ``_2``), the names the
cloud environment stores them under. ``record.json`` is copied last in each
directory, because a record is a run's completion marker
(``runs.write_record``): a copy cut short is never taken for a finished run.
Every file is read back from the teammate's Volume and its SHA-256 compared
with the source's; a file already there with the same hash is not copied
again. The transfer is within Modal's free storage and included egress
(status.md, 2026-10-17).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

VOLUME = "mcgnn-data"
SOURCE_KEYS = ("MODAL_API_TOKEN_ID", "MODAL_API_TOKEN_SECRET")  # the user's workspace
TARGET_KEYS = ("MODAL_API_TOKEN_ID_2", "MODAL_API_TOKEN_SECRET_2")  # the teammate's
TRAIN_FILES = ("policy.pt", "metrics.json", "record.json")  # record.json last
GRAPH_FILES = ("graphs.npz", "texts.npy", "record.json")


def volume(keys: tuple[str, str]) -> Any:
    """The ``mcgnn-data`` Volume of the workspace whose keys are in these variables."""
    import modal

    token_id, token_secret = (os.environ[k] for k in keys)
    client = modal.Client.from_credentials(token_id, token_secret)
    return modal.Volume.from_name(VOLUME, client=client)


def sha256(volume: Any, path: str) -> str | None:
    """The SHA-256 of a file on a Volume, or None if it is not there."""
    digest = hashlib.sha256()
    try:
        for chunk in volume.read_file(path):
            digest.update(chunk)
    except FileNotFoundError:
        return None
    return digest.hexdigest()


def copy_file(source: Any, target: Any, path: str, scratch: Path) -> str:
    """Copy one file and check it arrived whole; returns what was done."""
    local = scratch / Path(path).name
    with local.open("wb") as f:
        source.read_file_into_fileobj(path, f)
    want = hashlib.sha256(local.read_bytes()).hexdigest()
    if sha256(target, path) == want:
        return "already there"
    with target.batch_upload(force=True) as batch:
        batch.put_file(local, path)
    got = sha256(target, path)
    if got != want:
        raise RuntimeError(f"{path}: copied, but its SHA-256 is {got}, not {want}")
    return f"copied ({local.stat().st_size / 1e6:.1f} MB, SHA-256 checked)"


def graphs_key(source: Any, train_key: str) -> str:
    """The graph table a training run read (``modal_e5.trained_graphs_key``)."""
    record = json.loads(b"".join(source.read_file(f"results/{train_key}/record.json")))
    _, found, key = str(record.get("upstream", "")).partition("|graphs:")
    if not found:
        raise ValueError(f"training run {train_key} read no graph table")
    return key


def main() -> None:
    """Copy each training run named and its graph table, printing one line per file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("train_keys", nargs="+", help="training run keys (proposal.TRAINED)")
    args = parser.parse_args()
    source, target = volume(SOURCE_KEYS), volume(TARGET_KEYS)
    with tempfile.TemporaryDirectory() as tmp:
        for train_key in args.train_keys:
            dirs = [
                (f"results/{train_key}", TRAIN_FILES),
                (f"e5/graphs/{graphs_key(source, train_key)}", GRAPH_FILES),
            ]
            for directory, files in dirs:
                for name in files:
                    path = f"{directory}/{name}"
                    print(path, copy_file(source, target, path, Path(tmp)), flush=True)


if __name__ == "__main__":
    main()
