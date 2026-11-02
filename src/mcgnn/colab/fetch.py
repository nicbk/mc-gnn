"""The evaluation's inputs on Colab: what Modal's evaluate reads from its Volume, and Qwen.

From the ``mcgnn-data`` Modal Volume (``MODAL_TOKEN_ID`` and
``MODAL_TOKEN_SECRET`` in the environment, from Colab secrets), kept on Drive
under the same paths (``ColabPaths.inputs``) so each file is fetched once:

- the trained policy: ``results/<train key>/policy.pt`` and its record (and
  the extract record it came from, for a policy trained before its summary
  named the encoder, as ``modal_app.evaluate`` handles);
- the graph table and text vectors: ``e5/graphs/<key>/graphs.npz`` and
  ``texts.npy``.

Qwen's weights come from the Hugging Face Hub at the pinned revision
(``system2.PINNED_REVISIONS``), into ``system2.snapshot_dir``'s layout, as the
annotation cached them on the Volume.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from mcgnn.colab.paths import ColabPaths

VOLUME = "mcgnn-data"


def volume_file(paths: ColabPaths, volume_path: str) -> Path:
    """``volume_path`` from the Modal Volume, fetched to Drive unless already there."""
    import modal

    local = paths.inputs / volume_path
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    partial = local.with_name(local.name + ".partial")  # never mistaken for a whole file
    with partial.open("wb") as f:
        for chunk in modal.Volume.from_name(VOLUME).read_file(volume_path):
            f.write(chunk)
    partial.rename(local)
    print("FETCHED", volume_path, f"{local.stat().st_size / 1e6:.1f} MB", flush=True)
    return local


def trained_policy(paths: ColabPaths, train_key: str) -> tuple[Path, dict[str, Any]]:
    """The policy's weights and what the evaluation needs from its records.

    Returns ``policy.pt``'s path and the train summary with ``encoder`` and
    ``ticks_per_step`` (from the extract record if the summary lacks them).
    """
    record = json.loads(volume_file(paths, f"results/{train_key}/record.json").read_text())
    if record.get("status") != "complete":
        raise FileNotFoundError(f"no completed train record for {train_key}")
    trained = record["summary"]
    if "encoder" not in trained:  # trained before the summary named its encoder
        upstream = str(record["upstream"])
        extract = json.loads(volume_file(paths, f"results/{upstream}/record.json").read_text())
        trained = {**trained, **extract["config"]}
    return volume_file(paths, f"results/{train_key}/policy.pt"), trained


def graph_table(paths: ColabPaths, graphs_key: str) -> Path:
    """The directory holding ``graphs.npz`` and ``texts.npy`` of ``graphs_key``."""
    for name in ("graphs.npz", "texts.npy"):
        volume_file(paths, f"e5/graphs/{graphs_key}/{name}")
    return paths.inputs / "e5" / "graphs" / graphs_key


def qwen_weights(paths: ColabPaths, model: str) -> Path:
    """Qwen's pinned snapshot on local disk (``.complete`` marks a whole download).

    The same download and completeness check as Modal's ``modal_e5.e5_fetch_qwen``
    (``system2.cache_snapshot``).
    """
    from mcgnn.system2 import PINNED_REVISIONS, cache_snapshot

    target, manifest = cache_snapshot(str(paths.hf_cache), model, PINNED_REVISIONS[model])
    if not manifest["cached"]:
        print(
            "FETCHED", model, manifest["revision"], f"{manifest['bytes'] / 1e9:.1f} GB", flush=True
        )
    return target
