"""Caching Qwen's weights (``system2.cache_snapshot``) and Modal's ``e5_fetch_qwen``.

The Hub is stubbed: ``model_info`` lists the revision's files and sizes, and
``snapshot_download`` writes whatever each test makes it write. The checks
that matter: ``.complete`` appears only for a whole download, and a cached
snapshot is never downloaded again.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import huggingface_hub
import pytest

from mcgnn import system2

MODEL, REVISION = "Org/Model", "abc123"
FILES = {"config.json": 10, "model-00001-of-00002.safetensors": 300, "sub/tokenizer.json": 25}


class _FakeHub:
    """Stands in for the Hub: lists ``FILES`` and writes them (or some of them) on download."""

    def __init__(self, written: dict[str, int]):
        self.written = written
        self.downloads = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in FILES.items()]
        info = SimpleNamespace(siblings=siblings)
        api = SimpleNamespace(model_info=lambda *a, **k: info)
        monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", self.download)

    def download(self, repo_id, revision, local_dir):
        assert (repo_id, revision) == (MODEL, REVISION)
        self.downloads += 1
        for name, size in self.written.items():
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * size)


def test_a_whole_download_is_marked_complete_with_its_manifest(tmp_path, monkeypatch):
    hub = _FakeHub(written=FILES)
    hub.install(monkeypatch)
    target, manifest = system2.cache_snapshot(str(tmp_path), MODEL, REVISION)
    assert target == tmp_path / "Org--Model--abc123"  # snapshot_dir's layout, read by every user
    assert manifest["cached"] is False
    assert (manifest["files"], manifest["bytes"]) == (3, 335)
    stored = json.loads((target / ".complete").read_text())
    assert (stored["repo"], stored["revision"], stored["bytes"]) == (MODEL, REVISION, 335)


def test_a_cached_snapshot_is_not_downloaded_again(tmp_path, monkeypatch):
    hub = _FakeHub(written=FILES)
    hub.install(monkeypatch)
    system2.cache_snapshot(str(tmp_path), MODEL, REVISION)
    _, manifest = system2.cache_snapshot(str(tmp_path), MODEL, REVISION)
    assert hub.downloads == 1
    assert manifest["cached"] is True
    assert manifest["bytes"] == 335


def test_an_old_empty_marker_still_counts_as_cached(tmp_path, monkeypatch):
    """Colab's earlier markers were empty files (``touch``); they must not trigger a download."""
    hub = _FakeHub(written=FILES)
    hub.install(monkeypatch)
    target = tmp_path / "Org--Model--abc123"
    target.mkdir()
    (target / ".complete").touch()
    _, manifest = system2.cache_snapshot(str(tmp_path), MODEL, REVISION)
    assert hub.downloads == 0
    assert manifest == {"cached": True}


@pytest.mark.parametrize(
    ("written", "problem"),
    [
        (
            {n: s for n, s in FILES.items() if n != "sub/tokenizer.json"},
            "sub/tokenizer.json: missing",
        ),
        ({**FILES, "model-00001-of-00002.safetensors": 299}, "299 bytes, expected 300"),
    ],
)
def test_a_partial_download_is_never_marked_complete(tmp_path, monkeypatch, written, problem):
    _FakeHub(written=written).install(monkeypatch)
    with pytest.raises(RuntimeError, match=problem):
        system2.cache_snapshot(str(tmp_path), MODEL, REVISION)
    assert not (tmp_path / "Org--Model--abc123" / ".complete").exists()


def test_the_modal_function_caches_the_pinned_model_on_the_volume_and_commits(
    tmp_path, monkeypatch
):
    """``e5_fetch_qwen`` run locally: the path ``system2_tick`` checks, then a commit."""
    from mcgnn import modal_app, modal_e5

    monkeypatch.setattr(modal_e5, "SYSTEM2_MODEL", MODEL)
    monkeypatch.setitem(system2.PINNED_REVISIONS, MODEL, REVISION)
    monkeypatch.setattr(modal_app, "VOLUME_ROOT", tmp_path)
    commits = []
    monkeypatch.setattr(modal_app, "volume", SimpleNamespace(commit=lambda: commits.append(1)))
    _FakeHub(written=FILES).install(monkeypatch)

    result = modal_e5.e5_fetch_qwen.local()

    weights = system2.snapshot_dir(str(tmp_path / "hf-cache"), MODEL, REVISION)
    assert result["path"] == weights
    assert (tmp_path / "hf-cache" / "Org--Model--abc123" / ".complete").exists()
    assert commits == [1]
    assert result["cached"] is False
    assert result["cost_usd_est"] >= 0
