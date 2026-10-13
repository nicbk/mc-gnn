"""Cache keys and run records (research/experiment-tracking/run-records-and-caching.md).

Every expensive stage is described by a frozen dataclass config. Its cache key
is the SHA-256 of a canonical JSON document holding the config (including its
seeds), a hash of the source the stage imports, and the upstream stage's key. Results
live in a write-once directory ``results/<key>/`` on the Modal Volume;
``record.json`` is written last and marks the result as complete.
"""

from __future__ import annotations

import ast
import dataclasses
import enum
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path, PurePath
from typing import Any

RECORD_FILE = "record.json"


def _normalise(value: Any) -> Any:
    """Turn a config value into plain, deterministically serialisable JSON data."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _normalise(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, enum.Enum):
        return _normalise(value.value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite float in config: {value!r}")
    return value


def canonical_json(obj: Any) -> str:
    """Canonical JSON: normalised values, sorted keys, no whitespace."""
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"))


def code_tree_hash(package_dir: Path | None = None) -> str:
    """SHA-256 over all of the package's Python source files (paths and contents).

    Recorded in every run record as the version of the code that produced it.
    Cache keys use the narrower ``stage_code_hash`` instead. Computed from the
    files rather than from git, so it works on uncommitted code and inside
    Modal containers, where the package source is mounted.
    """
    root = package_dir or Path(__file__).resolve().parent
    return _hash_files(root, sorted(root.rglob("*.py")))


def stage_code_hash(module: str, package_dir: Path | None = None) -> str:
    """SHA-256 over the source files listed by ``stage_sources``."""
    root = package_dir or Path(__file__).resolve().parent
    return _hash_files(root, stage_sources(module, root))


def stage_sources(module: str, package_dir: Path | None = None) -> list[Path]:
    """Source files of ``module`` and every package module it imports, sorted.

    Their hash is the code part of a stage's cache key. Hashing the whole package
    instead would mean that editing the policy (say, adding a GNN router)
    changes the feature-extraction key, and the features are paid for again.
    The imports are read from the source with ``ast``, following them
    transitively within the package, so the set cannot go stale the way a
    hand-written list of dependencies would. Packages' ``__init__.py`` files
    are included because importing a submodule runs them.

    Args:
        module: Dotted name inside the package, e.g. ``"mcgnn.stages.extract"``.
        package_dir: The package's root directory (defaults to this package).

    Raises:
        ModuleNotFoundError: ``module``, or a package module it imports, has no
            source file (see ``_require_sources``).
    """
    root = package_dir or Path(__file__).resolve().parent
    package = root.name
    seen: set[Path] = set()
    pending = [module]
    if _module_file(root, package, module) is None:
        raise ModuleNotFoundError(f"{module}: no source file under {root}")
    while pending:
        name = pending.pop()
        path = _module_file(root, package, name)
        if path is None or path in seen:
            continue
        seen.add(path)
        parts = name.split(".")
        pending.extend(".".join(parts[:i]) for i in range(1, len(parts)))  # parent packages
        for base, candidates in _package_imports(path, package):
            _require_sources(root, package, path, base, candidates)
            pending.append(base)
            pending.extend(candidates)
    return sorted(seen)


def _module_file(root: Path, package: str, name: str) -> Path | None:
    """The source file of dotted module ``name``, or None if it is not a module of ours."""
    parts = name.split(".")
    if parts[0] != package:
        return None
    base = root.joinpath(*parts[1:])
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _require_sources(
    root: Path, package: str, importer: Path, base: str, candidates: list[str]
) -> None:
    """Raise unless the modules that ``importer`` imports have source files.

    A missing file must fail here: skipping it would silently give a different
    hash, i.e. a cache key that points at no cached result (a checkout without
    ``src/mcgnn/data/`` did exactly that, 2026-10-13).
    """
    where = importer.relative_to(root)
    if _module_file(root, package, base) is not None:
        return  # each candidate is a submodule or a name defined in ``base``
    if not _is_namespace(root, base):
        raise ModuleNotFoundError(f"{where} imports {base}: no source file")
    # A namespace package (no __init__.py) defines no names: each is a submodule.
    for name in candidates:
        if _module_file(root, package, name) is None:
            raise ModuleNotFoundError(f"{where} imports {name}: no source file")


def _is_namespace(root: Path, name: str) -> bool:
    """Whether dotted ``name`` is a directory of the package without an ``__init__.py``."""
    return root.joinpath(*name.split(".")[1:]).is_dir()


def _package_imports(path: Path, package: str) -> list[tuple[str, list[str]]]:
    """The package modules imported by the file at ``path``, as ``(base, candidates)``.

    ``base`` must be a module of the package: ``mcgnn.x`` for both ``import
    mcgnn.x`` and ``from mcgnn.x import y``. ``candidates`` may or may not be
    modules: ``mcgnn.x.y`` is a submodule if such a file exists, and otherwise
    a name defined in ``mcgnn.x`` (dropped later by ``_module_file``).
    """
    found: list[tuple[str, list[str]]] = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.extend((alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.module, [f"{node.module}.{alias.name}" for alias in node.names]))
    return [(b, c) for b, c in found if b == package or b.startswith(package + ".")]


def _hash_files(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit() -> str | None:
    """The current git commit, recorded for reference (not part of the key)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def cache_key(stage: str, config: Any, code_tree: str, upstream_key: str | None = None) -> str:
    """SHA-256 cache key for one stage's result. ``config`` holds the seeds."""
    document = {"stage": stage, "config": config, "code_tree": code_tree, "upstream": upstream_key}
    return hashlib.sha256(canonical_json(document).encode()).hexdigest()


def write_record(result_dir: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Write ``record.json`` last, as the completion marker; return what was stored.

    Returning the stored form means a stage that just ran hands its caller the
    same record a later cache hit would (``read_record``), ``written_at``
    included.
    """
    stored = _normalise({**record, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    tmp = result_dir / (RECORD_FILE + ".tmp")
    tmp.write_text(json.dumps(stored, indent=2, sort_keys=True))
    tmp.rename(result_dir / RECORD_FILE)
    return stored


def read_record(result_dir: Path) -> dict[str, Any] | None:
    """The completed record for ``result_dir``, or None if it does not exist yet."""
    path = result_dir / RECORD_FILE
    return json.loads(path.read_text()) if path.exists() else None
