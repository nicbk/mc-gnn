"""What a run record says about the machine a stage ran on, wherever it ran (Modal or Colab).

Shared by ``mcgnn.modal_app`` and ``mcgnn.colab``, so a record written on
either names its library versions, GPU and simulator the same way, and the two
can be compared field by field.
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

# Libraries whose versions can change a result; recorded in every run record.
RECORDED_PACKAGES = ("torch", "transformers", "huggingface_hub", "numpy", "av", "minestudio")
# MineStudio 1.1.6's game engine, under ``MINESTUDIO_DIR`` once ``check_engine`` has fetched it.
ENGINE_JAR = Path("engine") / "build" / "libs" / "mcprec-6.13.jar"


def package_version(name: str) -> str | None:
    """The installed version of ``name``, or None if it is not installed."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    """Library versions and hardware of the running machine."""
    versions = {name: package_version(name) for name in RECORDED_PACKAGES}
    env: dict[str, Any] = {"python": platform.python_version(), "packages": versions}
    try:
        import torch

        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return env


def simulator_fingerprint(minestudio_dir: str | Path) -> dict[str, str | None]:
    """MineStudio's version and a hash of its game-engine jar under ``minestudio_dir``.

    The simulator decides what the policy sees and how actions act, so both
    are part of an evaluation's key. The hash is None if the jar is missing.
    """
    import hashlib

    jar = Path(minestudio_dir) / ENGINE_JAR
    digest = hashlib.sha256(jar.read_bytes()).hexdigest() if jar.exists() else None
    return {"minestudio": package_version("minestudio"), "engine_jar_sha256": digest}
