"""The Colab runtime's software, matched to Modal's evaluation and Qwen images.

Run once per runtime, in Colab's own Python, after ``pip install -e <repo>``:

    python -m mcgnn.colab.install [--local /content/mcgnn-colab] [--dry-run]

Steps, each skipped if a marker says it is done on this runtime:

1. **System packages**: the apt packages of Modal's ``base_image``
   (Java 8, Xvfb, the GL libraries, ffmpeg). Colab runs Ubuntu 22.04, as
   that image does.
2. **The simulator environment** (``ColabPaths.sim_venv``): Python 3.10,
   as Modal's image; torch, this package with its ``train`` extra, and
   MineStudio (``modal_app.SIM_PACKAGES``), installed with pip as there, and
   held to the versions Modal's evaluation recorded (``SIM_PINS``) so both
   runners execute the same libraries.
3. **Qwen's environment** (``ColabPaths.vllm_venv``): Python 3.12 and
   ``vllm==modal_e5.VLLM_VERSION`` with pillow, as Modal's ``vllm_image``.
   It is separate because vLLM's torch differs from the simulator's.
4. **The game engine**: MineStudio's ``check_engine`` into ``MINESTUDIO_DIR``,
   as Modal's ``sim_image`` build does.

``--dry-run`` prints the commands without running them.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from mcgnn.colab.paths import DEFAULT_LOCAL, ColabPaths

# Modal's base_image apt packages (mcgnn.modal_app.base_image), in the same order.
APT_PACKAGES = (
    "openjdk-8-jdk", "xvfb", "xauth", "libgl1", "libgl1-mesa-dri", "libglu1-mesa",
    "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "ffmpeg", "git", "ca-certificates",
)  # fmt: skip
# The library versions Modal's evaluation image ran (the arm A and B evaluation records,
# 2026-10-15: "environment" -> "packages"), so Colab runs the same ones. Modal's image does
# not pin them (it installs the newest that fit); these are what it resolved to.
SIM_PINS = (
    "torch==2.8.0",
    "numpy==1.26.4",
    "transformers==5.19.0",
    "huggingface_hub==2.2.0",
    "av==13.1.0",
)
SIM_PYTHON = "3.10"  # Modal's base_image: ubuntu:22.04 with add_python="3.10"
VLLM_PYTHON = "3.12"  # Modal's vllm_image: debian_slim(python_version="3.12")
JAVA_HOME = "/usr/lib/jvm/java-8-openjdk-amd64"  # Ubuntu's openjdk-8-jdk


def repo_root() -> Path:
    """The repository this package was installed from (``pip install -e``)."""
    return Path(__file__).resolve().parents[3]


def commands(paths: ColabPaths) -> list[tuple[str, list[str]]]:
    """Every install step as (marker name, shell command), in order."""
    from mcgnn.modal_app import SIM_PACKAGES
    from mcgnn.modal_e5 import VLLM_VERSION

    repo = repo_root()
    sim, vllm = paths.python(paths.sim_venv), paths.python(paths.vllm_venv)
    pins = paths.local / "sim-pins.txt"
    engine = (
        "from minestudio.simulator.entry import check_engine; check_engine(skip_confirmation=True)"
    )
    return [
        ("apt", ["bash", "-c", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
                 "apt-get install -y -qq " + " ".join(APT_PACKAGES)]),
        ("uv", [sys.executable, "-m", "pip", "install", "-q", "uv"]),
        ("sim-venv", [sys.executable, "-m", "uv", "venv", "--seed", "--python", SIM_PYTHON,
                      str(paths.sim_venv)]),
        ("sim-pins", ["bash", "-c", f"printf '%s\\n' {' '.join(SIM_PINS)} > {pins}"]),
        ("sim-torch", [str(sim), "-m", "pip", "install", "-q", "-c", str(pins), "torch"]),
        ("sim-repo", [str(sim), "-m", "pip", "install", "-q", "-c", str(pins),
                      "-e", f"{repo}[train]"]),
        ("sim-minestudio", [str(sim), "-m", "pip", "install", "-q", "-c", str(pins),
                            *SIM_PACKAGES]),
        ("vllm-venv", [sys.executable, "-m", "uv", "venv", "--seed", "--python", VLLM_PYTHON,
                       str(paths.vllm_venv)]),
        ("vllm", [str(vllm), "-m", "pip", "install", "-q", f"vllm=={VLLM_VERSION}", "pillow"]),
        ("engine", ["env", f"MINESTUDIO_DIR={paths.minestudio}", f"JAVA_HOME={JAVA_HOME}",
                    str(sim), "-c", engine]),
    ]  # fmt: skip


def install(paths: ColabPaths, dry_run: bool = False) -> None:
    """Run every step not yet done on this runtime (``commands``); stop at the first failure."""
    markers = paths.local / "installed"
    if not dry_run:
        markers.mkdir(parents=True, exist_ok=True)
    for name, command in commands(paths):
        if (markers / name).exists():
            print(f"[done] {name}", flush=True)
            continue
        print(f"[run]  {name}: {shlex.join(command)}", flush=True)
        if dry_run:
            continue
        subprocess.run(command, check=True)
        (markers / name).touch()
    print("INSTALLED" if not dry_run else "DRY RUN", flush=True)


def main() -> None:
    """Command line: ``python -m mcgnn.colab.install``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--local", type=Path, default=DEFAULT_LOCAL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    install(ColabPaths(local=args.local), args.dry_run)


if __name__ == "__main__":
    main()
