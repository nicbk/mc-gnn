"""Where the Colab runner keeps things: fast local disk for software, Drive for what must last.

The local disk (``/content``) is fast and lost when the runtime ends: the two
virtual environments, the game engine, Qwen's weights and the running
evaluation's working copy. Google Drive survives the runtime: the fetched
inputs and every evaluation's results, which ``run`` copies there as they land.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_LOCAL = Path("/content/mcgnn-colab")
DEFAULT_DRIVE = Path("/content/drive/MyDrive/mcgnn")


@dataclass(frozen=True)
class ColabPaths:
    """Every path the runner uses, from a local root and a Drive root."""

    local: Path = DEFAULT_LOCAL
    drive: Path = DEFAULT_DRIVE

    @property
    def sim_venv(self) -> Path:
        """The simulator, encoder and policy environment (Python 3.10, Modal's versions)."""
        return self.local / "venv-sim"

    @property
    def vllm_venv(self) -> Path:
        """Qwen's environment (Python 3.12, Modal's vLLM version)."""
        return self.local / "venv-vllm"

    @property
    def minestudio(self) -> Path:
        """``MINESTUDIO_DIR``: MineStudio's game engine."""
        return self.local / "minestudio"

    @property
    def hf_cache(self) -> Path:
        """Model snapshots: Qwen's pinned revision (``system2.snapshot_dir`` layout)."""
        return self.local / "hf-cache"

    @property
    def hf_home(self) -> Path:
        """``HF_HOME``: the encoder and text embedder the evaluation downloads itself."""
        return self.local / "hf-home"

    @property
    def work(self) -> Path:
        """Running evaluations' working copies (``work/<key>``)."""
        return self.local / "work"

    @property
    def inputs(self) -> Path:
        """Inputs fetched from the Modal Volume, under their Volume paths (on Drive)."""
        return self.drive / "volume"

    @property
    def results(self) -> Path:
        """Finished and partial evaluations (``results/<key>``, on Drive)."""
        return self.drive / "results"

    def python(self, venv: Path) -> Path:
        """A virtual environment's interpreter."""
        return venv / "bin" / "python"
