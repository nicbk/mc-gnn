"""Per-second samples of GPU use and memory while a paid job runs.

Modal bills CPU and memory on the larger of the request and actual use
(modal.com/docs/guide/resources, checked 2026-10-12), and an idle GPU is paid
for all the same, so each paid stage records what it actually used.

Memory is measured two ways, because neither is reliable everywhere:

- ``pss_gib``: the summed proportional set size of this process and its
  children. Unlike summed RSS, it counts each shared page once (summed RSS
  reported 78 GiB in a 32 GiB container in the 2026-10-12 pilot);
- ``cgroup_gib``: the container's own memory counter, when the sandbox exposes
  one.
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

CGROUP_FILES = (
    Path("/sys/fs/cgroup/memory.current"),  # cgroup v2
    Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),  # cgroup v1
)


def _cgroup_bytes() -> int | None:
    for path in CGROUP_FILES:
        with contextlib.suppress(OSError, ValueError):
            return int(path.read_text().strip())
    return None


def _gpu() -> tuple[float, float] | None:
    """GPU utilisation (%) and memory used (MiB) of GPU 0, from nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.splitlines()[0].split(",")  # fmt: skip
        return float(out[0]), float(out[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class Monitor:
    """Samples GPU use, GPU memory and container memory every second, per phase.

    Use as a context manager; set ``phase`` to tag the samples that follow.
    """

    def __init__(self, interval_s: float = 1.0) -> None:
        """Prepare to sample; sampling starts on entering the context."""
        self.phase = "start"
        self.samples: list[dict[str, Any]] = []
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Monitor:
        """Start the sampling thread."""
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the sampling thread."""
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        import psutil

        me = psutil.Process()
        while not self._stop.wait(self._interval):
            sample: dict[str, Any] = {"t": time.time(), "phase": self.phase}
            if (gpu := _gpu()) is not None:
                sample["gpu_util"], sample["gpu_mem_mib"] = gpu
            pss = 0
            for p in [me, *me.children(recursive=True)]:
                with contextlib.suppress(psutil.Error, AttributeError):  # exited, or no PSS
                    pss += p.memory_full_info().pss
            sample["pss_gib"] = pss / 2**30
            if (cgroup := _cgroup_bytes()) is not None:
                sample["cgroup_gib"] = cgroup / 2**30
            self.samples.append(sample)

    def stats(self) -> dict[str, dict[str, float | None]]:
        """Per phase: seconds sampled, GPU use (mean, median), and peak memories."""
        import numpy as np

        def peak(rows: list[dict[str, Any]], key: str) -> float | None:
            values = [s[key] for s in rows if key in s]
            return round(max(values), 2) if values else None

        out: dict[str, dict[str, float | None]] = {}
        for phase in dict.fromkeys(s["phase"] for s in self.samples):
            rows = [s for s in self.samples if s["phase"] == phase]
            util = [s["gpu_util"] for s in rows if "gpu_util" in s]
            out[phase] = {
                "samples": len(rows),
                "gpu_util_mean": round(float(np.mean(util)), 1) if util else None,
                "gpu_util_median": round(float(np.median(util)), 1) if util else None,
                "gpu_mem_peak_mib": peak(rows, "gpu_mem_mib"),
                "pss_peak_gib": peak(rows, "pss_gib"),
                "cgroup_peak_gib": peak(rows, "cgroup_gib"),
            }
        return out
