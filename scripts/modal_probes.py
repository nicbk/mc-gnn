"""Run the token probes on Modal GPUs in parallel (one container per script run).

Same image, Volume and Hugging Face secret as ``mcgnn.modal_app``; kept out of
the production app. Each run has a 20 min hard stop. Results are written to
``/vol/probes/`` and printed. Launch:

    modal run scripts/modal_probes.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

from mcgnn.modal_app import VOLUME_MOUNT, hf_secret, image, volume

app = modal.App("mcgnn-probes", image=image.add_local_dir(Path(__file__).parent, "/root/scripts"))
WORK = "/vol/probes"
# Each run has its own work directory: the Volume has no cross-container locking,
# so concurrent downloads of the same clips into one path could corrupt them.
RUNS = {
    "A": ["probe_resolution.py", f"{WORK}/A", "60", "dinov3_vitl", "A"],
    "BDE": ["probe_resolution.py", f"{WORK}/BDE", "60", "dinov3_vitl", "D,E"],
    "CF": ["probe_compression.py", f"{WORK}/CF", "60", "dinov3_vitl"],
}


@app.function(
    volumes={VOLUME_MOUNT: volume},
    secrets=[hf_secret],
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=20 * 60,
    retries=0,
)
def run(name: str) -> dict:
    Path(RUNS[name][1], "hf-cache").mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-u", f"/root/scripts/{RUNS[name][0]}", *RUNS[name][1:]]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    volume.commit()
    lines = [
        ln
        for ln in done.stdout.splitlines()
        if ln[:2] in {"A_", "B_", "C ", "D_", "E_", "F ", "F_"} or ln.startswith("menu")
    ]
    return {
        "name": name,
        "returncode": done.returncode,
        "lines": lines,
        "stderr_tail": done.stderr[-1500:],
    }


@app.local_entrypoint()
def main() -> None:
    for out in run.map(list(RUNS)):
        print(json.dumps(out, indent=2))
