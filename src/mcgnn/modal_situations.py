"""Modal functions for the transition test (``mcgnn.situations.run``).

    modal run src/mcgnn/modal_situations.py::transitions --ks 64,256,1024

One L4 per ``k``, in parallel, reading the recorded episodes and VPT's latents
from the Volume (``waypoint/``); each result is printed and saved to
``outputs/situations/transitions-k<k>.json`` locally. Hard stop 30 minutes per
container, no retries. Estimated (2026-11-05, unmeasured): 5–15 minutes each,
about $0.10–0.25 per ``k``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal

from mcgnn import costs, modal_app
from mcgnn.modal_app import VOLUME_MOUNT, Resources

app = modal.App("mcgnn-situations", image=modal_app.image)
app.include(modal_app.app)

TEST_RES = Resources(cpu=4.0, memory_mb=32 * 1024, gpu="L4")


@app.function(
    volumes={VOLUME_MOUNT: modal_app.volume},
    gpu=TEST_RES.gpu,
    cpu=TEST_RES.cpu,
    memory=TEST_RES.memory_mb,
    timeout=30 * 60,
    retries=0,
    scaledown_window=2,
)
def transition_test(k: int) -> dict[str, Any]:
    """The transition test at one ``k`` on the GPU (``situations.run.run_k``)."""
    import torch

    from mcgnn.situations.cluster import load
    from mcgnn.situations.run import run_k

    if not torch.cuda.is_available():
        raise RuntimeError("no GPU in the container")
    started = time.time()
    result = run_k(load(modal_app.VOLUME_ROOT / "waypoint"), k, "cuda")
    result["cost_usd_est"] = costs.estimate_cost(
        time.time() - started, TEST_RES.gpu, TEST_RES.cpu, TEST_RES.memory_mb / 1024
    )
    return result


@app.local_entrypoint()
def transitions(ks: str = "64,256,1024") -> None:
    """Run each ``k`` on its own GPU, then print and save every result."""
    from mcgnn.situations.run import OUT, print_table

    values = [int(k) for k in ks.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for result in transition_test.map(values):
        Path(OUT / f"transitions-k{result['k']}.json").write_text(json.dumps(result, indent=2))
        print_table(result)
        total += result["cost_usd_est"]
    print(f"TOTAL_COST_USD_EST {total:.3f}")
