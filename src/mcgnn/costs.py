"""Estimated dollar cost of a Modal container, from Modal's published rates.

Modal's billing API is only available on Team and Enterprise plans, so each
job records an estimate (research/experiment-tracking/monitoring-and-presentation.md).
Rates are per second, from https://modal.com/pricing (checked 2026-10-11).
"""

from __future__ import annotations

# H100: Modal's pricing page, 2026-10-12 ($0.001097/s).
# A100 checked 2026-10-12; H100 from Modal's pricing page, 2026-10-12.
# B200 from Modal's pricing page, 2026-10-14 ($0.001736/s).
GPU_RATE_PER_S = {
    "L4": 0.000222,
    "A10": 0.000306,  # modal.com/pricing, read 2026-11-05 (Modal requests it as "A10G")
    "L40S": 0.000542,  # modal.com/pricing, read 2026-11-05
    "A100-80GB": 0.000694,
    "H100": 0.001097,
    "B200": 0.001736,
    None: 0.0,
}
CPU_CORE_RATE_PER_S = 0.0000131  # per physical core
MEMORY_GIB_RATE_PER_S = 0.00000222


# Non-preemptible functions pay 3x for CPU and memory
# (https://modal.com/docs/guide/preemption, checked 2026-10-12).
NONPREEMPTIBLE_MULTIPLIER = 3.0


def estimate_cost(
    seconds: float,
    gpu: str | None,
    cpu_cores: float,
    memory_gib: float,
    nonpreemptible: bool = False,
) -> float:
    """Dollars for ``seconds`` of one container with the given resources."""
    host = cpu_cores * CPU_CORE_RATE_PER_S + memory_gib * MEMORY_GIB_RATE_PER_S
    if nonpreemptible:
        host *= NONPREEMPTIBLE_MULTIPLIER
    return round(seconds * (GPU_RATE_PER_S[gpu] + host), 4)
