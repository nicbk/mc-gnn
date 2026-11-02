"""Success-rate statistics (research/benchmarks/task-suite.md: 95% Wilson intervals)."""

from __future__ import annotations

import math


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Unlike the normal approximation, it stays inside [0, 1] and is sensible at
    0 or ``trials`` successes, which small benchmark runs often produce.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError(f"successes={successes} outside [0, {trials}]")
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value for two arms evaluated on the same trials.

    ``only_a`` and ``only_b`` count the paired trials (same task, world and
    seed) that exactly one arm won; trials both or neither won carry no
    information about the difference. Under the null each discordant trial is
    a fair coin, so the p-value is twice the binomial tail of the smaller
    count, capped at 1. Used for every arm comparison in E5
    (features/system2-graph/e5-results/methods.md).
    """
    if only_a < 0 or only_b < 0:
        raise ValueError("counts must be non-negative")
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)
