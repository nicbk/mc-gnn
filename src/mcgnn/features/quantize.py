"""8-bit storage of patch tokens: int8 values with one absmax scale per token.

Halves the storage of fp16 without discarding any direction (PCA did, and lost
the menu cursor in a probe; see research/training/behavioural-cloning-recipe.md).
Training reads ``dequantize(quantize(tokens))``; the agent applies the same
``roundtrip`` to live tokens at evaluation, so both see identically
distributed inputs.
"""

from __future__ import annotations

import torch


def quantize(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(..., D)`` float tokens → ``(..., D)`` int8 values and ``(...,)`` fp16 scales."""
    scale = tokens.abs().amax(-1).clamp_min(1e-6) / 127.0
    q = (tokens / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize(
    q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Inverse of ``quantize``: ``(..., D)`` int8 and ``(...,)`` scales → ``(..., D)`` floats."""
    return q.to(dtype) * scale.to(dtype)[..., None]


def roundtrip(tokens: torch.Tensor) -> torch.Tensor:
    """What training sees for ``tokens``: quantised, then dequantised (float32)."""
    return dequantize(*quantize(tokens))
