"""DINOv3's CLS token beside its patch tokens, from the same forward pass (the proposal's runs).

The feature cache (``mcgnn.stages.extract``) keeps only the 576 patch tokens of
each frame. The proposal's experiments also read DINOv3's CLS token, its global
summary of the frame, as the base transformer's first token (user, 2026-11-03;
``mcgnn.policy``).

``cls_and_patches`` runs ``FrozenEncoder``'s model on frames exactly as
``FrozenEncoder.patch_tokens`` does (the same resize, normalisation, dtype and
model call) and returns the CLS (position 0 of the final hidden states, after
DINOv3's final LayerNorm, as the patches are) with the patches. It lives here,
not in ``mcgnn.features.encoders``, because that module is part of the
extraction stage's code, whose hash keys the cached features: changing it would
change those keys and orphan the cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mcgnn.features.encoders import TOKENS_PER_STEP, resize_frames

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from mcgnn.features.encoders import FrozenEncoder


@torch.inference_mode()
def cls_and_patches(
    encoder: FrozenEncoder, frames: npt.NDArray[np.uint8]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(N, 360, 640, 3)`` uint8 frames → CLS ``(N, D)`` and patches ``(N, 576, D)``, float32.

    DINOv3 only (an image model: CLS first, then 4 register tokens, then the
    patch grid in row-major order). The patches equal ``encoder.patch_tokens``'
    for the same frames.
    """
    if encoder.spec.is_video:
        raise ValueError("cls_and_patches needs an image encoder (DINOv3), not V-JEPA 2")
    x = resize_frames(frames, encoder.device)
    x = ((x - encoder.mean) / encoder.std).to(encoder.dtype)
    hidden = encoder.model(pixel_values=x).last_hidden_state  # (N, 1 + registers + 576, D)
    patches = hidden[:, -TOKENS_PER_STEP:]
    if patches.shape[1] != TOKENS_PER_STEP:
        raise ValueError(f"expected {TOKENS_PER_STEP} patch tokens, got {patches.shape[1]}")
    return hidden[:, 0].float(), patches.float()
