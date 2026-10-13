"""Frozen perception encoders and the per-step features cached from them.

Each encoder turns one RGB frame into a grid of 16 px patch tokens:
- V-JEPA 2 ViT-L, with the frame repeated to fill its 2-frame tubelet (the
  official per-frame pattern, used by V-JEPA 2-AC);
- DINOv3 ViT-L/16, as the comparison.

Frames are **resized to 512×288, keeping the game's 16:9 aspect**, and every
native patch token is kept: 18 rows × 32 columns = 576 tokens per frame. The
default preprocessors centre-crop (cutting away about half of a 640×360 frame,
including parts of the hotbar and menus), so only their normalisation
statistics are used. A probe showed that coarser inputs or pooled tokens
cannot locate the 16 px menu cursor; see
research/training/behavioural-cloning-recipe.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

PATCH = 16  # pixels per patch side, for every encoder below
HEIGHT, WIDTH = 288, 512  # encoder input; 640x360 frames scale by exactly 0.8
ROWS, COLS = HEIGHT // PATCH, WIDTH // PATCH  # 18 x 32
TOKENS_PER_STEP = ROWS * COLS  # 576


@dataclass(frozen=True)
class EncoderSpec:
    """Which checkpoint to load and how to feed it."""

    hf_id: str
    revision: str  # Hugging Face commit, pinned so a model update cannot change results
    is_video: bool  # V-JEPA 2 takes (batch, frames, C, H, W)


# Revisions are each repository's main commit on 2026-10-11.
ENCODERS: dict[str, EncoderSpec] = {
    "vjepa2_vitl": EncoderSpec(
        "facebook/vjepa2-vitl-fpc64-256", "b3c1679b7c34d3255ef3547f27c7b226aefab26f", True
    ),
    # Gated: needs HF_TOKEN from an account that has accepted the licence.
    "dinov3_vitl": EncoderSpec(
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "ea8dc2863c51be0a264bab82070e3e8836b02d51",
        False,
    ),
}


def resize_frames(frames: npt.NDArray[np.uint8], device: torch.device) -> torch.Tensor:
    """Resize whole frames to the encoder input, without cropping.

    Args:
        frames: ``(N, 360, 640, 3)`` uint8 RGB (any 16:9 size works).
        device: where to place the result.

    Returns:
        ``(N, 3, 288, 512)`` float32 in [0, 1].
    """
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    return F.interpolate(
        x, size=(HEIGHT, WIDTH), mode="bilinear", antialias=True, align_corners=False
    )


class FrozenEncoder:
    """A frozen encoder that maps frames to their 18×32 grids of patch tokens."""

    def __init__(self, name: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        """Load ``name`` (a key of ``ENCODERS``) in eval mode on ``device``."""
        from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor

        self.spec = ENCODERS[name]
        self.device = device
        self.dtype = dtype
        self.model = (
            AutoModel.from_pretrained(self.spec.hf_id, revision=self.spec.revision, dtype=dtype)
            .to(device)
            .eval()
        )
        # Only the normalisation statistics are taken from the processor; resizing
        # is done by resize_frames so nothing is cropped.
        processor_cls = AutoVideoProcessor if self.spec.is_video else AutoImageProcessor
        processor = processor_cls.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        self.mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def patch_tokens(self, frames: npt.NDArray[np.uint8]) -> torch.Tensor:
        """``(N, 360, 640, 3)`` uint8 frames → ``(N, 576, D)`` patch tokens (float32).

        Tokens are in row-major order over the 18×32 grid.
        """
        x = resize_frames(frames, self.device)
        x = ((x - self.mean) / self.std).to(self.dtype)
        if self.spec.is_video:
            # One frame per clip; V-JEPA 2 repeats it to fill its 2-frame tubelet.
            tokens = self.model.get_vision_features(pixel_values_videos=x.unsqueeze(1))
        else:
            # CLS (and, for DINOv3, register) tokens come first; keep the patch grid.
            tokens = self.model(pixel_values=x).last_hidden_state[:, -TOKENS_PER_STEP:]
        if tokens.shape[1] != TOKENS_PER_STEP:
            raise ValueError(f"expected {TOKENS_PER_STEP} patch tokens, got {tokens.shape[1]}")
        return tokens.float()
