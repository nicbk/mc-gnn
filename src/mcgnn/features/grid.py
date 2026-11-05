"""DINOv3's CLS plus a 2×2-pooled patch grid: the graph-contrastive experiment's vision tokens.

The user kept the patch inputs with their grid structure
(features/graph-contrastive-training/index.md, U38) and accepted the agent's
9×16 pooled grid as the storage that fits (U47): the full 18×32 grid of 576
tokens for about 450k steps would be about 265 GB, more than the trainer can
hold in host memory.

One function serves the extraction stage (``mcgnn.stages.grid_extract``) and
the live evaluation (``mcgnn.gct.live``), so the policy sees the same tokens in
both. Token 0 is the CLS; tokens 1..144 are the pooled grid in row-major order
(row ``r``, column ``c`` at ``1 + 16 r + c``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mcgnn.features.cls import cls_and_patches

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from mcgnn.features.encoders import FrozenEncoder

GRID_ROWS, GRID_COLS = 9, 16  # the encoder's 18×32 patch grid, pooled 2×2
GRID_TOKENS = 1 + GRID_ROWS * GRID_COLS  # CLS first


def pool_grid(patches: torch.Tensor) -> torch.Tensor:
    """``(N, 576, D)`` patches (18×32, row-major) → ``(N, 144, D)``: means of 2×2 blocks."""
    n, _, d = patches.shape
    grid = patches.reshape(n, GRID_ROWS, 2, GRID_COLS, 2, d)
    return grid.mean(dim=(2, 4)).reshape(n, GRID_ROWS * GRID_COLS, d)


@torch.inference_mode()
def grid_tokens(encoder: FrozenEncoder, frames: npt.NDArray[np.uint8]) -> torch.Tensor:
    """``(N, 360, 640, 3)`` uint8 frames → ``(N, 145, D)`` float32: CLS, then the pooled grid."""
    cls, patches = cls_and_patches(encoder, frames)
    return torch.cat([cls[:, None], pool_grid(patches)], dim=1)
