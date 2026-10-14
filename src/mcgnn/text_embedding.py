"""Frozen text vectors for System 1: Qwen3-Embedding-0.6B, as its model card prescribes.

One recipe for every text System 1 reads (E4's instruction phrases, E5's node
texts, node types and edge types), so the same string always gets the same
vector: left padding, the last token's hidden state, L2 normalisation, and no
instruction prefix (texts are embedded as documents). The model and revision
are pinned; a table records them beside its vectors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # main on 2026-10-12
DIM = 1024
MAX_TOKENS = 64  # node texts are at most a few words


def embed(texts: Sequence[str], batch_size: int = 256) -> npt.NDArray[np.float32]:
    """``(len(texts), DIM)`` float32 unit vectors, in order (CPU or the default GPU)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model = model.to(device).eval()
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        batch = tokenizer(
            chunk, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state  # (n, T, DIM)
        # Left padding puts every sequence's last token at the last position.
        vectors = F.normalize(hidden[:, -1], p=2, dim=1)
        out[start : start + len(chunk)] = vectors.float().cpu().numpy()
    return out
