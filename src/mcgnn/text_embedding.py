"""Frozen text vectors for System 1: Qwen3-Embedding-0.6B, as its model card prescribes.

One recipe for every text System 1 reads (E4's instruction phrases, E5's node
texts, node types and edge types), so the same string always gets the same
vector: left padding, the last token's hidden state, L2 normalisation, and no
instruction prefix (texts are embedded as documents). The model and revision
are pinned; a table records them beside its vectors.

The JSON arm (the proposal's experiment 4, ``graphs.json_document``) reads
tokens instead of texts: ``tokens`` splits a document with the same model's
tokenizer, and ``token_vectors`` gives each token its row of the model's
input embeddings.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # main on 2026-10-12
DIM = 1024
MAX_TOKENS = 64  # node texts are at most a few words


@functools.cache
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def tokens(text: str) -> list[str]:
    """``text`` split by the encoder's tokenizer, as token strings (one per vocabulary entry).

    For the JSON arm (``graphs.json_document``). No special tokens are added.
    """
    tokenizer = _tokenizer()
    return tokenizer.convert_ids_to_tokens(tokenizer(text, add_special_tokens=False)["input_ids"])


def token_vectors(pieces: Sequence[str]) -> npt.NDArray[np.float32]:
    """``(len(pieces), DIM)`` float32: each token's row of the encoder's input embeddings.

    The JSON arm's word vectors (``graphs.json_document``): the vectors the
    encoder starts from, before any context, so one token always has one
    vector. Not normalised (the rows are used as stored). The table is loaded
    once per process, on the CPU (``_input_embeddings``).
    """
    if len(pieces) == 0:
        return np.zeros((0, DIM), dtype=np.float32)
    tokenizer = _tokenizer()
    ids = tokenizer.convert_tokens_to_ids(list(pieces))
    unknown = [p for p, i in zip(pieces, ids, strict=True) if i is None]
    if unknown:
        raise KeyError(f"not tokens of {MODEL}: {unknown[:5]}")
    return _input_embeddings()[ids]


@functools.cache
def _input_embeddings() -> npt.NDArray[np.float32]:
    """``(vocabulary, DIM)`` float32: the pinned model's input embedding table (about 620 MB)."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    with torch.no_grad():
        return model.get_input_embeddings().weight.numpy().copy()


def embed(texts: Sequence[str], batch_size: int = 256) -> npt.NDArray[np.float32]:
    """``(len(texts), DIM)`` float32 unit vectors, in order (CPU or the default GPU)."""
    return Embedder()(texts, batch_size)


class Embedder:
    """The pinned encoder, loaded once, for callers that embed many times (evaluation)."""

    def __init__(self) -> None:
        """Load the tokenizer and model (on the default GPU if there is one)."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, padding_side="left"
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
        self.model = model.to(self.device).eval()

    def __call__(self, texts: Sequence[str], batch_size: int = 256) -> npt.NDArray[np.float32]:
        """``(len(texts), DIM)`` float32 unit vectors, in order."""
        import torch
        import torch.nn.functional as F

        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            batch = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state  # (n, T, DIM)
            # Left padding puts every sequence's last token at the last position.
            vectors = F.normalize(hidden[:, -1], p=2, dim=1)
            out[start : start + len(chunk)] = vectors.float().cpu().numpy()
        return out


class TextVectors:
    """Every text's vector for one evaluation run, as training stored it.

    Seeded with the training table's texts and their stored vectors
    (``texts.npy``, float16), so a string seen in training gets exactly the
    vector System 1 was trained on. A new string (open vocabulary) is embedded
    once with the same recipe and rounded to float16 like the stored ones.
    """

    def __init__(
        self,
        texts: Sequence[str],
        vectors: npt.NDArray[np.floating],
        embedder: Callable[[Sequence[str]], npt.NDArray[np.float32]] | None = None,
    ) -> None:
        """``vectors``: ``(len(texts), DIM)``; ``embedder``: loaded on first need if None."""
        if vectors.shape != (len(texts), DIM):
            raise ValueError(f"vectors {vectors.shape} do not fit {len(texts)} texts")
        self.index = {t: i for i, t in enumerate(texts)}
        self.rows = [np.asarray(v, dtype=np.float16) for v in vectors]
        self.embedder = embedder
        self.embedded = 0  # strings not seen in training

    def __call__(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """``(len(texts), DIM)`` float32: each text's vector (new ones embedded first).

        No texts gives ``(0, DIM)``: an episode whose ticks so far hold no graph
        at all (an invalid first belief and an empty choice) has an empty table.
        """
        if len(texts) == 0:
            return np.zeros((0, DIM), dtype=np.float32)
        new = sorted({t for t in texts if t not in self.index})
        if new:
            if self.embedder is None:
                self.embedder = Embedder()
            for text, vector in zip(new, self.embedder(new), strict=True):
                self.index[text] = len(self.rows)
                self.rows.append(vector.astype(np.float16))
            self.embedded += len(new)
        return np.stack([self.rows[self.index[t]] for t in texts]).astype(np.float32)
