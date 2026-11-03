"""Frozen text vectors for System 1: Qwen3-Embedding-0.6B, as its model card prescribes.

One recipe for every text System 1 reads (E4's instruction phrases, E5's node
texts, node types and edge types), so the same string always gets the same
vector: left padding, the last token's hidden state, L2 normalisation, and no
instruction prefix (texts are embedded as documents). The model and revision
are pinned; a table records them beside its vectors.

The JSON arm (the proposal's experiment 4, ``graphs.json_document``) reads a
whole document's tokens instead of short texts, with the same recipe applied
to every token (user, 2026-11-03): ``document_tokens`` splits the document as
the recipe does (the tokenizer appends its ``<|endoftext|>``), and
``Embedder.token_states`` gives every token its final hidden state over the
whole document, L2-normalised. The last token's is exactly the recipe's
vector of the document, as every other arm's node vector is of its text.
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


# Documents the JSON arm reads are at most a few thousand tokens (json_document.MAX_TOKENS);
# they are embedded whole, never cut by the recipe's MAX_TOKENS for short texts.
DOCUMENT_BATCH_TOKENS = 32_768  # tokens per forward pass when embedding many documents


def document_tokens(text: str) -> list[str]:
    """``text`` as the recipe tokenizes it, as token strings, the appended summary token last.

    The tokenizer appends ``<|endoftext|>``, whose final hidden state is the
    recipe's vector of the whole text (``Embedder.__call__``).
    """
    tokenizer = _tokenizer()
    return tokenizer.convert_ids_to_tokens(tokenizer(text)["input_ids"])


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

    def token_states(self, documents: Sequence[Sequence[str]]) -> list[npt.NDArray[np.float32]]:
        """Each document's ``(len(doc), DIM)`` float32 token vectors, in order (the JSON arm).

        ``documents``: token strings (``document_tokens``, possibly cut by the
        caller), each ending with the summary token. Every token's final
        hidden state over its whole document, L2-normalised: the recipe of
        ``__call__`` (same model, float32, left padding, final layer,
        normalisation) applied to every position instead of the last only.
        Documents are batched by length, at most ``DOCUMENT_BATCH_TOKENS``
        padded tokens per forward pass.
        """
        import torch
        import torch.nn.functional as F

        out: list[npt.NDArray[np.float32]] = [np.zeros((0, DIM), np.float32)] * len(documents)
        ids = [self.tokenizer.convert_tokens_to_ids(list(doc)) for doc in documents]
        order = sorted((i for i in range(len(ids)) if ids[i]), key=lambda i: len(ids[i]))
        pad = self.tokenizer.pad_token_id
        while order:
            # The next documents (shortest first) while the padded batch stays in budget.
            size = 1
            while size < len(order) and (size + 1) * len(ids[order[size]]) <= DOCUMENT_BATCH_TOKENS:
                size += 1
            chunk, order = order[:size], order[size:]
            width = max(len(ids[i]) for i in chunk)
            # Left padding, as the recipe: every document's last token is at the last position.
            input_ids = torch.tensor([[pad] * (width - len(ids[i])) + ids[i] for i in chunk])
            mask = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in chunk])
            with torch.inference_mode():
                hidden = self.model(
                    input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device)
                ).last_hidden_state  # (n, width, DIM)
            vectors = F.normalize(hidden, p=2, dim=-1).float().cpu().numpy()
            for row, i in enumerate(chunk):
                out[i] = vectors[row, width - len(ids[i]) :]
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
