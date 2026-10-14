"""The shared text-embedding recipe (``mcgnn.text_embedding``) is the instruction table's."""

from __future__ import annotations

import pytest

from mcgnn import instruction_embeddings, text_embedding


def test_the_instruction_table_was_made_with_the_shared_model_and_revision():
    assert instruction_embeddings.MODEL == text_embedding.MODEL
    assert instruction_embeddings.REVISION == text_embedding.REVISION
    assert instruction_embeddings.SHAPE[1] == text_embedding.DIM


@pytest.mark.slow
def test_embed_reproduces_the_stored_instruction_vectors():
    """Downloads the 0.6B model (about 1.2 GB) and runs it on the CPU: marked slow."""
    import numpy as np

    from mcgnn.instructions import PHRASES, load_embeddings

    table, _ = load_embeddings()
    vectors = text_embedding.embed(list(PHRASES[1:]))
    assert np.abs(vectors - table[1:].astype(np.float32)).max() < 1e-3  # float16 storage
