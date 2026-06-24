"""Interface + on-device tests for ANEEmbeddings.

The interface test runs anywhere. The embedding tests need Apple Silicon with a
working ANEForge install and are skipped otherwise.
"""
import importlib.util

import pytest

from langchain_aneforge import ANEEmbeddings

_HAS_ANE = importlib.util.find_spec("aneforge") is not None


def test_is_langchain_embeddings():
    from langchain_core.embeddings import Embeddings
    assert issubclass(ANEEmbeddings, Embeddings)


@pytest.mark.skipif(not _HAS_ANE, reason="needs aneforge on Apple Silicon")
def test_embed_query_and_documents():
    emb = ANEEmbeddings("sentence-transformers/all-MiniLM-L6-v2")
    q = emb.embed_query("hello world")
    assert isinstance(q, list) and len(q) == 384 and all(isinstance(x, float) for x in q)

    docs = emb.embed_documents(["a passage", "another passage"])
    assert len(docs) == 2 and len(docs[0]) == 384
