"""LangChain embeddings backed by the Apple Neural Engine, via ANEForge."""
from __future__ import annotations

from typing import List

from langchain_core.embeddings import Embeddings


class ANEEmbeddings(Embeddings):
    """A LangChain `Embeddings` that runs a sentence encoder on the Apple Neural Engine.

    The encoder runs on the ANE through ANEForge (no CoreML), matching the fp32
    reference to cosine ~1.0 at a fraction of the GPU's energy. `model` is any
    BERT-family sentence encoder on the Hugging Face hub; its pooling mode and
    normalize flag are read from the model's own sentence-transformers config, so
    mean-pooled (MiniLM, E5) and cls-pooled (BGE, GTE) models both come out right.

        from langchain_aneforge import ANEEmbeddings
        emb = ANEEmbeddings(model="BAAI/bge-small-en-v1.5")
        vec = emb.embed_query("hello world")

    Pass `int8=True` to stream int8 weights (half the size, cosine ~0.9999).
    Runs only on Apple Silicon macOS, where ANEForge can reach the engine.
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", int8: bool = False) -> None:
        from aneforge.sentence_transformers import SentenceTransformer  # lazy: Apple-Silicon only
        self.model = model
        self._st = SentenceTransformer(model, int8=int8)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs = self._st.encode(list(texts))
        return vecs.astype(float).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._st.encode(text).astype(float).tolist()
