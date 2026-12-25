"""EXPERIMENTAL Qwen3 embedding prototype — NOT used by IndusMind AI application.

NOTE: BGE-M3 is the finalized embedding model for IndusMind AI.
This isolated prototype preserves an early Qwen/Qwen3-Embedding-0.6B smoke test
with lazy model loading so importing this module does not trigger model downloads
or heavy CPU initialization.
"""

from __future__ import annotations

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
DEVICE = "cpu"
EMBEDDING_DIMENSION = 1024

_model = None


def get_model():
    """Lazily initialize the experimental SentenceTransformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    return _model


def generate_embeddings(texts: list[str]):
    """Encode texts into L2-normalized vectors using the experimental Qwen3 model."""
    model = get_model()
    return model.encode(texts, normalize_embeddings=True)
