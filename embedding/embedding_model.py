
"""
Qwen3 embedding model for IndusMind AI.

Generates normalized document and query embeddings
using Qwen3-Embedding-0.6B.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


# Model configuration
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
DEVICE = "cpu"
EMBEDDING_DIMENSION = 1024
MAX_SEQUENCE_LENGTH = 1536
DEFAULT_BATCH_SIZE = 4


# Custom instruction for industrial maintenance queries
QUERY_INSTRUCTION = (
    "Given an industrial maintenance question, "
    "retrieve relevant passages from industrial "
    "equipment manuals that answer the question."
)


# Global model instance
_model = None


def get_model():
    """
    Load the embedding model once and reuse it.

    Lazy loading prevents unnecessary model initialization
    when this module is imported.
    """
    global _model

    if _model is None:
        _model = SentenceTransformer(
            MODEL_NAME,
            device=DEVICE
        )

        _model.max_seq_length = MAX_SEQUENCE_LENGTH

    return _model


def _validate_texts(texts: list[str]) -> None:
    """
    Validate input texts before generating embeddings.
    """
    if not texts:
        raise ValueError("Input texts cannot be empty.")

    if not all(
        isinstance(text, str) and text.strip()
        for text in texts
    ):
        raise ValueError(
            "Every input must be a non-empty string."
        )


def _validate_batch_size(batch_size: int) -> None:
    """Validate the requested batch size."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise ValueError("Batch size must be a positive integer.")

    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")


def _normalize_embeddings(
    embeddings: np.ndarray
) -> np.ndarray:
    """
    Convert embeddings to float32 and apply L2 normalization.
    """
    embeddings = embeddings.astype(np.float32)

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError(
            "Model generated a zero-length embedding."
        )

    return embeddings / norms


def generate_document_embeddings(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE
) -> np.ndarray:
    """
    Generate embeddings for industrial document chunks.

    Args:
        texts: List of document text strings.
        batch_size: Number of texts processed per batch.

    Returns:
        Normalized float32 embedding vectors.
    """
    _validate_texts(texts)
    _validate_batch_size(batch_size)

    model = get_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return _normalize_embeddings(embeddings)


def generate_query_embeddings(
    queries: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE
) -> np.ndarray:
    """
    Generate embeddings for user questions.

    Automatically applies the industrial retrieval instruction.

    Args:
        queries: List of user questions.
        batch_size: Number of questions processed per batch.

    Returns:
        Normalized float32 query embedding vectors.
    """
    _validate_texts(queries)
    _validate_batch_size(batch_size)

    model = get_model()

    query_prompt = (
        f"Instruct: {QUERY_INSTRUCTION}\n"
        "Query: "
    )

    embeddings = model.encode(
        queries,
        prompt=query_prompt,
        batch_size=batch_size,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return _normalize_embeddings(embeddings)
