
"""
Test Qwen3 document and query embeddings.

Run from the repository root:

python -m scripts.diagnostics.check_embeddings
"""

import numpy as np

from backend.app.embedding.embedding_model import (
    generate_document_embeddings,
    generate_query_embeddings,
    EMBEDDING_DIMENSION,
)


def main():
    documents = [
        "High bearing temperature may result from insufficient lubrication.",
        "Blocked cooling passages can cause industrial pumps to overheat.",
    ]

    queries = [
        "Why is my motor bearing getting hot?"
    ]

    print("Generating document embeddings...")
    document_embeddings = generate_document_embeddings(documents)

    print("Generating query embeddings...")
    query_embeddings = generate_query_embeddings(queries)

    # Check document embedding dimensions.
    assert document_embeddings.shape == (
        len(documents),
        EMBEDDING_DIMENSION,
    )

    # Check query embedding dimensions.
    assert query_embeddings.shape == (
        len(queries),
        EMBEDDING_DIMENSION,
    )

    # Check numerical validity.
    assert np.isfinite(document_embeddings).all()
    assert np.isfinite(query_embeddings).all()

    # Check L2 normalization.
    document_norms = np.linalg.norm(document_embeddings, axis=1)
    query_norms = np.linalg.norm(query_embeddings, axis=1)

    assert np.allclose(document_norms, 1.0, atol=1e-5)
    assert np.allclose(query_norms, 1.0, atol=1e-5)

    # Calculate query-to-document cosine similarity.
    similarities = np.dot(
        query_embeddings,
        document_embeddings.T,
    )

    print("\nAll tests passed!")

    print("\nDocument embedding shape:", document_embeddings.shape)
    print("Query embedding shape:", query_embeddings.shape)

    print("\nDocument vector norms:", document_norms)
    print("Query vector norms:", query_norms)

    print("\nQuery-to-document similarity:")

    for i, document in enumerate(documents):
        print(f"Document {i + 1}: {document}")
        print(f"Similarity: {similarities[0][i]:.4f}\n")


if __name__ == "__main__":
    main()
