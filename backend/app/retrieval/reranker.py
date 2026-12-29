
"""
BGE Reranker for IndusMind AI.

Responsibilities:
1. Retrieve candidate chunks using Hybrid Search.
2. Score query-document pairs using BGE Reranker.
3. Reorder chunks based on relevance.
"""

from sentence_transformers import CrossEncoder

from backend.app.retrieval.hybrid_search import hybrid_search

# Model configuration
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEVICE = "cpu"
MAX_LENGTH = 512
BATCH_SIZE = 2

# Retrieval configuration
CANDIDATE_TOP_K = 10
FINAL_TOP_K = 5

# Load model only when needed
_reranker = None


def get_reranker():
    """Load and return the BGE reranker model."""

    global _reranker

    if _reranker is None:
        print("Loading BGE Reranker v2 M3...")

        _reranker = CrossEncoder(
            MODEL_NAME,
            max_length=MAX_LENGTH,
            device=DEVICE,
        )

        print("Reranker loaded successfully!")

    return _reranker


def rerank_results(
    query: str,
    candidates: list[dict],
    top_k: int = FINAL_TOP_K,
) -> list[dict]:
    """
    Rerank retrieved document chunks using a Cross-Encoder.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not candidates:
        return []

    # Load reranker
    model = get_reranker()

    # Prepare query-document pairs
    pairs = [
        (query, candidate["content"])
        for candidate in candidates
    ]

    # Calculate relevance scores
    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
    )

    # Attach scores to original results
    reranked_results = []

    for candidate, score in zip(candidates, scores):
        result = candidate.copy()
        result["reranker_score"] = float(score)

        reranked_results.append(result)

    # Sort by reranker score (highest first)
    reranked_results.sort(
        key=lambda result: result["reranker_score"],
        reverse=True,
    )

    return reranked_results[:top_k]


def search_with_reranking(
    query: str,
    top_k: int = FINAL_TOP_K,
) -> list[dict]:
    """
    Perform Hybrid Search followed by Cross-Encoder reranking.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Step 1: Retrieve candidates using Hybrid Search
    candidates = hybrid_search(
        query=query,
        top_k=CANDIDATE_TOP_K,
    )

    print(f"\nHybrid Search retrieved {len(candidates)} candidates.")

    # Step 2: Rerank candidates
    results = rerank_results(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )

    return results


if __name__ == "__main__":

    question = (
        "What are the causes of excessive vibration "
        "in an industrial pump?"
    )

    print("\nRunning Hybrid Search + Reranking...")
    print("Question:", question)

    results = search_with_reranking(
        query=question,
        top_k=FINAL_TOP_K,
    )

    print(f"\nRetrieved {len(results)} reranked results:\n")

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print("=" * 70)
        print(f"Result #{rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Document:", metadata.get("document_name", "Unknown"))
        print("Page:", metadata.get("page_number", "Unknown"))
        print("Reranker Score:", round(result["reranker_score"], 4))
        print("Previous RRF Score:", round(result["rrf_score"], 6))
        print("\nContent:")
        print(result["content"][:1000])
        print()
