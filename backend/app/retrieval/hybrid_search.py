
"""
Hybrid search for IndusMind AI.

Combines:
1. Semantic search using Qwen3 + ChromaDB.
2. Keyword search using BM25.
3. Reciprocal Rank Fusion (RRF).
"""

from backend.app.retrieval.search import semantic_search
from backend.app.retrieval.bm25_search import (
    load_chunks,
    build_bm25_index,
    bm25_search,
)


# RRF configuration
RRF_K = 60
RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5


def reciprocal_rank_fusion(
    semantic_results: list[dict],
    bm25_results: list[dict],
    k: int = RRF_K,
) -> list[dict]:
    """
    Combine semantic and BM25 rankings using RRF.
    """

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("RRF k must be a positive integer.")

    fused_results = {}

    # Process semantic search rankings
    for rank, result in enumerate(semantic_results, start=1):

        chunk_id = result["chunk_id"]

        if chunk_id not in fused_results:
            fused_results[chunk_id] = {
                "chunk_id": chunk_id,
                "content": result["content"],
                "metadata": result["metadata"],
                "rrf_score": 0.0,
                "semantic_rank": None,
                "bm25_rank": None,
                "semantic_distance": None,
                "bm25_score": None,
                "bm25_matched_terms": [],
                "bm25_query_term_count": None,
            }

        fused_results[chunk_id]["rrf_score"] += 1 / (k + rank)
        fused_results[chunk_id]["semantic_rank"] = rank
        if "distance" in result and result["distance"] is not None:
            fused_results[chunk_id]["semantic_distance"] = float(result["distance"])

    # Process BM25 search rankings
    for rank, result in enumerate(bm25_results, start=1):

        chunk_id = result["chunk_id"]

        if chunk_id not in fused_results:
            fused_results[chunk_id] = {
                "chunk_id": chunk_id,
                "content": result["content"],
                "metadata": result["metadata"],
                "rrf_score": 0.0,
                "semantic_rank": None,
                "bm25_rank": None,
                "semantic_distance": None,
                "bm25_score": None,
                "bm25_matched_terms": [],
                "bm25_query_term_count": None,
            }

        fused_results[chunk_id]["rrf_score"] += 1 / (k + rank)
        fused_results[chunk_id]["bm25_rank"] = rank
        if "score" in result and result["score"] is not None:
            fused_results[chunk_id]["bm25_score"] = float(result["score"])
        if "matched_terms" in result and result["matched_terms"] is not None:
            fused_results[chunk_id]["bm25_matched_terms"] = list(result["matched_terms"])
        if "query_term_count" in result and result["query_term_count"] is not None:
            fused_results[chunk_id]["bm25_query_term_count"] = int(result["query_term_count"])

    # Sort by combined RRF score
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )

    return ranked_results


def hybrid_search(
    query: str,
    top_k: int = FINAL_TOP_K,
    chunks: list[dict] | None = None,
    bm25=None,
    retrieval_top_k: int = RETRIEVAL_TOP_K,
    collection=None,
) -> list[dict]:
    """
    Run semantic and BM25 search, then combine results.

    Optionally accepts preloaded chunks, a prebuilt BM25 index, and a
    ChromaDB collection so callers can avoid rebuilding/reopening them.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(retrieval_top_k, int)
        or isinstance(retrieval_top_k, bool)
        or retrieval_top_k <= 0
    ):
        raise ValueError("retrieval_top_k must be a positive integer.")

    if (chunks is None) != (bm25 is None):
        raise ValueError("Both chunks and bm25 must be provided together.")

    # Load chunks and build BM25 index only when not supplied by caller
    if chunks is None:
        chunks = load_chunks()
        bm25, _ = build_bm25_index(chunks)

    # Run semantic search
    semantic_results = semantic_search(
        query=query,
        top_k=retrieval_top_k,
        collection=collection,
    )

    # Run BM25 search
    keyword_results = bm25_search(
        query=query,
        chunks=chunks,
        bm25=bm25,
        top_k=retrieval_top_k,
    )

    # Combine rankings using RRF
    fused_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        bm25_results=keyword_results,
    )

    return fused_results[:top_k]


if __name__ == "__main__":

    question = (
        "What are the causes of excessive vibration "
        "in an industrial pump?"
    )

    print("\nRunning hybrid search...")
    print("Question:", question)

    results = hybrid_search(question, top_k=FINAL_TOP_K)

    print(f"\nRetrieved {len(results)} hybrid results:\n")

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print("=" * 70)
        print(f"Result #{rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Document:", metadata.get("document_name", "Unknown"))
        print("Page:", metadata.get("page_number", "Unknown"))
        print("RRF Score:", round(result["rrf_score"], 6))
        print("Semantic Rank:", result["semantic_rank"])
        print("BM25 Rank:", result["bm25_rank"])
        print("\nContent:")
        print(result["content"][:1000])
        print()
