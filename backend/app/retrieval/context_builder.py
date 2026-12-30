
"""Build grounded context and source references for IndusMind AI."""

from typing import Any


def build_context(
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Convert retrieved chunks into formatted context for answer generation.

    Each unique document-page combination receives a source ID.
    Source metadata is returned separately for citation display.
    """

    if not isinstance(retrieved_chunks, list):
        raise ValueError("retrieved_chunks must be a list.")

    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    source_lookup: dict[tuple[str, Any], dict[str, Any]] = {}
    chunk_signals: list[dict[str, Any]] = []
    semantic_distances: list[float] = []
    reranker_scores: list[float] = []
    bm25_scores: list[float] = []

    for chunk in retrieved_chunks:

        # Skip invalid chunk entries.
        if not isinstance(chunk, dict):
            continue

        # Validate content.
        content = chunk.get("content", "")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        # Read metadata safely.
        metadata = chunk.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        document_name = metadata.get(
            "document_name", "Unknown document"
        )
        document_id = metadata.get(
            "document_id", "unknown"
        )
        page_number = metadata.get(
            "page_number", "Unknown"
        )
        chunk_id = chunk.get("chunk_id", "")

        # Collect retrieval telemetry for downstream evidence-sufficiency checks.
        sem_dist = chunk.get("semantic_distance")
        if sem_dist is None and chunk.get("distance") is not None:
            sem_dist = chunk.get("distance")
        if isinstance(sem_dist, (int, float)) and not isinstance(sem_dist, bool):
            sem_dist_val: float | None = float(sem_dist)
            semantic_distances.append(sem_dist_val)
        else:
            sem_dist_val = None

        rer_score = chunk.get("reranker_score")
        if isinstance(rer_score, (int, float)) and not isinstance(rer_score, bool):
            rer_score_val: float | None = float(rer_score)
            reranker_scores.append(rer_score_val)
        else:
            rer_score_val = None

        bm_score = chunk.get("bm25_score")
        if bm_score is None and chunk.get("score") is not None:
            bm_score = chunk.get("score")
        if isinstance(bm_score, (int, float)) and not isinstance(bm_score, bool):
            bm_score_val: float | None = float(bm_score)
            bm25_scores.append(bm_score_val)
        else:
            bm_score_val = None

        chunk_signals.append({
            "chunk_id": chunk_id,
            "semantic_distance": sem_dist_val,
            "semantic_rank": chunk.get("semantic_rank"),
            "bm25_score": bm_score_val,
            "bm25_rank": chunk.get("bm25_rank"),
            "bm25_matched_terms": list(chunk.get("bm25_matched_terms") or []),
            "rrf_score": chunk.get("rrf_score"),
            "reranker_score": rer_score_val,
        })

        # Identify a unique source by document and page.
        source_key = (document_id, page_number)

        if source_key not in source_lookup:

            source_id = f"S{len(sources) + 1}"

            source = {
                "source_id": source_id,
                "document_id": document_id,
                "document_name": document_name,
                "page_number": page_number,
                "source_file": metadata.get("source_file"),
                "chunk_ids": [],
            }

            sources.append(source)
            source_lookup[source_key] = source

        else:
            source = source_lookup[source_key]
            source_id = source["source_id"]

        # Add chunk ID without duplicates.
        if chunk_id and chunk_id not in source["chunk_ids"]:
            source["chunk_ids"].append(chunk_id)

        # Format context for the LLM.
        context_parts.append(
            f"[{source_id}]\n"
            f"Document: {document_name}\n"
            f"Page: {page_number}\n"
            f"Content:\n{content}"
        )

    retrieval_signals = {
        "has_semantic_distances": bool(semantic_distances),
        "min_semantic_distance": min(semantic_distances) if semantic_distances else None,
        "has_reranker_scores": bool(reranker_scores),
        "max_reranker_score": max(reranker_scores) if reranker_scores else None,
        "has_bm25_scores": bool(bm25_scores),
        "max_bm25_score": max(bm25_scores) if bm25_scores else None,
        "chunks": chunk_signals,
    }

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "source_count": len(sources),
        "chunk_count": len(context_parts),
        "retrieval_signals": retrieval_signals,
    }
