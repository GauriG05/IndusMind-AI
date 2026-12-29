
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

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "source_count": len(sources),
        "chunk_count": len(context_parts),
    }
