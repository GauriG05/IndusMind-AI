
"""
BM25 keyword search for IndusMind AI.

Uses existing document chunks to retrieve
relevant passages based on keyword matching.
"""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# Project paths
ROOT = Path(__file__).resolve().parents[3]

METADATA_FILE = (
    ROOT / "data" / "processed" / "embeddings"
    / "chunk_metadata.jsonl"
)


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.

    Example:
    "Motor Bearing Overheating"
    becomes:
    ["motor", "bearing", "overheating"]
    """
    return re.findall(r"\b\w+\b", text.lower())


def load_chunks() -> list[dict]:
    """Load existing chunk records from JSONL."""

    chunks = []

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def build_bm25_index(chunks: list[dict]):
    """Build a BM25 index from document chunk content."""

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, tokenized_corpus


def bm25_search(
    query: str,
    chunks: list[dict],
    bm25,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve relevant chunks using BM25."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        # Ignore chunks with no matching BM25 terms
        if score <= 0:
            break

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "metadata": chunk,
            "score": score,
        })

        if len(results) >= top_k:
            break

    return results


if __name__ == "__main__":

    print("Loading document chunks...")

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25, _ = build_bm25_index(chunks)

    print("BM25 index created successfully!")

    question = "What are the causes of excessive vibration in an industrial pump?"

    print("\nSearching industrial documents...")
    print("Question:", question)

    results = bm25_search(
        query=question,
        chunks=chunks,
        bm25=bm25,
        top_k=5,
    )

    print(f"\nRetrieved {len(results)} results:\n")

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print("=" * 70)
        print(f"Result #{rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Document:", metadata.get("document_name", "Unknown"))
        print("Page:", metadata.get("page_number", "Unknown"))
        print("BM25 score:", round(result["score"], 4))
        print("\nContent:")
        print(result["content"][:1000])
        print()
