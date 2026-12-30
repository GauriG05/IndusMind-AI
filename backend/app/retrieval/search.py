
"""
Semantic search for IndusMind AI.

Responsibilities:
1. Convert a user question into an embedding.
2. Search the existing ChromaDB collection.
3. Return the most relevant document chunks.
"""

from backend.app.embedding.embedding_model import generate_query_embeddings

from backend.app.vector_store.chroma_store import (
    get_chroma_client,
    get_collection,
)


def semantic_search(query: str, top_k: int = 5, collection=None) -> list[dict]:
    """
    Search industrial document chunks using semantic similarity.

    Args:
        query: User's industrial maintenance question.
        top_k: Maximum number of results to retrieve.
        collection: Optional pre-initialized ChromaDB collection to reuse.

    Returns:
        A list of matching chunks with metadata and distance.
    """

    # Validate user input
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Step 1: Generate query embedding
    query_embedding = generate_query_embeddings([query])

    # Step 2: Reuse provided ChromaDB collection or open default client
    if collection is None:
        client = get_chroma_client()
        collection = get_collection(client)

    # Step 3: Check collection
    total_records = collection.count()

    if total_records == 0:
        return []

    # Avoid requesting more results than available records
    result_count = min(top_k, total_records)

    # Step 4: Perform semantic search
    search_results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=result_count,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    # Step 5: Format search results
    results = []

    for i in range(len(search_results["ids"][0])):
        results.append({
            "chunk_id": search_results["ids"][0][i],
            "content": search_results["documents"][0][i],
            "metadata": search_results["metadatas"][0][i],
            "distance": search_results["distances"][0][i],
        })

    return results


if __name__ == "__main__":

    question = "Why does an industrial motor bearing overheat?"

    print("\nSearching industrial documents...")
    print("Question:", question)

    results = semantic_search(question, top_k=5)

    print(f"\nRetrieved {len(results)} results:\n")

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print("=" * 70)
        print(f"Result #{rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Document:", metadata.get("document_name", "Unknown"))
        print("Page:", metadata.get("page_number", "Unknown"))
        print("Cosine distance:", round(result["distance"], 4))
        print("\nContent:")
        print(result["content"][:1000])
        print()
