
"""
Index existing Qwen3 embeddings into ChromaDB.

Input:
- data/processed/embeddings/document_embeddings.npy
- data/processed/embeddings/chunk_metadata.jsonl

Stores:
- Document IDs
- Embeddings
- Original document text
- Relevant metadata
"""

import json
from pathlib import Path

import numpy as np

from backend.app.vector_store.chroma_store import (
    get_chroma_client,
    get_collection,
)


# Project paths
ROOT = Path(__file__).resolve().parents[3]

EMBEDDINGS_FILE = (
    ROOT / "data" / "processed" / "embeddings"
    / "document_embeddings.npy"
)

METADATA_FILE = (
    ROOT / "data" / "processed" / "embeddings"
    / "chunk_metadata.jsonl"
)

BATCH_SIZE = 100
EXPECTED_DIMENSION = 1024


def load_metadata():
    """Load chunk metadata from JSONL."""
    metadata_records = []

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                metadata_records.append(json.loads(line))

    return metadata_records


def prepare_chroma_metadata(record):
    """
    Keep only scalar metadata supported by ChromaDB.

    Nested dictionaries, lists and None values are excluded.
    """
    allowed_fields = [
        "document_id",
        "document_name",
        "category",
        "page_number",
        "chunk_index",
        "content_type",
        "language",
        "content_role",
        "clean_section_heading",
        "source_file",
        "extraction_method",
        "cleaning_status",
        "page_classification",
        "section_heading",
        "index_eligible",
    ]

    metadata = {}

    for field in allowed_fields:
        value = record.get(field)

        if isinstance(value, (str, int, float, bool)):
            metadata[field] = value

    return metadata


def validate_data(embeddings, records):
    """Validate embeddings and metadata before indexing."""

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"received {embeddings.shape[1]}."
        )

    if len(embeddings) != len(records):
        raise ValueError(
            f"Embedding count ({len(embeddings)}) "
            f"does not match metadata count ({len(records)})."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    ids = [record.get("chunk_id") for record in records]

    if any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in ids):
        raise ValueError("Every record must have a valid chunk_id.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    for record in records:
        if not isinstance(record.get("content"), str) or not record["content"].strip():
            raise ValueError(
                f"Missing original content for {record.get('chunk_id')}."
            )


def index_documents():
    """Insert or update document vectors in ChromaDB."""

    print("Loading document embeddings...")

    embeddings = np.load(EMBEDDINGS_FILE)

    print("Loading chunk metadata...")

    records = load_metadata()

    print("\nValidating data...")

    validate_data(embeddings, records)

    total_records = len(records)

    print("Validation successful!")
    print("Total records:", total_records)
    print("Embedding dimensions:", embeddings.shape[1])

    print("\nConnecting to ChromaDB...")

    client = get_chroma_client()
    collection = get_collection(client)

    print("Collection:", collection.name)
    print("\nStarting indexing...\n")

    for start in range(0, total_records, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_records)

        batch_records = records[start:end]
        batch_embeddings = embeddings[start:end]

        ids = [
            record["chunk_id"]
            for record in batch_records
        ]

        documents = [
            record["content"]
            for record in batch_records
        ]

        metadatas = [
            prepare_chroma_metadata(record)
            for record in batch_records
        ]

        collection.upsert(
            ids=ids,
            embeddings=batch_embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

        print(f"Indexed: {end}/{total_records}")

    stored_count = collection.count()

    print("\nIndexing completed!")
    print("Expected records:", total_records)
    print("Records in collection:", stored_count)

    if stored_count != total_records:
        raise RuntimeError(
            f"Expected {total_records} records, "
            f"but found {stored_count}."
        )

    print("\nAll documents indexed successfully!")


if __name__ == "__main__":
    index_documents()
