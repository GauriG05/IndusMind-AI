
"""
ChromaDB vector store for IndusMind AI.

Responsibilities:
1. Initialize a persistent ChromaDB client.
2. Create or retrieve the industrial documents collection.
"""

from pathlib import Path

import chromadb


# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Local persistent database directory
CHROMA_DB_PATH = ROOT / "data" / "chroma_db"

# Collection name
COLLECTION_NAME = "industrial_documents"


def get_chroma_client():
    """
    Initialize and return a persistent ChromaDB client.

    The database is stored locally and remains available
    after the application restarts.
    """
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH)
    )

    return client


def get_collection(client):
    """
    Create the collection if it does not exist.
    Otherwise, retrieve the existing collection.
    """
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Industrial document embeddings for IndusMind AI",
            "hnsw:space": "cosine"
        }
    )

    return collection
