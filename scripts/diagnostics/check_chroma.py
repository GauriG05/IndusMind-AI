
from backend.app.vector_store.chroma_store import (
    get_chroma_client,
    get_collection,
)


def main():
    print("Initializing ChromaDB...")

    client = get_chroma_client()

    print("ChromaDB client initialized successfully!")

    print("\nCreating collection...")

    collection = get_collection(client)

    print("Collection created/retrieved successfully!")
    print("Collection name:", collection.name)
    print("Current record count:", collection.count())

    print("\nChromaDB initialization test passed!")


if __name__ == "__main__":
    main()
