
"""
Generate Qwen3 embeddings for IndusMind AI's prepared dataset.

Input:
data/processed/chunks/embedding_ready_chunks.jsonl

Output:
data/processed/embeddings/document_embeddings.npy
data/processed/embeddings/chunk_metadata.jsonl
"""

import json
from pathlib import Path

import numpy as np

from backend.app.embedding.embedding_model import (
    generate_document_embeddings,
    EMBEDDING_DIMENSION
)


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "chunks"
    / "embedding_ready_chunks.jsonl"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "embeddings"

EMBEDDINGS_FILE = OUTPUT_DIR / "document_embeddings.npy"
METADATA_FILE = OUTPUT_DIR / "chunk_metadata.jsonl"

BATCH_SIZE = 4


def count_eligible_chunks():
    """Count chunks eligible for embedding."""
    count = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            chunk = json.loads(line)

            if chunk.get("index_eligible") is True:
                count += 1

    return count


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_chunks = count_eligible_chunks()

    print("Total eligible chunks:", total_chunks)
    print("Batch size:", BATCH_SIZE)
    print("Starting embedding generation...\n")

    text_batch = []
    metadata_batch = []
    embedding_batches = []

    processed = 0

    temp_metadata = OUTPUT_DIR / "chunk_metadata.tmp.jsonl"
    temp_embeddings = OUTPUT_DIR / "document_embeddings.tmp.npy"

    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as input_file, \
             open(temp_metadata, "w", encoding="utf-8") as metadata_file:

            for line in input_file:

                chunk = json.loads(line)

                if chunk.get("index_eligible") is not True:
                    continue

                text = chunk.get("embedding_text", "")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Missing embedding text for {chunk.get('chunk_id')}"
                    )

                text_batch.append(text)
                metadata_batch.append(chunk)

                if len(text_batch) == BATCH_SIZE:

                    embeddings = generate_document_embeddings(
                        text_batch,
                        batch_size=BATCH_SIZE
                    )

                    embedding_batches.append(embeddings)

                    for metadata in metadata_batch:
                        metadata_file.write(
                            json.dumps(metadata, ensure_ascii=False) + "\n"
                        )

                    processed += len(text_batch)

                    print(f"Processed: {processed}/{total_chunks}")

                    text_batch.clear()
                    metadata_batch.clear()

            # Process the final incomplete batch.
            if text_batch:

                embeddings = generate_document_embeddings(
                    text_batch,
                    batch_size=BATCH_SIZE
                )

                embedding_batches.append(embeddings)

                for metadata in metadata_batch:
                    metadata_file.write(
                        json.dumps(metadata, ensure_ascii=False) + "\n"
                    )

                processed += len(text_batch)

                print(f"Processed: {processed}/{total_chunks}")

        if not embedding_batches:
            raise ValueError("No eligible chunks were found.")

        all_embeddings = np.concatenate(embedding_batches, axis=0)

        if all_embeddings.shape != (total_chunks, EMBEDDING_DIMENSION):
            raise ValueError(
                f"Unexpected embedding shape: {all_embeddings.shape}"
            )

        np.save(temp_embeddings, all_embeddings)

        # Publish outputs after successful processing.
        temp_embeddings.replace(EMBEDDINGS_FILE)
        temp_metadata.replace(METADATA_FILE)

        print("\nEmbedding generation completed!")
        print("Total embeddings:", len(all_embeddings))
        print("Embedding shape:", all_embeddings.shape)
        print("Data type:", all_embeddings.dtype)
        print("Output directory:", OUTPUT_DIR)

    except Exception:
        temp_metadata.unlink(missing_ok=True)
        temp_embeddings.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
