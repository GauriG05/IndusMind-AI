
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = ROOT / "data/processed/validated/validated_text.jsonl"
CHUNK_FILE = ROOT / "data/processed/chunks/recursive_text_chunks.jsonl"

CHUNK_SIZE_LIMIT = 1200
EXPECTED_OVERLAP = 200


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {error}"
                )

    return records


def main():
    print("\nFULL DATASET CHUNK VALIDATION")
    print("=" * 60)

    source_records = load_jsonl(SOURCE_FILE)
    chunks = load_jsonl(CHUNK_FILE)

    print(f"Source pages: {len(source_records)}")
    print(f"Generated chunks: {len(chunks)}")

    # Build source-page lookup.
    source_lookup = {}

    for record in source_records:
        key = (record["document_id"], record["page_number"])

        if key in source_lookup:
            raise AssertionError(f"Duplicate source page: {key}")

        source_lookup[key] = record["content"]

    # Check chunk IDs.
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids)), \
        "Duplicate chunk IDs detected"

    print("Unique chunk IDs: PASSED")

    # Group chunks by source page.
    grouped_chunks = defaultdict(list)

    for chunk in chunks:
        key = (chunk["document_id"], chunk["page_number"])

        if key not in source_lookup:
            raise AssertionError(f"Unknown source page: {key}")

        grouped_chunks[key].append(chunk)

    print("Source page references: PASSED")

    total_checked = 0
    overlap_lengths = Counter()
    chunk_lengths = []
    pages_with_chunks = 0

    for key, original_text in source_lookup.items():

        page_chunks = grouped_chunks.get(key, [])

        if not original_text or not original_text.strip():
            assert not page_chunks, \
                f"Empty source page unexpectedly has chunks: {key}"
            continue

        assert page_chunks, f"Missing chunks for source page: {key}"

        page_chunks.sort(key=lambda chunk: chunk["char_start"])

        # Verify every chunk.
        for chunk in page_chunks:
            start = chunk["char_start"]
            end = chunk["char_end"]
            content = chunk["content"]

            assert isinstance(start, int) and isinstance(end, int)
            assert 0 <= start < end <= len(original_text)
            assert original_text[start:end] == content
            assert len(content) <= CHUNK_SIZE_LIMIT

            chunk_lengths.append(len(content))
            total_checked += 1

        # Verify complete coverage and overlap.
        assert page_chunks[0]["char_start"] == 0, \
            f"Page does not start at zero: {key}"

        assert page_chunks[-1]["char_end"] == len(original_text), \
            f"Page end not covered: {key}"

        for previous, current in zip(page_chunks, page_chunks[1:]):
            overlap = previous["char_end"] - current["char_start"]

            assert overlap >= 0, f"Gap between chunks: {key}"

            # Every later chunk should start within the previous chunk.
            assert current["char_start"] < previous["char_end"], \
                f"Missing overlap: {key}"

            assert overlap <= EXPECTED_OVERLAP, \
                f"Excessive overlap: {key}"

            overlap_lengths[overlap] += 1

        pages_with_chunks += 1

    assert total_checked == len(chunks), \
        "Some generated chunks were not validated"

    # Summary.
    print("\nVALIDATION RESULTS")
    print("-" * 60)
    print("Unique chunk IDs: PASSED")
    print("Valid source page references: PASSED")
    print("Exact source text matching: PASSED")
    print("Maximum chunk size: PASSED")
    print("Complete page coverage: PASSED")
    print("Overlap boundaries: PASSED")

    print("\nSTATISTICS")
    print("-" * 60)
    print(f"Pages with chunks: {pages_with_chunks}")
    print(f"Chunks validated: {total_checked}")
    print(f"Minimum chunk size: {min(chunk_lengths)}")
    print(f"Maximum chunk size: {max(chunk_lengths)}")
    print(f"Average chunk size: {sum(chunk_lengths) / len(chunk_lengths):.2f}")

    print("\nOverlap distribution:")
    for overlap, count in sorted(overlap_lengths.items()):
        print(f"{overlap} characters: {count} boundaries")

    print("\nFULL DATASET AUDIT PASSED")


if __name__ == "__main__":
    main()
