
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Allow imports from the backend package
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.chunking.text_chunker import create_chunks


INPUT_FILE = (
    ROOT / "data" / "processed" / "validated"
    / "validated_text.jsonl"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "chunks"
REPORT_DIR = ROOT / "data" / "reports"


def process_documents(limit=None):
    """Read validated pages and write metadata-rich text chunks."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if limit is None:
        output_file = OUTPUT_DIR / "recursive_text_chunks.jsonl"
        report_file = REPORT_DIR / "chunking_summary.json"
    else:
        output_file = OUTPUT_DIR / "recursive_text_chunks_sample.jsonl"
        report_file = REPORT_DIR / "chunking_sample_summary.json"

    page_count = 0
    chunk_count = 0
    empty_page_count = 0
    chunk_lengths = []
    category_counts = Counter()

    print(f"Input:  {INPUT_FILE}")
    print(f"Output: {output_file}")
    print("Starting document chunking...\n")

    with INPUT_FILE.open("r", encoding="utf-8") as source, \
            output_file.open("w", encoding="utf-8") as destination:

        for line_number, line in enumerate(source, start=1):

            if limit is not None and page_count >= limit:
                break

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                chunks = create_chunks(
                    record,
                    chunk_size=1200,
                    overlap=200
                )

                original_text = record["content"]

                # Verify every generated chunk against its source.
                for chunk in chunks:
                    start = chunk["char_start"]
                    end = chunk["char_end"]

                    if original_text[start:end] != chunk["content"]:
                        raise ValueError(
                            f"Source offset mismatch in {chunk['chunk_id']}"
                        )

                    if len(chunk["content"]) > 1200:
                        raise ValueError(
                            f"Chunk exceeds size limit: {chunk['chunk_id']}"
                        )

                    destination.write(
                        json.dumps(chunk, ensure_ascii=False) + "\n"
                    )

                    chunk_lengths.append(len(chunk["content"]))

                page_count += 1
                chunk_count += len(chunks)

                if not chunks:
                    empty_page_count += 1

                category_counts[record.get("category", "unknown")] += len(chunks)

            except Exception as error:
                raise RuntimeError(
                    f"Error processing input line {line_number}: {error}"
                ) from error

    average_chunk_size = (
        round(sum(chunk_lengths) / len(chunk_lengths), 2)
        if chunk_lengths else 0
    )

    summary = {
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "output_file": str(output_file.relative_to(ROOT)),
        "pages_processed": page_count,
        "chunks_created": chunk_count,
        "empty_pages": empty_page_count,
        "chunk_size_limit": 1200,
        "overlap": 200,
        "minimum_chunk_size": min(chunk_lengths, default=0),
        "maximum_chunk_size": max(chunk_lengths, default=0),
        "average_chunk_size": average_chunk_size,
        "chunks_by_category": dict(category_counts),
        "source_offsets_validated": True
    }

    with report_file.open("w", encoding="utf-8") as report:
        json.dump(summary, report, indent=4, ensure_ascii=False)

    print("\nChunking completed successfully.")
    print(f"Pages processed: {page_count}")
    print(f"Chunks created:  {chunk_count}")
    print(f"Empty pages:     {empty_page_count}")
    print(f"Average size:    {average_chunk_size}")
    print(f"Maximum size:    {summary['maximum_chunk_size']}")
    print(f"\nOutput saved: {output_file}")
    print(f"Report saved: {report_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create recursive chunks from validated industrial documents."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of page records to process. Default: 5."
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all validated page records."
    )

    args = parser.parse_args()

    if args.limit <= 0 and not args.all:
        parser.error("--limit must be greater than zero.")

    process_documents(
        limit=None if args.all else args.limit
    )
