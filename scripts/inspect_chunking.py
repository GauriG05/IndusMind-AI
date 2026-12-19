
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.chunking.text_chunker import create_chunks

INPUT_FILE = ROOT / "data/processed/validated/validated_text.jsonl"

parser = argparse.ArgumentParser()
parser.add_argument("--document", required=True)
parser.add_argument("--page", type=int, required=True)
args = parser.parse_args()

record = None

with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        current = json.loads(line)

        if (
            current["document_name"] == args.document
            and current["page_number"] == args.page
        ):
            record = current
            break

if record is None:
    raise ValueError("Target page not found")

original_text = record["content"]

chunks = create_chunks(record, chunk_size=1200, overlap=200)

print("\nREAL INDUSTRIAL PAGE CHUNKING")
print("=" * 60)
print(f"Document: {record['document_name']}")
print(f"Page: {record['page_number']}")
print(f"Original characters: {len(original_text)}")
print(f"Chunks created: {len(chunks)}")

print("\nCHUNK DETAILS")
print("-" * 60)

for index, chunk in enumerate(chunks, start=1):
    start = chunk["char_start"]
    end = chunk["char_end"]
    content = chunk["content"]

    assert original_text[start:end] == content
    assert len(content) <= 1200

    print(
        f"Chunk {index}: Start={start}, "
        f"End={end}, Length={len(content)}"
    )
    print(f"Preview: {content[:150]!r}")
    print("-" * 60)

assert chunks[0]["char_start"] == 0
assert chunks[-1]["char_end"] == len(original_text)

for previous, current in zip(chunks, chunks[1:]):
    overlap_length = previous["char_end"] - current["char_start"]
    assert overlap_length >= 0
    assert overlap_length <= 200

print("\nVALIDATION RESULTS")
print("Source matching: PASSED")
print("Maximum chunk size: PASSED")
print("Source coverage: PASSED")
print("Overlap boundaries: PASSED")
