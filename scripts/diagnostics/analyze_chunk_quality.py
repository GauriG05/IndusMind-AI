
import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[2]
CHUNK_FILE = ROOT / "data/processed/chunks/recursive_text_chunks.jsonl"

chunks_by_page = defaultdict(list)

with CHUNK_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunk = json.loads(line)
            key = (chunk["document_name"], chunk["page_number"])
            chunks_by_page[key].append(chunk)

single_short_pages = []
short_chunks_in_multi_page = []

for key, chunks in chunks_by_page.items():

    chunks.sort(key=lambda c: c["char_start"])

    if len(chunks) == 1 and len(chunks[0]["content"]) < 200:
        single_short_pages.append((key, chunks[0]))

    elif len(chunks) > 1:
        for index, chunk in enumerate(chunks):
            if len(chunk["content"]) < 200:
                short_chunks_in_multi_page.append(
                    (key, index + 1, len(chunks), chunk)
                )

print("\nDETAILED CHUNK QUALITY ANALYSIS")
print("=" * 65)

print(f"Total pages: {len(chunks_by_page)}")
print(f"Short single-chunk pages: {len(single_short_pages)}")
print(f"Short chunks inside multi-chunk pages: {len(short_chunks_in_multi_page)}")

print("\nSHORT CHUNKS INSIDE MULTI-CHUNK PAGES")
print("-" * 65)

for (document, page), index, total, chunk in sorted(
    short_chunks_in_multi_page,
    key=lambda item: len(item[3]["content"])
)[:40]:

    print(f"Document: {document}")
    print(f"Page: {page}")
    print(f"Position: Chunk {index} of {total}")
    print(f"Length: {len(chunk['content'])}")
    print(f"Content: {chunk['content'][:200]!r}")
    print("-" * 65)

print("\nSHORT SINGLE-CHUNK PAGES")
print("-" * 65)

for (document, page), chunk in sorted(
    single_short_pages,
    key=lambda item: len(item[1]["content"])
)[:20]:

    print(f"{document} | Page {page}")
    print(f"Length: {len(chunk['content'])}")
    print(f"Content: {chunk['content'][:150]!r}")
    print("-" * 65)

print("\nPOSITION SUMMARY")

positions = Counter()

for _, index, total, _ in short_chunks_in_multi_page:
    if index == 1:
        positions["First chunk"] += 1
    elif index == total:
        positions["Last chunk"] += 1
    else:
        positions["Middle chunk"] += 1

for position, count in positions.items():
    print(f"{position}: {count}")
