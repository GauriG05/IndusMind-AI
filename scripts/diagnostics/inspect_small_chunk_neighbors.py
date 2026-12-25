
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "data/processed/chunks/recursive_text_chunks.jsonl"

pages = defaultdict(list)

# Load chunks and group them by document and page
with FILE.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunk = json.loads(line)

            key = (
                chunk["document_name"],
                chunk["page_number"]
            )

            pages[key].append(chunk)


checked = 0
contained_count = 0
not_contained_count = 0

print("\nSMALL FIRST CHUNK OVERLAP ANALYSIS")
print("=" * 70)

for key, chunks in pages.items():

    # Sort chunks by their source character positions
    chunks.sort(key=lambda c: c["char_start"])

    # Need at least two chunks for comparison
    if len(chunks) < 2:
        continue

    first = chunks[0]
    second = chunks[1]

    first_length = len(first["content"])
    second_length = len(second["content"])

    # Inspect only short first chunks
    if first_length >= 200:
        continue

    combined_length = (
        second["char_end"] - first["char_start"]
    )

    # Check whether the second chunk completely contains the first
    is_contained = (
        second["char_start"] <= first["char_start"]
        and second["char_end"] >= first["char_end"]
    )

    if is_contained:
        contained_count += 1
    else:
        not_contained_count += 1

    print(f"\nDocument: {key[0]}")
    print(f"Page: {key[1]}")

    print(f"First chunk length: {first_length}")
    print(f"Second chunk length: {second_length}")

    print(
        f"Combined source range: {combined_length}"
    )

    print(
        f"Can fit within 1200: {combined_length <= 1200}"
    )

    print(
        f"First start: {first['char_start']}"
    )

    print(
        f"First end: {first['char_end']}"
    )

    print(
        f"Second start: {second['char_start']}"
    )

    print(
        f"Second end: {second['char_end']}"
    )

    print(
        f"First chunk fully contained in second: {is_contained}"
    )

    print(
        f"First content: {first['content'][:120]!r}"
    )

    print(
        f"Second preview: {second['content'][:120]!r}"
    )

    checked += 1

    # Inspect first 15 matching pages
    if checked == 15:
        break


print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"Pages inspected: {checked}")
print(f"First chunks fully contained: {contained_count}")
print(f"First chunks not fully contained: {not_contained_count}")

if checked == 0:
    print("No short first chunks found.")
