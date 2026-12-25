"""Full-dataset audit for text chunks, table chunks, and unified indexing chunks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TEXT_SOURCE_FILE = ROOT / "data/processed/validated/validated_text.jsonl"
TABLE_SOURCE_FILE = ROOT / "data/processed/validated/validated_tables.jsonl"

TEXT_CHUNK_FILE = ROOT / "data/processed/chunks/recursive_text_chunks.jsonl"
TABLE_CHUNK_FILE = ROOT / "data/processed/chunks/table_chunks.jsonl"
INDEXING_CHUNK_FILE = ROOT / "data/processed/chunks/indexing_chunks.jsonl"

CHUNK_SIZE_LIMIT = 1200
EXPECTED_OVERLAP = 200


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}, line {line_number}: {error}") from error
    return records


def validate_text_chunks() -> list[dict]:
    source_records = load_jsonl(TEXT_SOURCE_FILE)
    chunks = load_jsonl(TEXT_CHUNK_FILE)

    print(f"Source pages: {len(source_records)}")
    print(f"Generated text chunks: {len(chunks)}")

    source_lookup: dict[tuple[str, int], str] = {}
    for record in source_records:
        key = (record["document_id"], record["page_number"])
        if key in source_lookup:
            raise AssertionError(f"Duplicate source page: {key}")
        source_lookup[key] = record["content"]

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate text chunk IDs detected"

    grouped_chunks: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for chunk in chunks:
        key = (chunk["document_id"], chunk["page_number"])
        if key not in source_lookup:
            raise AssertionError(f"Unknown source page: {key}")
        for required_key in (
            "chunk_id",
            "document_id",
            "document_name",
            "category",
            "page_number",
            "content",
            "char_start",
            "char_end",
            "source_file",
            "detected_headings",
            "section_heading",
            "index_eligible",
        ):
            assert required_key in chunk, f"Missing key {required_key} in {chunk.get('chunk_id')}"
        grouped_chunks[key].append(chunk)

    total_checked = 0
    chunk_lengths: list[int] = []
    pages_with_chunks = 0
    with_section_heading = 0
    short_chunks = 0
    boilerplate_flagged = 0
    overlap_lengths: Counter[int] = Counter()

    for key, original_text in source_lookup.items():
        page_chunks = grouped_chunks.get(key, [])
        if not original_text or not original_text.strip():
            assert not page_chunks, f"Empty source page unexpectedly has chunks: {key}"
            continue

        assert page_chunks, f"Missing chunks for source page: {key}"
        page_chunks.sort(key=lambda c: c["char_start"])

        for chunk in page_chunks:
            start = chunk["char_start"]
            end = chunk["char_end"]
            content = chunk["content"]
            assert isinstance(start, int) and isinstance(end, int)
            assert 0 <= start < end <= len(original_text)
            assert original_text[start:end] == content
            assert len(content) <= CHUNK_SIZE_LIMIT
            chunk_lengths.append(len(content))
            if len(content.strip()) < 100:
                short_chunks += 1
            if not chunk["index_eligible"]:
                boilerplate_flagged += 1
            if chunk["section_heading"]:
                with_section_heading += 1
            total_checked += 1

        assert page_chunks[0]["char_start"] == 0, f"Page does not start at zero: {key}"
        assert page_chunks[-1]["char_end"] == len(original_text), f"Page end not covered: {key}"

        for previous, current in zip(page_chunks, page_chunks[1:]):
            overlap = previous["char_end"] - current["char_start"]
            assert overlap >= 0, f"Gap between chunks: {key}"
            assert current["char_start"] < previous["char_end"], f"Missing overlap: {key}"
            assert overlap <= EXPECTED_OVERLAP, f"Excessive overlap: {key}"
            overlap_lengths[overlap] += 1

        pages_with_chunks += 1

    assert total_checked == len(chunks)

    print("\nTEXT CHUNK VALIDATION: PASSED")
    print(f"  Pages covered:             {pages_with_chunks}")
    print(f"  Chunks validated:          {total_checked}")
    print(f"  Min / Max / Avg chars:     {min(chunk_lengths)} / {max(chunk_lengths)} / {sum(chunk_lengths)/len(chunk_lengths):.2f}")
    print(f"  Short chunks (<100 chars): {short_chunks}")
    print(f"  Boilerplate flagged:       {boilerplate_flagged}")
    print(f"  With section_heading:      {with_section_heading} ({with_section_heading*100/total_checked:.1f}%)")
    print(f"  Overlap boundaries:        {sum(overlap_lengths.values())} (200-char={overlap_lengths.get(200, 0)})")
    return chunks


def validate_table_chunks() -> list[dict]:
    if not TABLE_CHUNK_FILE.exists():
        print("\nTABLE CHUNK VALIDATION: SKIPPED (table_chunks.jsonl not found)")
        return []

    source_tables = load_jsonl(TABLE_SOURCE_FILE)
    table_chunks = load_jsonl(TABLE_CHUNK_FILE)

    src_by_id = {t["table_id"]: t for t in source_tables}
    assert len(src_by_id) == len(source_tables), "Duplicate source table_id"

    t_chunk_ids = [c["chunk_id"] for c in table_chunks]
    assert len(t_chunk_ids) == len(set(t_chunk_ids)), "Duplicate table chunk_id detected"

    by_table: dict[str, list[dict]] = defaultdict(list)
    for tc in table_chunks:
        tid = tc["table_id"]
        assert tid in src_by_id, f"Unknown table_id: {tid}"
        assert tc["content_type"] == "table"
        assert tc["content"].strip(), f"Empty table chunk content: {tc['chunk_id']}"
        assert tc["table_headers"], f"Missing table_headers in {tc['chunk_id']}"
        for h in tc["table_headers"]:
            assert h in tc["content"], f"Header {h!r} missing from content of {tc['chunk_id']}"
        assert tc["document_id"] == src_by_id[tid]["document_id"]
        assert tc["page_number"] == src_by_id[tid]["page_number"]
        assert tc["category"] == src_by_id[tid]["category"]
        assert tc["source_file"] == src_by_id[tid]["source_file"]
        by_table[tid].append(tc)

    # Every non-empty validated table must have full contiguous row coverage.
    oversized = 0
    with_heading = 0
    for tid, trec in src_by_id.items():
        expected_rows = len(trec["rows"])
        if expected_rows == 0:
            continue
        parts = sorted(by_table[tid], key=lambda x: x["row_start"])
        assert parts, f"Missing chunks for validated table: {tid}"
        cursor = 0
        for part in parts:
            assert part["row_start"] == cursor, f"Row gap/overlap in {tid}"
            cursor = part["row_end"]
            if part["oversized_single_row"]:
                oversized += 1
            if part["section_heading"]:
                with_heading += 1
        assert cursor == expected_rows, f"Incomplete row coverage in {tid}: {cursor}/{expected_rows}"

    lengths = [len(c["content"]) for c in table_chunks]
    print("\nTABLE CHUNK VALIDATION: PASSED")
    print(f"  Tables covered:            {len(by_table)} / {len(source_tables)}")
    print(f"  Table chunks validated:    {len(table_chunks)}")
    print(f"  Min / Max / Avg chars:     {min(lengths)} / {max(lengths)} / {sum(lengths)/len(lengths):.2f}")
    print(f"  Oversized single rows:     {oversized}")
    print(f"  With section_heading:      {with_heading} ({with_heading*100/len(table_chunks):.1f}%)")
    return table_chunks


def validate_unified_indexing_chunks() -> None:
    if not INDEXING_CHUNK_FILE.exists():
        print("\nUNIFIED INDEXING VALIDATION: SKIPPED (indexing_chunks.jsonl not found)")
        return

    chunks = load_jsonl(INDEXING_CHUNK_FILE)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk_id in indexing_chunks.jsonl"

    by_type = Counter(c.get("content_type") for c in chunks)
    for c in chunks:
        assert c["content"].strip(), f"Empty content in indexing chunk {c['chunk_id']}"
        assert c["index_eligible"] is True, f"Ineligible chunk leaked into indexing file: {c['chunk_id']}"
        for key in ("chunk_id", "document_id", "document_name", "category", "page_number", "source_file", "section_heading", "content_type", "content"):
            assert key in c, f"Missing key {key} in {c['chunk_id']}"

    print("\nUNIFIED INDEXING CHUNKS VALIDATION: PASSED")
    print(f"  Total indexable chunks:    {len(chunks)}")
    print(f"  Unique IDs verified:       {len(set(ids))}")
    print(f"  By content_type:           {dict(by_type)}")


def main() -> None:
    print("\nFULL DATASET CHUNK VALIDATION")
    print("=" * 60)
    validate_text_chunks()
    validate_table_chunks()
    validate_unified_indexing_chunks()
    print("\nFULL DATASET AUDIT PASSED")


if __name__ == "__main__":
    main()
