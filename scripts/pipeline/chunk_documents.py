"""Build metadata-rich, indexing-ready text and table chunks from validated datasets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.chunking import create_table_chunks
from backend.app.chunking import (
    create_chunks,
    is_genuine_section_heading,
    is_toc_like_page,
)

TEXT_INPUT_FILE = ROOT / "data" / "processed" / "validated" / "validated_text.jsonl"
TABLE_INPUT_FILE = ROOT / "data" / "processed" / "validated" / "validated_tables.jsonl"

OUTPUT_DIR = ROOT / "data" / "processed" / "chunks"
REPORT_DIR = ROOT / "data" / "reports"

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_OVERLAP = 200


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
    return records


def process_documents(
    limit: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> dict:
    """Generate validated text chunks, structured table chunks, and unified indexing JSONL."""
    if not TEXT_INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {TEXT_INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    is_full_run = limit is None
    if is_full_run:
        text_output_file = OUTPUT_DIR / "recursive_text_chunks.jsonl"
        table_output_file = OUTPUT_DIR / "table_chunks.jsonl"
        indexing_output_file = OUTPUT_DIR / "indexing_chunks.jsonl"
        report_file = REPORT_DIR / "chunking_summary.json"
    else:
        text_output_file = OUTPUT_DIR / "recursive_text_chunks_sample.jsonl"
        table_output_file = None
        indexing_output_file = None
        report_file = REPORT_DIR / "chunking_sample_summary.json"

    raw_text_records = _load_jsonl(TEXT_INPUT_FILE)
    if limit is not None:
        raw_text_records = raw_text_records[:limit]

    # Sort deterministically by (document_id, page_number) for accurate heading carry-over.
    text_records = sorted(
        raw_text_records,
        key=lambda r: (r["document_id"], int(r["page_number"])),
    )

    page_count = 0
    empty_page_count = 0
    chunk_lengths: list[int] = []
    category_counts: Counter[str] = Counter()
    short_chunk_count = 0
    excluded_text_chunks = 0
    skip_reasons: Counter[str] = Counter()
    heading_sources: Counter[str] = Counter()

    all_text_chunks: list[dict] = []
    page_heading_map: dict[tuple[str, int], tuple[str | None, str | None]] = {}
    active_heading_by_doc: dict[str, str] = {}

    print(f"Text input: {TEXT_INPUT_FILE}")
    print(f"Text output: {text_output_file}")
    print("Starting document chunking...\n")

    for record in text_records:
        doc_id = record["document_id"]
        page_number = int(record["page_number"])
        original_text = record["content"]
        fallback_heading = active_heading_by_doc.get(doc_id)

        chunks = create_chunks(
            record,
            chunk_size=chunk_size,
            overlap=overlap,
            fallback_section_heading=fallback_heading,
        )

        # Verify every generated text chunk against source page offsets and size limit.
        for chunk in chunks:
            start = chunk["char_start"]
            end = chunk["char_end"]
            if original_text[start:end] != chunk["content"]:
                raise ValueError(f"Source offset mismatch in {chunk['chunk_id']}")
            if len(chunk["content"]) > chunk_size:
                raise ValueError(f"Chunk exceeds size limit: {chunk['chunk_id']}")

            all_text_chunks.append(chunk)
            chunk_lengths.append(len(chunk["content"]))
            if chunk["is_short_chunk"]:
                short_chunk_count += 1
            if not chunk["index_eligible"]:
                excluded_text_chunks += 1
                skip_reasons[chunk["skip_reason"] or "unknown"] += 1
            if chunk["section_heading_source"]:
                heading_sources[chunk["section_heading_source"]] += 1
            else:
                heading_sources["none"] += 1

        # Track document-level active section heading (skip TOC pages to avoid pollution).
        page_heading = record.get("section_heading")
        if chunks:
            last_heading = chunks[-1]["section_heading"]
            last_source = chunks[-1]["section_heading_source"]
            page_heading_map[(doc_id, page_number)] = (last_heading, last_source)
            if not is_toc_like_page(original_text) and is_genuine_section_heading(last_heading):
                active_heading_by_doc[doc_id] = last_heading
        else:
            empty_page_count += 1
            if is_genuine_section_heading(page_heading) and not is_toc_like_page(original_text):
                active_heading_by_doc[doc_id] = page_heading
                page_heading_map[(doc_id, page_number)] = (page_heading, "page_heading")
            else:
                page_heading_map[(doc_id, page_number)] = (fallback_heading, "inherited_from_previous_page" if fallback_heading else None)

        page_count += 1
        category_counts[record.get("category", "unknown")] += len(chunks)

    with text_output_file.open("w", encoding="utf-8") as dest:
        for chunk in all_text_chunks:
            dest.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    average_chunk_size = (
        round(sum(chunk_lengths) / len(chunk_lengths), 2) if chunk_lengths else 0
    )

    summary: dict = {
        "input_file": str(TEXT_INPUT_FILE.relative_to(ROOT)),
        "output_file": str(text_output_file.relative_to(ROOT)),
        "pages_processed": page_count,
        "chunks_created": len(all_text_chunks),
        "empty_pages": empty_page_count,
        "chunk_size_limit": chunk_size,
        "overlap": overlap,
        "minimum_chunk_size": min(chunk_lengths, default=0),
        "maximum_chunk_size": max(chunk_lengths, default=0),
        "average_chunk_size": average_chunk_size,
        "short_chunks_under_100_chars": short_chunk_count,
        "text_chunks_index_eligible": len(all_text_chunks) - excluded_text_chunks,
        "text_chunks_flagged_boilerplate": excluded_text_chunks,
        "boilerplate_skip_reasons": dict(skip_reasons),
        "text_chunks_with_section_heading": sum(
            1 for c in all_text_chunks if c["section_heading"]
        ),
        "text_heading_sources": dict(heading_sources),
        "chunks_by_category": dict(sorted(category_counts.items())),
        "source_offsets_validated": True,
    }

    if is_full_run and TABLE_INPUT_FILE.exists():
        table_records = _load_jsonl(TABLE_INPUT_FILE)
        all_table_chunks: list[dict] = []
        table_lengths: list[int] = []
        table_category_counts: Counter[str] = Counter()
        oversized_single_rows = 0

        for trec in table_records:
            key = (trec["document_id"], int(trec["page_number"]))
            sec_heading, sec_source = page_heading_map.get(key, (None, None))
            t_chunks = create_table_chunks(
                trec,
                chunk_size=chunk_size,
                section_heading=sec_heading,
                section_heading_source=sec_source,
            )
            for tc in t_chunks:
                all_table_chunks.append(tc)
                table_lengths.append(len(tc["content"]))
                table_category_counts[tc["category"]] += 1
                if tc["oversized_single_row"]:
                    oversized_single_rows += 1

        assert table_output_file is not None and indexing_output_file is not None
        with table_output_file.open("w", encoding="utf-8") as dest:
            for tc in all_table_chunks:
                dest.write(json.dumps(tc, ensure_ascii=False) + "\n")

        indexing_chunks = [c for c in all_text_chunks if c["index_eligible"]] + all_table_chunks
        # Verify global ID uniqueness before writing unified indexing dataset.
        ids = [c["chunk_id"] for c in indexing_chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk_id detected across unified indexing chunks!")

        with indexing_output_file.open("w", encoding="utf-8") as dest:
            for ch in indexing_chunks:
                dest.write(json.dumps(ch, ensure_ascii=False) + "\n")

        summary["tables"] = {
            "input_file": str(TABLE_INPUT_FILE.relative_to(ROOT)),
            "output_file": str(table_output_file.relative_to(ROOT)),
            "tables_processed": len(table_records),
            "table_chunks_created": len(all_table_chunks),
            "minimum_chunk_size": min(table_lengths, default=0),
            "maximum_chunk_size": max(table_lengths, default=0),
            "average_chunk_size": (
                round(sum(table_lengths) / len(table_lengths), 2) if table_lengths else 0
            ),
            "oversized_single_rows": oversized_single_rows,
            "table_chunks_with_section_heading": sum(
                1 for tc in all_table_chunks if tc["section_heading"]
            ),
            "chunks_by_category": dict(sorted(table_category_counts.items())),
        }
        summary["unified_indexing"] = {
            "output_file": str(indexing_output_file.relative_to(ROOT)),
            "total_indexable_chunks": len(indexing_chunks),
            "text_chunks": len(all_text_chunks) - excluded_text_chunks,
            "table_chunks": len(all_table_chunks),
            "unique_chunk_ids_verified": True,
        }

    with report_file.open("w", encoding="utf-8") as report:
        json.dump(summary, report, indent=4, ensure_ascii=False)

    print("Chunking completed successfully.")
    print(f"Pages processed:           {page_count}")
    print(f"Text chunks created:       {len(all_text_chunks)}")
    print(f"Short chunks (<100 chars): {short_chunk_count}")
    print(f"Boilerplate flagged:       {excluded_text_chunks}")
    print(f"Text w/ section_heading:   {summary['text_chunks_with_section_heading']}")
    print(f"Average text chunk size:   {average_chunk_size}")
    if "tables" in summary:
        print(f"Table chunks created:      {summary['tables']['table_chunks_created']} (from {summary['tables']['tables_processed']} tables)")
        print(f"Unified indexing chunks:   {summary['unified_indexing']['total_indexable_chunks']}")
    print(f"Report saved: {report_file}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create metadata-rich recursive text chunks and structured table chunks."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of page records to process. Default: 5.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all validated text and table records.",
    )
    args = parser.parse_args()

    if args.limit <= 0 and not args.all:
        parser.error("--limit must be greater than zero.")

    process_documents(limit=None if args.all else args.limit)
