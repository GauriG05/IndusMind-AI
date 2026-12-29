"""Build metadata-rich, indexing-ready text and table chunks from validated datasets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.chunking import (
    create_chunks,
    create_table_chunks,
    is_genuine_section_heading,
    is_toc_like_page,
)

TEXT_INPUT_FILE = ROOT / "data" / "processed" / "validated" / "validated_text.jsonl"
TABLE_INPUT_FILE = ROOT / "data" / "processed" / "validated" / "validated_tables.jsonl"

OUTPUT_DIR = ROOT / "data" / "processed" / "chunks"
REPORT_DIR = ROOT / "data" / "reports"

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_OVERLAP = 200


def load_jsonl(path: Path) -> list[dict]:
    """Read non-empty JSONL lines from disk into a list of dicts."""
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


def build_text_chunks(
    text_records: list[dict],
    chunk_size: int,
    overlap: int,
) -> tuple[list[dict], dict[tuple[str, int], tuple[str | None, str | None]], dict]:
    """Chunk validated pages with per-document section-heading carry-over."""
    # Sort by (document_id, page_number) so heading carry-over follows reading order.
    sorted_records = sorted(
        text_records,
        key=lambda r: (r["document_id"], int(r["page_number"])),
    )

    all_text_chunks: list[dict] = []
    page_heading_map: dict[tuple[str, int], tuple[str | None, str | None]] = {}
    active_heading_by_doc: dict[str, str] = {}
    chunk_lengths: list[int] = []
    category_counts: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()
    heading_sources: Counter[str] = Counter()
    empty_page_count = 0
    short_chunk_count = 0
    excluded_text_chunks = 0

    for record in sorted_records:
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

        # Verify every generated text chunk against source offsets and size limit.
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
            heading_sources[chunk["section_heading_source"] or "none"] += 1

        # Update active section heading (skip TOC pages so TOC lines do not leak forward).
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
                src = "inherited_from_previous_page" if fallback_heading else None
                page_heading_map[(doc_id, page_number)] = (fallback_heading, src)

        category_counts[record.get("category", "unknown")] += len(chunks)

    stats = {
        "pages_processed": len(sorted_records),
        "chunks_created": len(all_text_chunks),
        "empty_pages": empty_page_count,
        "minimum_chunk_size": min(chunk_lengths, default=0),
        "maximum_chunk_size": max(chunk_lengths, default=0),
        "average_chunk_size": round(sum(chunk_lengths) / len(chunk_lengths), 2) if chunk_lengths else 0,
        "short_chunks_under_100_chars": short_chunk_count,
        "text_chunks_index_eligible": len(all_text_chunks) - excluded_text_chunks,
        "text_chunks_flagged_boilerplate": excluded_text_chunks,
        "boilerplate_skip_reasons": dict(skip_reasons),
        "text_chunks_with_section_heading": sum(1 for c in all_text_chunks if c["section_heading"]),
        "text_heading_sources": dict(heading_sources),
        "chunks_by_category": dict(sorted(category_counts.items())),
    }
    return all_text_chunks, page_heading_map, stats


_CODE_LEGEND_LINE_RE = re.compile(r"^([A-Z])\.\s+(.+)$")
_FOOTNOTE_LINE_RE = re.compile(r"^\d+\)\s+.+$")
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
# Minimum table-token overlap fraction for flagging a chunk as a flattened table duplicate.
_DUPLICATE_TABLE_OVERLAP_THRESHOLD = 0.85


def _extract_code_legend_from_text(text: str) -> dict[str, str]:
    """Extract single-letter fault/column code legends like 'H. Vibrations and noise'."""
    legend: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = _CODE_LEGEND_LINE_RE.match(line)
        if match:
            legend[match.group(1)] = match.group(2).strip().rstrip(".")
    # Require at least 4 sequential/distinct single-letter entries to avoid false positives.
    return legend if len(legend) >= 4 else {}


def _format_matching_table_legend(
    headers: list[str],
    legend: dict[str, str],
) -> str | None:
    """Format a compact legend line for headers whose single-letter codes appear in legend."""
    code_headers = [h.strip() for h in headers if len(h.strip()) == 1 and h.strip() in legend]
    if len(code_headers) < 4:
        return None
    pairs = [f"{code}={legend[code]}" for code in code_headers]
    return "Legend: " + "; ".join(pairs) + "."


def _table_body_tokens(table_chunks: list[dict]) -> set[str]:
    """Collect content tokens from structured Markdown table chunks on a page."""
    tokens: set[str] = set()
    for tc in table_chunks:
        body = tc.get("content", "")
        if body.startswith("Document: ") and "\n\n" in body:
            body = body.split("\n\n", 1)[1]
        tokens.update(_TOKEN_RE.findall(body.lower()))
    return tokens


def suppress_duplicate_flattened_table_chunks(
    text_chunks: list[dict],
    table_chunks: list[dict],
) -> int:
    """Flag text chunks that purely duplicate structured table chunks on the same page.

    Preserves any text chunk containing safety banners (WARNING/DANGER/CAUTION),
    explicit code legends (>=4 entries like 'A. ...'), or meaningful non-table prose.
    """
    tables_by_page: dict[tuple[str, int], list[dict]] = {}
    for tc in table_chunks:
        key = (tc["document_id"], int(tc["page_number"]))
        tables_by_page.setdefault(key, []).append(tc)

    suppressed_count = 0
    for chunk in text_chunks:
        if not chunk.get("index_eligible", True):
            continue
        key = (chunk["document_id"], int(chunk["page_number"]))
        page_tables = tables_by_page.get(key)
        if not page_tables:
            continue

        content = chunk.get("content", "")
        upper = content.upper()
        # Never suppress chunks containing safety warnings or fault-code legends.
        if any(banner in upper for banner in ("WARNING", "DANGER", "CAUTION")):
            continue
        if len(_extract_code_legend_from_text(content)) >= 4:
            continue

        body_lines = [
            ln for ln in content.splitlines()
            if not _FOOTNOTE_LINE_RE.match(ln.strip())
        ]
        footnote_lines = [
            ln.strip() for ln in content.splitlines()
            if _FOOTNOTE_LINE_RE.match(ln.strip())
        ]
        chunk_tokens = set(_TOKEN_RE.findall("\n".join(body_lines).lower()))
        if len(chunk_tokens) < 6:
            continue

        table_tokens = _table_body_tokens(page_tables)
        overlap = len(chunk_tokens & table_tokens) / len(chunk_tokens)
        if overlap >= _DUPLICATE_TABLE_OVERLAP_THRESHOLD:
            # Preserve any footnote lines on the page's table chunks before suppressing.
            for fn_line in footnote_lines:
                for tc in page_tables:
                    if fn_line not in tc.get("content", ""):
                        tc["content"] = tc["content"].rstrip() + f"\n\nFootnote {fn_line}"
                        tc["char_count"] = len(tc["content"])
            chunk["index_eligible"] = False
            chunk["skip_reason"] = "duplicate_flattened_table"
            suppressed_count += 1

    return suppressed_count


def build_table_chunks(
    table_records: list[dict],
    page_heading_map: dict[tuple[str, int], tuple[str | None, str | None]],
    chunk_size: int,
    text_records: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Convert validated tables into header-repeating Markdown chunks with legend carry-over."""
    # Collect per-document single-letter code legends from text pages in reading order.
    legends_by_doc: dict[str, list[tuple[int, dict[str, str]]]] = {}
    if text_records:
        for rec in sorted(text_records, key=lambda r: (r["document_id"], int(r["page_number"]))):
            legend = _extract_code_legend_from_text(rec.get("content", ""))
            if legend:
                legends_by_doc.setdefault(rec["document_id"], []).append(
                    (int(rec["page_number"]), legend)
                )

    all_table_chunks: list[dict] = []
    table_lengths: list[int] = []
    table_category_counts: Counter[str] = Counter()
    oversized_single_rows = 0

    for trec in table_records:
        doc_id = trec["document_id"]
        page_num = int(trec["page_number"])
        key = (doc_id, page_num)
        sec_heading, sec_source = page_heading_map.get(key, (None, None))

        # Find the most recent legend defined on or before this page for this document.
        legend_line: str | None = None
        for legend_page, legend_map in reversed(legends_by_doc.get(doc_id, [])):
            if legend_page <= page_num:
                matched = _format_matching_table_legend(
                    list(trec.get("headers") or []),
                    legend_map,
                )
                if matched:
                    legend_line = matched
                    break

        for tc in create_table_chunks(
            trec,
            chunk_size=chunk_size,
            section_heading=sec_heading,
            section_heading_source=sec_source,
        ):
            if legend_line and "\n\n" in tc["content"]:
                header_part, body_part = tc["content"].split("\n\n", 1)
                tc["content"] = f"{header_part}\n\n{legend_line}\n\n{body_part}"
                tc["char_count"] = len(tc["content"])
                tc["table_legend"] = legend_line
            all_table_chunks.append(tc)
            table_lengths.append(len(tc["content"]))
            table_category_counts[tc["category"]] += 1
            if tc["oversized_single_row"]:
                oversized_single_rows += 1

    stats = {
        "tables_processed": len(table_records),
        "table_chunks_created": len(all_table_chunks),
        "minimum_chunk_size": min(table_lengths, default=0),
        "maximum_chunk_size": max(table_lengths, default=0),
        "average_chunk_size": round(sum(table_lengths) / len(table_lengths), 2) if table_lengths else 0,
        "oversized_single_rows": oversized_single_rows,
        "table_chunks_with_section_heading": sum(1 for tc in all_table_chunks if tc["section_heading"]),
        "chunks_by_category": dict(sorted(table_category_counts.items())),
    }
    return all_table_chunks, stats


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as dest:
        for rec in records:
            dest.write(json.dumps(rec, ensure_ascii=False) + "\n")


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

    raw_text_records = load_jsonl(TEXT_INPUT_FILE)
    if limit is not None:
        raw_text_records = raw_text_records[:limit]

    print(f"Text input: {TEXT_INPUT_FILE}")
    print(f"Text output: {text_output_file}")
    print("Starting document chunking...\n")

    all_text_chunks, page_heading_map, text_stats = build_text_chunks(
        raw_text_records,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    _write_jsonl(text_output_file, all_text_chunks)

    summary: dict = {
        "input_file": str(TEXT_INPUT_FILE.relative_to(ROOT)),
        "output_file": str(text_output_file.relative_to(ROOT)),
        **text_stats,
        "chunk_size_limit": chunk_size,
        "overlap": overlap,
        "source_offsets_validated": True,
    }

    if is_full_run and TABLE_INPUT_FILE.exists():
        table_records = load_jsonl(TABLE_INPUT_FILE)
        all_table_chunks, table_stats = build_table_chunks(
            table_records,
            page_heading_map=page_heading_map,
            chunk_size=chunk_size,
            text_records=raw_text_records,
        )
        suppressed_duplicates = suppress_duplicate_flattened_table_chunks(
            all_text_chunks,
            all_table_chunks,
        )
        _write_jsonl(text_output_file, all_text_chunks)
        assert table_output_file is not None and indexing_output_file is not None
        _write_jsonl(table_output_file, all_table_chunks)

        indexing_chunks = [c for c in all_text_chunks if c["index_eligible"]] + all_table_chunks
        ids = [c["chunk_id"] for c in indexing_chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk_id detected across unified indexing chunks!")
        _write_jsonl(indexing_output_file, indexing_chunks)

        summary["tables"] = {
            "input_file": str(TABLE_INPUT_FILE.relative_to(ROOT)),
            "output_file": str(table_output_file.relative_to(ROOT)),
            "duplicate_flattened_text_chunks_suppressed": suppressed_duplicates,
            **table_stats,
        }
        summary["unified_indexing"] = {
            "output_file": str(indexing_output_file.relative_to(ROOT)),
            "total_indexable_chunks": len(indexing_chunks),
            "text_chunks": sum(1 for c in all_text_chunks if c["index_eligible"]),
            "table_chunks": len(all_table_chunks),
            "unique_chunk_ids_verified": True,
        }

    with report_file.open("w", encoding="utf-8") as report:
        json.dump(summary, report, indent=4, ensure_ascii=False)

    print("Chunking completed successfully.")
    print(f"Pages processed:           {text_stats['pages_processed']}")
    print(f"Text chunks created:       {text_stats['chunks_created']}")
    print(f"Short chunks (<100 chars): {text_stats['short_chunks_under_100_chars']}")
    print(f"Boilerplate flagged:       {text_stats['text_chunks_flagged_boilerplate']}")
    print(f"Text w/ section_heading:   {text_stats['text_chunks_with_section_heading']}")
    print(f"Average text chunk size:   {text_stats['average_chunk_size']}")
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
