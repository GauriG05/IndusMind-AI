"""Page-wise recursive text chunking and structured Markdown table chunking."""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Recursive Text Chunking & Heading Metadata
# ---------------------------------------------------------------------------

SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    " ",
    ""
]

NON_SECTION_HEADINGS = frozenset(
    {
        "WARNING",
        "DANGER",
        "CAUTION",
        "NOTICE",
        "IMPORTANT",
        "SAFETY",
        "NOTE",
        "NOTES",
    }
)

_PAGE_STAMP_RE = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:\|\s*p\s*a\s*g\s*e|(?:of|/)\s*\d+)?\s*$",
    re.IGNORECASE,
)
_GENERIC_DIVIDER_RE = re.compile(
    r"^(?:\d+\s*\|\s*p\s*a\s*g\s*e\s*)?(?:notes?|appendices|appendix)\s*$",
    re.IGNORECASE,
)
_TOC_DOT_LEADER_RE = re.compile(r"(?:\.\s*){4,}")


def is_genuine_section_heading(heading: str | None) -> bool:
    """Return True if a detected heading looks like a real section title (not a warning banner)."""
    if not heading:
        return False
    cleaned = heading.strip()
    if len(cleaned) < 3:
        return False
    upper = cleaned.upper().rstrip(":!")
    if upper in NON_SECTION_HEADINGS or upper.startswith("HAZARD OF "):
        return False
    return True


def is_toc_like_page(content: str) -> bool:
    """Detect table-of-contents pages so TOC lines do not pollute inherited section headings."""
    if not content:
        return False
    return len(_TOC_DOT_LEADER_RE.findall(content)) >= 4


def _resolve_chunk_section_heading(
    content: str,
    char_end: int,
    detected_headings: list[str],
    page_section_heading: str | None,
    fallback_section_heading: str | None,
) -> tuple[str | None, str | None]:
    """Choose the most accurate section heading covering a chunk ending at char_end."""
    # Prefer the last genuine detected heading located at or before char_end on this page.
    prefix = content[:char_end]
    best_heading: str | None = None
    best_pos = -1
    search_cursor = 0
    for heading in detected_headings:
        if not is_genuine_section_heading(heading):
            continue
        pos = prefix.find(heading.strip(), search_cursor)
        if pos == -1:
            pos = prefix.find(heading.strip())
        if pos != -1 and pos >= best_pos:
            best_pos = pos
            best_heading = heading.strip()
            search_cursor = pos + len(heading.strip())

    if best_heading:
        return best_heading, "chunk_or_preceding_heading"
    if is_genuine_section_heading(page_section_heading):
        return page_section_heading.strip(), "page_heading"
    if is_genuine_section_heading(fallback_section_heading):
        return fallback_section_heading.strip(), "inherited_from_previous_page"
    return None, None


def classify_chunk_indexability(text: str) -> tuple[bool, str | None]:
    """Conservatively flag only provably non-substantive boilerplate fragments.

    Never drops technical specifications, part numbers, units, warnings, or prose.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False, "empty_or_whitespace"
    if not any(ch.isalnum() for ch in stripped):
        return False, "no_alphanumeric_content"
    normalized_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if all(_PAGE_STAMP_RE.match(ln) for ln in normalized_lines):
        return False, "page_number_label_only"
    collapsed = " ".join(normalized_lines)
    if _GENERIC_DIVIDER_RE.match(collapsed):
        return False, "generic_divider_label_only"
    return True, None


def merge_tiny_chunks_within_final_budget(
    text: str,
    chunks: list[tuple[str, int, int]],
    chunk_size: int,
    overlap: int,
    min_size: int = 200,
) -> list[tuple[str, int, int]]:
    """Second-pass merge using the full final chunk_size budget (including overlap).

    Eliminates tiny isolated heading/lead-in chunks inside multi-chunk pages
    without ever exceeding chunk_size after overlap is applied.
    """
    merged = list(chunks)
    index = 0

    while index < len(merged):
        chunk_text, start, end = merged[index]
        if len(chunk_text) >= min_size or len(merged) == 1:
            index += 1
            continue

        # Prefer merging short leading/interior chunks into the following chunk.
        if index + 1 < len(merged):
            _, next_start, next_end = merged[index + 1]
            if end == next_start:
                final_start = max(0, start - overlap) if index > 0 else start
                if next_end - final_start <= chunk_size:
                    merged[index] = (text[start:next_end], start, next_end)
                    merged.pop(index + 1)
                    continue

        # Otherwise try merging into the preceding chunk.
        if index > 0:
            _, prev_start, prev_end = merged[index - 1]
            if prev_end == start:
                final_prev_start = max(0, prev_start - overlap) if (index - 1) > 0 else prev_start
                if end - final_prev_start <= chunk_size:
                    merged[index - 1] = (text[prev_start:end], prev_start, end)
                    merged.pop(index)
                    index = max(0, index - 1)
                    continue

        index += 1

    return merged


def _find_first_separator_index(text: str, separators: list[str]) -> int | None:
    """Return the index of the highest-priority non-empty separator found in text."""
    for index, separator in enumerate(separators):
        if separator and separator in text:
            return index
    return None


def recursive_split_with_offsets(
    text: str,
    chunk_size: int,
    separators: list[str],
    start_offset: int = 0
) -> list[tuple[str, int, int]]:
    """
    Recursively split text while preserving exact source positions.

    Returns:
        List of (chunk_text, char_start, char_end).
        char_end is exclusive.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if not text:
        return []

    if len(text) <= chunk_size:
        return [(text, start_offset, start_offset + len(text))]

    separator_index = _find_first_separator_index(text, separators)

    # Character-level fallback.
    if separator_index is None:
        return [
            (
                text[i:i + chunk_size],
                start_offset + i,
                start_offset + min(i + chunk_size, len(text))
            )
            for i in range(0, len(text), chunk_size)
        ]

    separator = separators[separator_index]
    remaining_separators = separators[separator_index + 1:]

    parts = text.split(separator)

    segments = []
    cursor = 0

    for index, part in enumerate(parts):
        if index < len(parts) - 1:
            segment = part + separator
        else:
            segment = part

        if segment:
            segments.append((segment, cursor, cursor + len(segment)))

        cursor += len(segment)

    chunks = []
    current_text = ""
    current_start = None
    current_end = None

    for segment, local_start, local_end in segments:

        if len(segment) > chunk_size:

            if current_text:
                chunks.append((
                    current_text,
                    start_offset + current_start,
                    start_offset + current_end
                ))

                current_text = ""
                current_start = None
                current_end = None

            smaller_chunks = recursive_split_with_offsets(
                segment,
                chunk_size,
                remaining_separators,
                start_offset + local_start
            )

            chunks.extend(smaller_chunks)
            continue

        candidate = current_text + segment

        if len(candidate) <= chunk_size:
            if current_start is None:
                current_start = local_start

            current_text = candidate
            current_end = local_end

        else:
            if current_text:
                chunks.append((
                    current_text,
                    start_offset + current_start,
                    start_offset + current_end
                ))

            current_text = segment
            current_start = local_start
            current_end = local_end

    if current_text:
        chunks.append((
            current_text,
            start_offset + current_start,
            start_offset + current_end
        ))

    return chunks


def merge_small_chunks(
    text: str,
    chunks: list[tuple[str, int, int]],
    max_size: int,
    min_size: int = 200
) -> list[tuple[str, int, int]]:
    """
    Merge small raw chunks with adjacent chunks when possible.
    Preserve exact source offsets and source text.
    """

    chunks = chunks.copy()
    index = 0

    while index < len(chunks):

        chunk_text, start, end = chunks[index]

        if len(chunk_text) >= min_size or len(chunks) == 1:
            index += 1
            continue

        # Try merging with previous chunk.
        if index > 0:
            prev_text, prev_start, prev_end = chunks[index - 1]

            if prev_end == start and end - prev_start <= max_size:
                chunks[index - 1] = (
                    text[prev_start:end],
                    prev_start,
                    end
                )

                chunks.pop(index)
                index = max(0, index - 1)
                continue

        # Try merging with next chunk.
        if index + 1 < len(chunks):
            next_text, next_start, next_end = chunks[index + 1]

            if end == next_start and next_end - start <= max_size:
                chunks[index] = (
                    text[start:next_end],
                    start,
                    next_end
                )

                chunks.pop(index + 1)
                continue

        index += 1

    return chunks


def add_overlap_with_offsets(
    text: str,
    chunks: list[tuple[str, int, int]],
    overlap: int,
    chunk_size: int
) -> list[tuple[str, int, int]]:
    """
    Add overlap by extending source ranges backwards.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    result = []
    previous_end = None

    for index, (chunk_text, start, end) in enumerate(chunks):

        if start < 0 or end > len(text) or start >= end:
            raise ValueError("Invalid source offsets")

        if text[start:end] != chunk_text:
            raise ValueError("Chunk does not match source text")

        if previous_end is not None and start != previous_end:
            raise ValueError("Source chunks are not contiguous")

        previous_end = end

        if index == 0 or overlap == 0:
            new_start = start
        else:
            new_start = max(0, start - overlap)

        new_text = text[new_start:end]

        if len(new_text) > chunk_size:
            raise ValueError("Final chunk exceeds configured chunk size")

        result.append((new_text, new_start, end))

    return result


def split_text_with_offsets(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[tuple[str, int, int]]:
    """
    Split text and return chunks with original source offsets.

    Maximum final chunk size includes overlap.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text or not text.strip():
        return []

    source_chunk_size = chunk_size - overlap

    raw_chunks = recursive_split_with_offsets(
        text,
        source_chunk_size,
        SEPARATORS
    )

    # Merge unnecessarily small raw chunks where possible.
    raw_chunks = merge_small_chunks(
        text,
        raw_chunks,
        max_size=source_chunk_size,
        min_size=200
    )

    # Second pass: absorb remaining tiny fragments using the full final chunk_size budget.
    raw_chunks = merge_tiny_chunks_within_final_budget(
        text,
        raw_chunks,
        chunk_size=chunk_size,
        overlap=overlap,
        min_size=200,
    )

    return add_overlap_with_offsets(
        text,
        raw_chunks,
        overlap,
        chunk_size
    )


def split_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[str]:
    """
    Backward-compatible function returning only chunk text.
    """

    chunks = split_text_with_offsets(text, chunk_size, overlap)

    return [chunk_text for chunk_text, _, _ in chunks]


def recursive_split(
    text: str,
    chunk_size: int,
    separators: list[str]
) -> list[str]:
    """
    Backward-compatible function without overlap.
    """

    chunks = recursive_split_with_offsets(
        text,
        chunk_size,
        separators
    )

    return [chunk_text for chunk_text, _, _ in chunks]


def add_overlap(
    chunks: list[str],
    overlap: int,
    chunk_size: int = 1200
) -> list[str]:
    """
    Backward-compatible string-only overlap function.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    if not chunks:
        return []

    if overlap == 0:
        return chunks.copy()

    result = [chunks[0]]

    for chunk in chunks[1:]:

        available_space = chunk_size - len(chunk)
        overlap_length = min(overlap, available_space)

        overlap_text = (
            result[-1][-overlap_length:]
            if overlap_length > 0
            else ""
        )

        result.append(overlap_text + chunk)

    return result


def create_chunks(
    record: dict,
    chunk_size: int = 1200,
    overlap: int = 200,
    fallback_section_heading: str | None = None,
) -> list[dict]:
    """
    Create metadata-rich chunks from one validated page record.
    """

    required_fields = [
        "document_id",
        "document_name",
        "category",
        "page_number",
        "content"
    ]

    for field in required_fields:
        if field not in record:
            raise ValueError(f"Missing required field: {field}")

    content = record["content"]
    detected_headings = list(record.get("detected_headings") or [])
    page_section_heading = record.get("section_heading")

    text_chunks = split_text_with_offsets(
        content,
        chunk_size,
        overlap
    )

    result = []

    for index, (chunk_text, start, end) in enumerate(
        text_chunks,
        start=1
    ):
        section_heading, section_heading_source = _resolve_chunk_section_heading(
            content=content,
            char_end=end,
            detected_headings=detected_headings,
            page_section_heading=page_section_heading,
            fallback_section_heading=fallback_section_heading,
        )
        index_eligible, skip_reason = classify_chunk_indexability(chunk_text)

        chunk = {
            "chunk_id": (
                f"{record['document_id']}"
                f"_page_{record['page_number']}"
                f"_chunk_{index:03d}"
            ),
            "document_id": record["document_id"],
            "document_name": record["document_name"],
            "category": record["category"],
            "page_number": record["page_number"],
            "chunk_index": index,
            "content": chunk_text,
            "char_start": start,
            "char_end": end,
            "char_count": len(chunk_text),
            "detected_headings": detected_headings,
            "section_heading": section_heading,
            "section_heading_source": section_heading_source,
            "is_short_chunk": len(chunk_text.strip()) < 100,
            "index_eligible": index_eligible,
            "skip_reason": skip_reason,
        }

        for field in [
            "source_file",
            "extraction_method",
            "content_type",
            "cleaning_status",
            "page_classification",
        ]:
            if field in record:
                chunk[field] = record[field]

        result.append(chunk)

    return result


# ---------------------------------------------------------------------------
# Structured Table Chunking
# ---------------------------------------------------------------------------

DEFAULT_TABLE_CHUNK_SIZE = 1200


def _sanitize_cell(value: Any) -> str:
    """Render a table cell cleanly for Markdown without altering numeric/unit meaning."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
    return " ".join(text.split())


def _format_markdown_row(cells: list[Any], col_count: int) -> str:
    """Format one table row padded to col_count columns."""
    padded = list(cells[:col_count]) + [""] * max(0, col_count - len(cells))
    return "| " + " | ".join(_sanitize_cell(c) for c in padded) + " |"


def _build_context_header(
    record: dict[str, Any],
    section_heading: str | None,
) -> str:
    """Build a concise provenance prefix attached to every chunk of a table."""
    parts = [
        f"Document: {record['document_name']}",
        f"Category: {record['category']}",
        f"Page: {record['page_number']}",
    ]
    if section_heading:
        parts.append(f"Section: {section_heading}")
    parts.append(f"Table ID: {record['table_id']}")
    return " | ".join(parts)


def create_table_chunks(
    record: dict[str, Any],
    chunk_size: int = DEFAULT_TABLE_CHUNK_SIZE,
    section_heading: str | None = None,
    section_heading_source: str | None = None,
) -> list[dict[str, Any]]:
    """Convert one validated table record into one or more header-preserving chunks.

    - Every chunk repeats the table's context prefix and Markdown column headers.
    - Rows are never split mid-row.
    - Deterministic chunk IDs follow ``{table_id}_chunk_{index:03d}``.
    - If a single row plus headers exceeds ``chunk_size``, it is kept intact in its own
      chunk (flagged via ``oversized_single_row=True``) so specifications are never lost.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    required_fields = [
        "table_id",
        "document_id",
        "document_name",
        "category",
        "page_number",
        "headers",
        "rows",
    ]
    for field in required_fields:
        if field not in record:
            raise ValueError(f"Missing required table field: {field}")

    headers = list(record["headers"] or [])
    rows = list(record["rows"] or [])
    if not rows:
        return []

    col_count = max(len(headers), max((len(r) for r in rows), default=0))
    if col_count == 0:
        return []

    normalized_headers = [_sanitize_cell(h) or f"Column {i + 1}" for i, h in enumerate(headers)]
    if len(normalized_headers) < col_count:
        normalized_headers.extend(
            f"Column {i + 1}" for i in range(len(normalized_headers), col_count)
        )

    context_line = _build_context_header(record, section_heading)
    header_line = _format_markdown_row(normalized_headers, col_count)
    separator_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    prefix_lines = [context_line, "", header_line, separator_line]
    prefix_text = "\n".join(prefix_lines)

    row_lines = [_format_markdown_row(row, col_count) for row in rows]

    # Group rows greedily without splitting any row mid-line.
    batches: list[tuple[int, int, list[str], bool]] = []
    current_lines: list[str] = []
    batch_start = 0

    for idx, rline in enumerate(row_lines):
        candidate_lines = current_lines + [rline]
        candidate_text = prefix_text + "\n" + "\n".join(candidate_lines)

        if len(candidate_text) <= chunk_size:
            current_lines = candidate_lines
            continue

        if current_lines:
            batches.append((batch_start, idx, current_lines, False))
            batch_start = idx
            single_text = prefix_text + "\n" + rline
            if len(single_text) <= chunk_size:
                current_lines = [rline]
            else:
                batches.append((idx, idx + 1, [rline], True))
                batch_start = idx + 1
                current_lines = []
        else:
            # Single row itself exceeds chunk_size; preserve it intact without truncation.
            batches.append((idx, idx + 1, [rline], True))
            batch_start = idx + 1

    if current_lines:
        batches.append((batch_start, len(row_lines), current_lines, False))

    total_parts = len(batches)
    chunks: list[dict[str, Any]] = []
    for part_idx, (r_start, r_end, lines, oversized_single_row) in enumerate(batches, start=1):
        content = prefix_text + "\n" + "\n".join(lines)
        chunk: dict[str, Any] = {
            "chunk_id": f"{record['table_id']}_chunk_{part_idx:03d}",
            "table_id": record["table_id"],
            "document_id": record["document_id"],
            "document_name": record["document_name"],
            "category": record["category"],
            "page_number": record["page_number"],
            "chunk_index": part_idx,
            "total_table_chunks": total_parts,
            "content_type": "table",
            "content": content,
            "char_count": len(content),
            "section_heading": section_heading,
            "section_heading_source": section_heading_source,
            "table_headers": normalized_headers,
            "row_start": r_start,
            "row_end": r_end,
            "row_count": r_end - r_start,
            "total_table_rows": len(rows),
            "col_count": col_count,
            "oversized_single_row": oversized_single_row,
            "index_eligible": True,
            "skip_reason": None,
        }
        for field in ("source_file", "cleaning_status", "audit_category"):
            if field in record:
                chunk[field] = record[field]
        chunks.append(chunk)

    return chunks
