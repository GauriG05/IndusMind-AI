"""Metadata normalization, technical-unit-safe text cleaning, and table cleaning."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.app.ingestion import ExtractedPDFTables, ExtractedPDFText, ExtractedTableRecord

# ---------------------------------------------------------------------------
# Metadata Normalization
# ---------------------------------------------------------------------------

CATEGORY_ALIASES: dict[str, str] = {
    "motor": "motors",
    "motors": "motors",
    "pump": "pumps",
    "pumps": "pumps",
    "transformer": "transformers",
    "transformers": "transformers",
    "switchgear": "switchgear",
    "automation": "automation",
}


class CleanedMetadata(BaseModel):
    """Normalized provenance metadata preserved across text and table records."""

    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    file_name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    source_collection: str = "raw"


def normalize_category(raw_category: str | None) -> str:
    """Normalize equipment category names to canonical lowercase identifiers."""
    cleaned = re.sub(r"\s+", "_", (raw_category or "").strip().lower())
    if not cleaned:
        return "uncategorized"
    return CATEGORY_ALIASES.get(cleaned, cleaned)


def normalize_source_file(source_file: str) -> str:
    """Normalize path separators to POSIX forward slashes."""
    return source_file.replace("\\", "/").strip()


def clean_document_name(file_name: str) -> str:
    """Produce a clean display document name while keeping the source filename."""
    stem = Path(file_name).stem
    normalized = re.sub(r"[_\s]+", " ", stem).strip()
    return normalized or file_name


def clean_metadata(
    document_id: str,
    file_name: str,
    category: str,
    source_file: str,
    source_collection: str = "raw",
) -> CleanedMetadata:
    """Normalize and validate document-level metadata fields."""
    return CleanedMetadata(
        document_id=document_id.strip(),
        document_name=clean_document_name(file_name),
        file_name=file_name.strip(),
        category=normalize_category(category),
        source_file=normalize_source_file(source_file),
        source_collection=(source_collection or "raw").strip().lower(),
    )


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

# Technical safety / warning keywords that should never be stripped as boilerplate.
SAFETY_KEYWORDS_RE = re.compile(
    r"\b(DANGER|WARNING|CAUTION|NOTICE|SAFETY|IMPORTANT)\b", re.IGNORECASE
)
PAGE_NUM_ONLY_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?$", re.IGNORECASE)
EXPLICIT_PAGE_LABEL_RE = re.compile(r"^(?:page\s+\d+|\d+\s*(?:/|of)\s*\d+)$", re.IGNORECASE)
SHORT_QUANTITY_TOKEN_RE = re.compile(r"^(?:x\s*\d+|\d+\s*x)$", re.IGNORECASE)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+[A-Z][^\n]{2,90}|[A-Z][A-Z0-9\s\-/,()]{3,80})$"
)
# Standalone section number on its own line (e.g., "8" before "Trouble-shooting").
_SECTION_NUM_ONLY_RE = re.compile(r"^\d+(?:\.\d+){0,4}$")
# Title line immediately following a standalone section number.
_SECTION_TITLE_LINE_RE = re.compile(r"^[A-Z][A-Za-z][^\n]{1,80}$")
# Figure caption starting a diagram-legend region (e.g., "Fig. 21: Adjusting to the duty point").
_FIG_CAPTION_RE = re.compile(r"^Fig\.?\s*\d+\s*[:.]", re.IGNORECASE)
# Short ALL-CAPS symbol labels commonly found inside diagram legends (e.g., NPSH, NPSHA).
_DIAGRAM_SYMBOL_RE = re.compile(r"^[A-Z]{2,6}$")


class CleanedTextRecord(BaseModel):
    """Final page-level cleaned text record aligned with downstream schema."""

    document_id: str
    document_name: str
    category: str
    page_number: int = Field(ge=1)
    content_type: str = "text"
    content: str
    source_file: str
    source_collection: str = "raw"
    cleaning_status: str = "validated"
    review_reasons: list[str] = Field(default_factory=list)
    removed_headers_footers: list[str] = Field(default_factory=list)
    detected_headings: list[str] = Field(default_factory=list)
    char_count: int = Field(ge=0)
    is_duplicate_page: bool = False
    extraction_method: str = "pymupdf_text"
    page_classification: str = "standard_text_page"
    audit_history: list[dict[str, Any]] = Field(default_factory=list)


def _normalize_for_boilerplate_check(line: str) -> str:
    """Normalize a candidate header/footer line by lowercasing, collapsing whitespace, and masking digits."""
    collapsed = re.sub(r"\s+", " ", line.strip()).lower()
    # Mask isolated page numbers so 'Manual Title | 12' and 'Manual Title | 13' match.
    return re.sub(r"\b\d+\b", "<NUM>", collapsed)


def _is_protected_diagram_callout(line: str) -> bool:
    """Protect short hardware quantities (e.g., 'x 2') and bare step numbers from footer removal."""
    stripped = line.strip()
    if not stripped:
        return False
    if SHORT_QUANTITY_TOKEN_RE.match(stripped):
        return True
    if len(stripped) <= 4 and not PAGE_NUM_ONLY_RE.match(stripped):
        return True
    return False


def detect_repeated_headers_footers(
    pages_text: list[str],
    min_occurrences: int = 3,
    min_ratio: float = 0.30,
) -> tuple[set[str], set[str]]:
    """Detect repeated top/bottom lines across non-empty pages of a document."""
    non_empty_pages = [p for p in pages_text if p and p.strip()]
    if len(non_empty_pages) < min_occurrences:
        return set(), set()

    threshold = max(min_occurrences, int(len(non_empty_pages) * min_ratio))
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for page_text in non_empty_pages:
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        if not lines:
            continue
        for ln in lines[:2]:
            if (
                len(ln) <= 140
                and not SAFETY_KEYWORDS_RE.search(ln)
                and not _is_protected_diagram_callout(ln)
            ):
                top_counts[_normalize_for_boilerplate_check(ln)] += 1
        for ln in lines[-2:]:
            if (
                len(ln) <= 140
                and not SAFETY_KEYWORDS_RE.search(ln)
                and not _is_protected_diagram_callout(ln)
            ):
                bottom_counts[_normalize_for_boilerplate_check(ln)] += 1

    repeated_headers = {k for k, v in top_counts.items() if v >= threshold}
    repeated_footers = {k for k, v in bottom_counts.items() if v >= threshold}
    return repeated_headers, repeated_footers


def clean_page_text(
    raw_text: str,
    repeated_headers: set[str] | None = None,
    repeated_footers: set[str] | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    """Clean a single page's text while preserving technical symbols, units, and paragraphs."""
    repeated_headers = repeated_headers or set()
    repeated_footers = repeated_footers or set()
    removed_boilerplate: list[str] = []
    review_reasons: list[str] = []

    if not raw_text:
        return "", removed_boilerplate, [], ["empty_text"]

    if "\ufffd" in raw_text:
        review_reasons.append("contains_unicode_replacement_char")

    # Normalize line endings and safe invisible extraction artifacts.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = CONTROL_CHARS_RE.sub("", text)

    raw_lines = text.split("\n")
    # Strip trailing whitespace on each line and collapse internal runs of spaces/tabs.
    # Keep empty lines intact to preserve paragraph boundaries.
    normalized_lines: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            normalized_lines.append("")
        else:
            normalized_lines.append(re.sub(r"[ \t]{2,}", " ", stripped))

    non_empty_indices = [i for i, ln in enumerate(normalized_lines) if ln]
    # Only strip bare numeric tokens on sparse pages when explicit 'Page N' / 'N/M' is used
    # or when the page has enough lines (> 6) not to be a diagram-callout-only page.
    allow_bare_page_num_strip = len(non_empty_indices) > 6 or any(
        _normalize_for_boilerplate_check(normalized_lines[i]) in (repeated_headers | repeated_footers)
        for i in non_empty_indices[:2] + non_empty_indices[-2:]
    )

    indices_to_remove: set[int] = set()
    for idx in non_empty_indices[:2]:
        line = normalized_lines[idx]
        if _is_protected_diagram_callout(line):
            continue
        # Do not strip a standalone section number (e.g., "8") when followed by a title line.
        next_non_empty = (
            normalized_lines[idx + 1]
            if idx + 1 < len(normalized_lines)
            else ""
        )
        if (
            _SECTION_NUM_ONLY_RE.match(line)
            and next_non_empty
            and _SECTION_TITLE_LINE_RE.match(next_non_empty)
            and not next_non_empty.endswith(".")
        ):
            continue
        is_explicit_page_label = bool(EXPLICIT_PAGE_LABEL_RE.match(line))
        is_bare_page_num = bool(PAGE_NUM_ONLY_RE.match(line)) and allow_bare_page_num_strip
        if (
            _normalize_for_boilerplate_check(line) in repeated_headers
            or is_explicit_page_label
            or is_bare_page_num
        ):
            indices_to_remove.add(idx)
            removed_boilerplate.append(line)

    for idx in non_empty_indices[-2:]:
        if idx in indices_to_remove:
            continue
        line = normalized_lines[idx]
        if _is_protected_diagram_callout(line):
            continue
        is_explicit_page_label = bool(EXPLICIT_PAGE_LABEL_RE.match(line))
        is_bare_page_num = bool(PAGE_NUM_ONLY_RE.match(line)) and allow_bare_page_num_strip
        if (
            _normalize_for_boilerplate_check(line) in repeated_footers
            or is_explicit_page_label
            or is_bare_page_num
        ):
            indices_to_remove.add(idx)
            removed_boilerplate.append(line)

    kept_lines = [
        ln for i, ln in enumerate(normalized_lines) if i not in indices_to_remove
    ]

    # Reconstruct paragraphs while preserving explicit headings and blank-line breaks.
    # Also combine two-line numbered headings (e.g., "8\nTrouble-shooting") and avoid
    # promoting short ALL-CAPS diagram axis labels inside figure-legend regions.
    rebuilt_lines: list[str] = []
    prev_blank = True
    detected_headings: list[str] = []
    in_figure_legend = False
    line_idx = 0

    while line_idx < len(kept_lines):
        ln = kept_lines[line_idx]
        if not ln:
            if not prev_blank:
                rebuilt_lines.append("")
            prev_blank = True
            line_idx += 1
            continue

        if _FIG_CAPTION_RE.match(ln):
            in_figure_legend = True

        # Detect two-line numbered headings such as "8" followed by "Trouble-shooting".
        combined_heading: str | None = None
        if (
            _SECTION_NUM_ONLY_RE.match(ln)
            and line_idx + 1 < len(kept_lines)
        ):
            next_ln = kept_lines[line_idx + 1]
            if (
                next_ln
                and _SECTION_TITLE_LINE_RE.match(next_ln)
                and not next_ln.endswith(".")
            ):
                candidate = f"{ln} {next_ln}"
                if HEADING_RE.match(candidate):
                    combined_heading = candidate

        if combined_heading is not None:
            in_figure_legend = False
            detected_headings.append(combined_heading)
            if rebuilt_lines and rebuilt_lines[-1] != "":
                rebuilt_lines.append("")
            rebuilt_lines.append(combined_heading)
            rebuilt_lines.append("")
            prev_blank = True
            line_idx += 2
            continue

        is_diagram_label = in_figure_legend and bool(_DIAGRAM_SYMBOL_RE.match(ln))
        is_heading = (
            not is_diagram_label
            and bool(HEADING_RE.match(ln))
            and not ln.endswith(".")
        )
        if is_heading:
            in_figure_legend = False
            detected_headings.append(ln)
            if rebuilt_lines and rebuilt_lines[-1] != "":
                rebuilt_lines.append("")
            rebuilt_lines.append(ln)
            rebuilt_lines.append("")
            prev_blank = True
        else:
            rebuilt_lines.append(ln)
            prev_blank = False

        line_idx += 1

    cleaned = "\n".join(rebuilt_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, removed_boilerplate, detected_headings, review_reasons


def clean_extracted_pdf_text(
    extracted: ExtractedPDFText,
    ocr_supplements_by_page: dict[int, dict[str, Any]] | None = None,
) -> list[CleanedTextRecord]:
    """Clean all pages of an ExtractedPDFText object and preserve document relationships."""
    meta = clean_metadata(
        document_id=extracted.document_id,
        file_name=extracted.file_name,
        category=extracted.category,
        source_file=extracted.source_file,
        source_collection=extracted.source_collection,
    )

    repeated_headers, repeated_footers = detect_repeated_headers_footers(
        [p.text for p in extracted.pages]
    )

    seen_hashes: set[str] = set()
    cleaned_records: list[CleanedTextRecord] = []
    ocr_map = ocr_supplements_by_page or {}

    for page in extracted.pages:
        cleaned_content, removed_bp, headings, reasons = clean_page_text(
            page.text,
            repeated_headers=repeated_headers,
            repeated_footers=repeated_footers,
        )
        extraction_method = "pymupdf_text"
        page_classification = "standard_text_page"
        audit_history: list[dict[str, Any]] = []

        if page.status == "error":
            reasons.append("page_extraction_error")

        ocr_sup = ocr_map.get(page.page_number)
        if page.suspected_scanned:
            if ocr_sup and (ocr_sup.get("ocr_text") or "").strip():
                ocr_cleaned, _, ocr_headings, ocr_reasons = clean_page_text(
                    ocr_sup["ocr_text"],
                    repeated_headers=set(),
                    repeated_footers=set(),
                )
                cleaned_content = ocr_cleaned
                headings = ocr_headings
                reasons = [r for r in ocr_reasons if r != "empty_text"]
                extraction_method = f"local_ocr_{ocr_sup.get('ocr_engine', 'rapidocr')}"
                page_classification = ocr_sup.get("page_classification", "ocr_recovered_page")
                audit_history.append(
                    {
                        "previous_status": "review_required",
                        "previous_reasons": ["suspected_scanned_image"],
                        "action": "local_ocr_applied",
                        "ocr_engine": ocr_sup.get("ocr_engine", "rapidocr_onnxruntime"),
                        "raw_char_count": page.char_count,
                        "ocr_char_count": len(cleaned_content),
                    }
                )
            elif page.image_count == 1 and len(cleaned_content) >= 20:
                # Section divider page with background photography whose vector title/URL is already extracted.
                page_classification = "section_divider_with_photo"
                audit_history.append(
                    {
                        "previous_status": "review_required",
                        "previous_reasons": ["suspected_scanned_image"],
                        "action": "promoted_verified_vector_text_on_photo_divider",
                    }
                )
            else:
                page_classification = "illustrated_diagram_page"
                reasons.append("illustrated_diagram_page_no_prose")
                audit_history.append(
                    {
                        "previous_reasons": ["suspected_scanned_image"],
                        "action": "reclassified_wordless_diagram_page_no_ocr_needed",
                    }
                )

        if not cleaned_content and "empty_text" not in reasons:
            reasons.append("empty_after_cleaning")
            page_classification = "blank_or_divider_page"
        elif not cleaned_content:
            page_classification = "blank_page"

        is_duplicate = False
        if len(cleaned_content) >= 30:
            content_hash = hashlib.sha1(
                re.sub(r"\s+", " ", cleaned_content).encode("utf-8")
            ).hexdigest()
            if content_hash in seen_hashes:
                is_duplicate = True
                reasons.append("duplicate_page_content")
            else:
                seen_hashes.add(content_hash)

        deduped_reasons = list(dict.fromkeys(reasons))
        cleaning_status = "review_required" if deduped_reasons else "validated"

        cleaned_records.append(
            CleanedTextRecord(
                document_id=meta.document_id,
                document_name=meta.document_name,
                category=meta.category,
                page_number=page.page_number,
                content_type="text",
                content=cleaned_content,
                source_file=meta.source_file,
                source_collection=meta.source_collection,
                cleaning_status=cleaning_status,
                review_reasons=deduped_reasons,
                removed_headers_footers=removed_bp,
                detected_headings=headings,
                char_count=len(cleaned_content),
                is_duplicate_page=is_duplicate,
                extraction_method=extraction_method,
                page_classification=page_classification,
                audit_history=audit_history,
            )
        )

    return cleaned_records


# ---------------------------------------------------------------------------
# Table Cleaning
# ---------------------------------------------------------------------------

# European comma decimals (e.g., "12,5" or "-10,25").
COMMA_DECIMAL_RE = re.compile(r"^[+-]?\d+,\d{1,4}$")
# Standard dot decimals (e.g., "12.5" or "+0.75").
DOT_DECIMAL_RE = re.compile(r"^[+-]?\d+\.\d{1,4}$")
# Spaces accidentally inserted around decimal points or commas (e.g., "12 . 5").
BROKEN_NUMBER_SPACE_RE = re.compile(r"\b\d+\s+[.,]\s*\d+\b|\b\d+[.,]\s+\d+\b")
# Common OCR confusion where letters O/l/I appear inside numeric values (e.g., "1O5" or "l2.5").
OCR_DIGIT_CONFUSION_RE = re.compile(r"\b\d+[OlI]\d+\b|\b[OlI]\d+[.,]\d+\b")
# Long dot-leader sequences characteristic of table-of-contents lines (".....").
DOT_LEADER_RE = re.compile(r"\.{5,}")
ICON_BULLET_VALUES = {"b", "n", "l", "•", "ü", "o"}
# Part-number prefixes/suffixes split across adjacent table columns (e.g., "KSB 60" | "2.1A").
SPLIT_PREFIX_END_RE = re.compile(r"[A-Za-z]\s+\d{2}$")
SPLIT_SUFFIX_START_RE = re.compile(r"^\d\.[.\d/]*\s+[A-Za-z]")
# Known source-PDF glyph artifact where '≤' or '±' is mis-rendered in pressure specs (e.g., "P ± 2").
SOURCE_SYMBOL_TYPO_RE = re.compile(r"(?:<\s*P\s*±\s*\d|\bP\s*±\s*\d)", re.IGNORECASE)


class CleanedTableRecord(BaseModel):
    """Final structured cleaned table record aligned with downstream schema."""

    table_id: str
    document_id: str
    document_name: str
    category: str
    page_number: int = Field(ge=1)
    content_type: str = "table"
    headers: list[str | None] = Field(default_factory=list)
    rows: list[list[str | None]] = Field(default_factory=list)
    source_file: str
    source_collection: str = "raw"
    cleaning_status: str = "validated"
    audit_category: str = "validated_clean"
    review_reasons: list[str] = Field(default_factory=list)
    row_count: int = Field(ge=0)
    col_count: int = Field(ge=0)
    has_merged_cells: bool = False
    repeated_header_rows_removed: int = Field(default=0, ge=0)
    is_duplicate_table: bool = False
    audit_history: list[dict[str, Any]] = Field(default_factory=list)


def clean_cell_value(cell: str | None) -> str | None:
    """Normalize whitespace in a single cell while preserving None and all technical symbols."""
    if cell is None:
        return None
    text = str(cell).replace("\u00a0", " ")
    text = CONTROL_CHARS_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _detect_numeric_format_anomalies(rows: list[list[str | None]]) -> list[str]:
    """Detect mixed decimal conventions, split tokens, or suspicious formatting without altering values."""
    anomalies: list[str] = []
    if not rows:
        return anomalies

    col_count = max((len(r) for r in rows), default=0)
    has_broken_spacing = False
    has_ocr_confusion = False
    has_mixed_decimal_column = False
    has_split_token = False
    has_source_symbol_typo = False
    total_dot_decimals = 0
    total_comma_decimals = 0

    for row in rows:
        for c_idx in range(len(row) - 1):
            left = row[c_idx] or ""
            right = row[c_idx + 1] or ""
            if (
                left
                and right
                and SPLIT_PREFIX_END_RE.search(left)
                and SPLIT_SUFFIX_START_RE.match(right)
            ):
                has_split_token = True

    for col_idx in range(col_count):
        dot_count = 0
        comma_count = 0
        for row in rows:
            if col_idx >= len(row) or row[col_idx] is None:
                continue
            val = row[col_idx] or ""
            if BROKEN_NUMBER_SPACE_RE.search(val):
                has_broken_spacing = True
            if OCR_DIGIT_CONFUSION_RE.search(val):
                has_ocr_confusion = True
            if SOURCE_SYMBOL_TYPO_RE.search(val):
                has_source_symbol_typo = True
            for token in val.split():
                if DOT_DECIMAL_RE.match(token):
                    dot_count += 1
                    total_dot_decimals += 1
                elif COMMA_DECIMAL_RE.match(token):
                    comma_count += 1
                    total_comma_decimals += 1
        if dot_count > 0 and comma_count > 0:
            has_mixed_decimal_column = True

    if has_mixed_decimal_column:
        anomalies.append("mixed_decimal_separators_in_column")
    elif total_dot_decimals > 0 and total_comma_decimals > 0:
        anomalies.append("mixed_decimal_separators_in_table")
    if has_broken_spacing:
        anomalies.append("spaced_numeric_punctuation")
    if has_ocr_confusion:
        anomalies.append("suspicious_ocr_digit_characters")
    if has_split_token:
        anomalies.append("split_token_across_columns")
    if has_source_symbol_typo:
        anomalies.append("potential_source_pdf_symbol_typo")
    return anomalies


def _detect_false_positive_patterns(
    headers: list[str | None],
    body_rows: list[list[str | None]],
    non_empty_grid: list[list[str | None]],
) -> list[str]:
    """Identify TOCs, icon-bullet lists, and chart-axis fragments misdetected as tables."""
    reasons: list[str] = []

    dot_leader_rows = sum(
        1 for r in non_empty_grid if any(DOT_LEADER_RE.search(str(c or "")) for c in r)
    )
    if dot_leader_rows >= 2:
        reasons.append("toc_dot_leader_false_positive")

    if len(non_empty_grid) >= 3 and len(headers) <= 3:
        icon_col0 = sum(
            1 for r in non_empty_grid if str(r[0] or "").strip() in ICON_BULLET_VALUES
        )
        if icon_col0 / len(non_empty_grid) >= 0.6:
            reasons.append("icon_bullet_list_false_positive")

    if headers and str(headers[0] or "").strip() == "0." and any(c is None for c in headers):
        reasons.append("chart_axis_box_false_positive")

    return reasons


def classify_table_audit_category(
    cleaning_status: str,
    review_reasons: list[str],
    headers: list[str | None],
    body_rows: list[list[str | None]],
    col_count: int,
) -> str:
    """Assign each table to a clear audit bucket without relaxing quality thresholds."""
    if cleaning_status == "validated":
        return "validated_clean"

    reasons = set(review_reasons)
    if reasons & {
        "all_cells_empty",
        "empty_table",
        "inconsistent_column_counts",
        "split_token_across_columns",
    }:
        return "genuine_extraction_errors"

    if reasons & {
        "toc_dot_leader_false_positive",
        "icon_bullet_list_false_positive",
        "chart_axis_box_false_positive",
        "header_only_or_single_row_table",
        "single_column_table",
    } or ("high_sparse_cell_ratio" in reasons and len(body_rows) <= 3 and col_count >= 4):
        return "false_positive_tables"

    if reasons & {
        "mixed_decimal_separators_in_column",
        "mixed_decimal_separators_in_table",
        "spaced_numeric_punctuation",
        "suspicious_ocr_digit_characters",
        "potential_source_pdf_symbol_typo",
    }:
        return "numeric_formatting_anomalies"

    if reasons.issubset({"incomplete_or_multi_row_header", "merged_or_null_cells_detected"}):
        has_header_nulls = any(c is None or c == "" for c in headers)
        remaining_body_nulls = (
            sum(1 for r in body_rows[1:] for c in r if c is None)
            if len(body_rows) >= 2
            else sum(1 for r in body_rows for c in r if c is None)
        )
        if has_header_nulls and remaining_body_nulls == 0:
            return "valid_multi_row_headers"
        return "valid_merged_cells"

    return "tables_requiring_visual_inspection"


def clean_single_table(
    raw_table: ExtractedTableRecord,
    document_name: str,
    category: str,
    source_file: str,
) -> CleanedTableRecord:
    """Clean one extracted table without guessing missing values or flattening cells."""
    review_reasons: list[str] = []
    raw_rows = raw_table.rows or []

    if not raw_rows:
        return CleanedTableRecord(
            table_id=raw_table.table_id,
            document_id=raw_table.document_id,
            document_name=document_name,
            category=category,
            page_number=raw_table.page_number,
            content_type="table",
            headers=[],
            rows=[],
            source_file=source_file,
            source_collection=raw_table.source_collection,
            cleaning_status="review_required",
            audit_category="genuine_extraction_errors",
            review_reasons=["empty_table"],
            row_count=0,
            col_count=0,
            has_merged_cells=False,
        )

    cleaned_grid: list[list[str | None]] = [
        [clean_cell_value(cell) for cell in row] for row in raw_rows
    ]

    row_lengths = {len(r) for r in cleaned_grid}
    target_cols = max(row_lengths) if row_lengths else 0
    if len(row_lengths) > 1:
        review_reasons.append("inconsistent_column_counts")
        cleaned_grid = [
            r + [None] * (target_cols - len(r)) if len(r) < target_cols else r
            for r in cleaned_grid
        ]

    non_empty_grid = [
        r for r in cleaned_grid if any(c is not None and c != "" for c in r)
    ]
    if not non_empty_grid:
        return CleanedTableRecord(
            table_id=raw_table.table_id,
            document_id=raw_table.document_id,
            document_name=document_name,
            category=category,
            page_number=raw_table.page_number,
            content_type="table",
            headers=[],
            rows=[],
            source_file=source_file,
            source_collection=raw_table.source_collection,
            cleaning_status="review_required",
            audit_category="genuine_extraction_errors",
            review_reasons=["all_cells_empty"],
            row_count=0,
            col_count=target_cols,
            has_merged_cells=raw_table.has_merged_cells,
        )

    headers = non_empty_grid[0]
    body_rows = non_empty_grid[1:]

    deduped_body_rows: list[list[str | None]] = []
    repeated_headers_removed = 0
    for row in body_rows:
        if row == headers and any(c is not None and c != "" for c in headers):
            repeated_headers_removed += 1
        else:
            deduped_body_rows.append(row)

    has_merged = any(cell is None for row in non_empty_grid for cell in row)
    if has_merged:
        review_reasons.append("merged_or_null_cells_detected")

    if any(c is None or c == "" for c in headers):
        review_reasons.append("incomplete_or_multi_row_header")

    if len(deduped_body_rows) == 0:
        review_reasons.append("header_only_or_single_row_table")

    if target_cols < 2:
        review_reasons.append("single_column_table")

    total_cells = sum(len(r) for r in non_empty_grid)
    null_or_empty = sum(
        1 for r in non_empty_grid for c in r if c is None or c == ""
    )
    if total_cells > 0 and (null_or_empty / total_cells) > 0.65:
        review_reasons.append("high_sparse_cell_ratio")

    review_reasons.extend(_detect_false_positive_patterns(headers, deduped_body_rows, non_empty_grid))
    review_reasons.extend(_detect_numeric_format_anomalies(deduped_body_rows))

    for issue in raw_table.issues:
        if "error" in issue and issue not in review_reasons:
            review_reasons.append(issue)

    deduped_reasons = list(dict.fromkeys(review_reasons))
    cleaning_status = "review_required" if deduped_reasons else "validated"
    audit_category = classify_table_audit_category(
        cleaning_status=cleaning_status,
        review_reasons=deduped_reasons,
        headers=headers,
        body_rows=deduped_body_rows,
        col_count=target_cols,
    )

    audit_history: list[dict[str, Any]] = []
    if "recovered_from_dense_cad_page_via_clip" in raw_table.issues:
        audit_history.append(
            {
                "action": "recovered_from_dense_cad_page_via_non_cad_clip",
                "page_number": raw_table.page_number,
            }
        )
    if deduped_reasons and audit_category == "false_positive_tables" and not (
        set(deduped_reasons) - {"toc_dot_leader_false_positive", "icon_bullet_list_false_positive"}
    ):
        audit_history.append(
            {
                "previous_status": "validated",
                "action": "demoted_false_positive_toc_or_icon_list",
                "reasons": deduped_reasons,
            }
        )

    return CleanedTableRecord(
        table_id=raw_table.table_id,
        document_id=raw_table.document_id,
        document_name=document_name,
        category=category,
        page_number=raw_table.page_number,
        content_type="table",
        headers=headers,
        rows=deduped_body_rows,
        source_file=source_file,
        source_collection=raw_table.source_collection,
        cleaning_status=cleaning_status,
        audit_category=audit_category,
        review_reasons=deduped_reasons,
        row_count=len(deduped_body_rows),
        col_count=target_cols,
        has_merged_cells=has_merged,
        repeated_header_rows_removed=repeated_headers_removed,
        audit_history=audit_history,
    )


def clean_extracted_pdf_tables(extracted: ExtractedPDFTables) -> list[CleanedTableRecord]:
    """Clean all extracted tables for one PDF document and flag duplicates."""
    meta = clean_metadata(
        document_id=extracted.document_id,
        file_name=extracted.file_name,
        category=extracted.category,
        source_file=extracted.source_file,
        source_collection=extracted.source_collection,
    )

    seen_table_hashes: set[str] = set()
    cleaned_tables: list[CleanedTableRecord] = []

    for raw_table in extracted.tables:
        cleaned = clean_single_table(
            raw_table=raw_table,
            document_name=meta.document_name,
            category=meta.category,
            source_file=meta.source_file,
        )

        sig_payload = repr((cleaned.headers, cleaned.rows))
        table_hash = hashlib.sha1(sig_payload.encode("utf-8")).hexdigest()
        if cleaned.row_count > 0 and table_hash in seen_table_hashes:
            cleaned.is_duplicate_table = True
            if "duplicate_table" not in cleaned.review_reasons:
                cleaned.review_reasons.append("duplicate_table")
            cleaned.cleaning_status = "review_required"
            cleaned.audit_category = classify_table_audit_category(
                cleaning_status=cleaned.cleaning_status,
                review_reasons=cleaned.review_reasons,
                headers=cleaned.headers,
                body_rows=cleaned.rows,
                col_count=cleaned.col_count,
            )
        elif cleaned.row_count > 0:
            seen_table_hashes.add(table_hash)

        cleaned_tables.append(cleaned)

    return cleaned_tables
