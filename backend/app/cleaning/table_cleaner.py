"""Reusable table cleaning preserving technical values, alignment, and audit categories."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from pydantic import BaseModel, Field

from backend.app.cleaning.metadata_cleaner import clean_metadata
from backend.app.pdf.table_extractor import ExtractedPDFTables, ExtractedTableRecord

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
COMMA_DECIMAL_RE = re.compile(r"^[+-]?\d+,\d{1,4}$")
DOT_DECIMAL_RE = re.compile(r"^[+-]?\d+\.\d{1,4}$")
BROKEN_NUMBER_SPACE_RE = re.compile(r"\b\d+\s+[.,]\s*\d+\b|\b\d+[.,]\s+\d+\b")
OCR_DIGIT_CONFUSION_RE = re.compile(r"\b\d+[OlI]\d+\b|\b[OlI]\d+[.,]\d+\b")
DOT_LEADER_RE = re.compile(r"\.{5,}")
ICON_BULLET_VALUES = {"b", "n", "l", "•", "ü", "o"}
SPLIT_PREFIX_END_RE = re.compile(r"[A-Za-z]\s+\d{2}$")
SPLIT_SUFFIX_START_RE = re.compile(r"^\d\.[.\d/]*\s+[A-Za-z]")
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
