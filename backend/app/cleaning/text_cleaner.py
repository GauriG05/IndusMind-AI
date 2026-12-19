"""Reusable page-level text cleaning preserving technical units, symbols, and structure."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from backend.app.cleaning.metadata_cleaner import clean_metadata
from backend.app.pdf.text_extractor import ExtractedPDFText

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
    rebuilt_lines: list[str] = []
    prev_blank = True
    detected_headings: list[str] = []

    for ln in kept_lines:
        if not ln:
            if not prev_blank:
                rebuilt_lines.append("")
            prev_blank = True
            continue

        is_heading = bool(HEADING_RE.match(ln)) and not ln.endswith(".")
        if is_heading:
            detected_headings.append(ln)
            if rebuilt_lines and rebuilt_lines[-1] != "":
                rebuilt_lines.append("")
            rebuilt_lines.append(ln)
            rebuilt_lines.append("")
            prev_blank = True
        else:
            rebuilt_lines.append(ln)
            prev_blank = False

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
