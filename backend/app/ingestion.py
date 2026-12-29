"""Document discovery, safe PDF loading, and page-level text & table extraction."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import pymupdf
from pydantic import BaseModel, Field

from backend.app.config import Settings, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Document Discovery & Inventory
# ---------------------------------------------------------------------------

SUPPORTED_INVENTORY_EXTENSIONS: dict[str, str] = {
    ".pdf": "PDF",
    ".csv": "CSV",
    ".json": "JSON",
    ".jsonl": "JSONL",
    ".xlsx": "Excel",
    ".xls": "Excel",
    ".txt": "Text",
    ".parquet": "Parquet",
}


class DiscoveredDocument(BaseModel):
    """Metadata record describing a discovered file or PDF manual."""

    document_id: str
    file_name: str
    file_format: str
    file_size_bytes: int = Field(ge=0)
    category: str
    page_count: int | None = None
    source_folder: str
    source_file: str
    source_collection: str
    absolute_path: Path


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "document"


def build_document_id(category: str, file_path: Path, project_root: Path) -> str:
    """Create a deterministic, collision-resistant document ID."""
    try:
        rel = file_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        rel = file_path.resolve().as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
    return f"{_slugify(category)}__{_slugify(file_path.stem)}__{digest}"


def infer_category(file_path: Path, base_dir: Path) -> str:
    """Infer equipment or dataset category from relative directory structure."""
    try:
        rel = file_path.resolve().relative_to(base_dir.resolve())
        if len(rel.parts) > 1:
            return rel.parts[0].lower()
    except ValueError:
        pass
    name = file_path.stem.lower()
    for keyword, cat in (
        ("motor", "motors"),
        ("pump", "pumps"),
        ("transformer", "transformers"),
        ("switchgear", "switchgear"),
        ("automation", "automation"),
    ):
        if keyword in name:
            return cat
    return "uncategorized"


def get_pdf_page_count(pdf_path: Path) -> int | None:
    """Return the page count of a PDF without crashing on unreadable files."""
    try:
        with pymupdf.open(pdf_path) as doc:
            return doc.page_count
    except Exception as exc:
        logger.warning("Unable to read PDF page count for %s: %s", pdf_path, exc)
        return None


def discover_files_in_roots(
    roots: Iterable[tuple[str, Path]],
    project_root: Path,
    extensions: set[str] | None = None,
    include_pdf_page_count: bool = True,
) -> list[DiscoveredDocument]:
    """Recursively discover files under the given labeled root directories."""
    records: list[DiscoveredDocument] = []
    seen_paths: set[Path] = set()

    for collection_name, root_dir in roots:
        if not root_dir.exists():
            continue
        for file_path in sorted(root_dir.rglob("*")):
            if not file_path.is_file():
                continue
            resolved = file_path.resolve()
            if resolved in seen_paths:
                continue
            ext = file_path.suffix.lower()
            if extensions is not None and ext not in extensions:
                continue
            seen_paths.add(resolved)

            file_format = SUPPORTED_INVENTORY_EXTENSIONS.get(
                ext, ext.lstrip(".").upper() or "UNKNOWN"
            )
            category = infer_category(file_path, root_dir)
            page_count = (
                get_pdf_page_count(file_path)
                if ext == ".pdf" and include_pdf_page_count
                else None
            )
            try:
                rel_file = resolved.relative_to(project_root.resolve()).as_posix()
                rel_folder = resolved.parent.relative_to(project_root.resolve()).as_posix()
            except ValueError:
                rel_file = resolved.as_posix()
                rel_folder = resolved.parent.as_posix()

            records.append(
                DiscoveredDocument(
                    document_id=build_document_id(category, file_path, project_root),
                    file_name=file_path.name,
                    file_format=file_format,
                    file_size_bytes=file_path.stat().st_size,
                    category=category,
                    page_count=page_count,
                    source_folder=rel_folder,
                    source_file=rel_file,
                    source_collection=collection_name,
                    absolute_path=resolved,
                )
            )
    return records


def discover_pdfs(
    settings: Settings,
    include_external_manuals: bool = True,
) -> list[DiscoveredDocument]:
    """Discover all PDF manuals in data/raw and optionally data/external/manuals."""
    roots: list[tuple[str, Path]] = [("raw", settings.raw_data_dir)]
    if include_external_manuals:
        roots.append(("external_manuals", settings.external_manuals_dir))
    return discover_files_in_roots(
        roots=roots,
        project_root=settings.project_root,
        extensions={".pdf"},
        include_pdf_page_count=True,
    )


def generate_full_inventory(settings: Settings) -> list[DiscoveredDocument]:
    """Recursively inventory raw, external manuals, and external datasets."""
    roots: list[tuple[str, Path]] = [
        ("raw", settings.raw_data_dir),
        ("external_manuals", settings.external_manuals_dir),
        ("external_datasets", settings.external_datasets_dir),
    ]
    return discover_files_in_roots(
        roots=roots,
        project_root=settings.project_root,
        extensions=None,
        include_pdf_page_count=True,
    )


# ---------------------------------------------------------------------------
# Safe PDF Loading & Metadata Inspection
# ---------------------------------------------------------------------------

class PDFLoadError(RuntimeError):
    """Raised when a PDF document cannot be opened or decrypted."""


class PDFMetadata(BaseModel):
    """Basic file and document-level metadata for a PDF."""

    file_name: str
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    is_encrypted: bool = False
    pdf_title: str | None = None
    pdf_author: str | None = None
    pdf_subject: str | None = None


@contextmanager
def open_pdf_document(pdf_path: Path) -> Iterator[pymupdf.Document]:
    """Open a PDF file safely and guarantee closure."""
    if not pdf_path.exists():
        raise PDFLoadError(f"PDF file does not exist: {pdf_path}")
    if not pdf_path.is_file():
        raise PDFLoadError(f"Path is not a file: {pdf_path}")

    doc: pymupdf.Document | None = None
    try:
        doc = pymupdf.open(pdf_path)
        if doc.is_encrypted:
            # Attempt empty-password unlock for owner-locked PDFs that permit reading.
            if not doc.authenticate(""):
                raise PDFLoadError(f"PDF is password-protected and cannot be opened: {pdf_path}")
        yield doc
    except PDFLoadError:
        raise
    except Exception as exc:
        raise PDFLoadError(f"Failed to open PDF {pdf_path}: {exc}") from exc
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception as close_exc:
                logger.warning("Error closing PDF %s: %s", pdf_path, close_exc)


def inspect_pdf_metadata(pdf_path: Path) -> PDFMetadata:
    """Inspect document-level PDF metadata without extracting full text."""
    with open_pdf_document(pdf_path) as doc:
        meta = doc.metadata or {}
        return PDFMetadata(
            file_name=pdf_path.name,
            file_size_bytes=pdf_path.stat().st_size,
            page_count=doc.page_count,
            is_encrypted=bool(doc.is_encrypted),
            pdf_title=(meta.get("title") or "").strip() or None,
            pdf_author=(meta.get("author") or "").strip() or None,
            pdf_subject=(meta.get("subject") or "").strip() or None,
        )


# ---------------------------------------------------------------------------
# Page-by-Page Text Extraction
# ---------------------------------------------------------------------------

class PageTextRecord(BaseModel):
    """Extracted raw text and page diagnostics for a single PDF page."""

    page_number: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    is_empty: bool = False
    suspected_scanned: bool = False
    status: str = "success"
    error: str | None = None


class ExtractedPDFText(BaseModel):
    """Complete page-level text extraction payload for a PDF document."""

    document_id: str
    file_name: str
    category: str
    source_file: str
    source_collection: str = "raw"
    total_pages: int = Field(ge=0)
    extraction_status: str = "success"
    error: str | None = None
    pages_extracted: int = Field(ge=0)
    empty_pages_count: int = Field(ge=0)
    suspected_scanned_pages_count: int = Field(ge=0)
    failed_pages_count: int = Field(ge=0)
    pages: list[PageTextRecord] = Field(default_factory=list)


def extract_text_from_pdf(
    doc_info: DiscoveredDocument,
    settings: Settings,
) -> ExtractedPDFText:
    """Extract text page by page from a PDF without aborting on individual errors."""
    pages: list[PageTextRecord] = []
    empty_pages_count = 0
    suspected_scanned_pages_count = 0
    failed_pages_count = 0

    try:
        with open_pdf_document(doc_info.absolute_path) as doc:
            total_pages = doc.page_count
            for page_idx in range(total_pages):
                page_number = page_idx + 1
                try:
                    page = doc[page_idx]
                    raw_text = page.get_text("text") or ""
                    stripped = raw_text.strip()
                    char_count = len(stripped)
                    word_count = len(stripped.split()) if stripped else 0
                    image_count = len(page.get_images(full=False))

                    is_empty = char_count < settings.min_text_length_for_non_empty_page
                    suspected_scanned = (
                        image_count > 0
                        and char_count < settings.scanned_image_char_threshold
                    )

                    if suspected_scanned:
                        status = "suspected_scanned_image"
                        suspected_scanned_pages_count += 1
                        if is_empty:
                            empty_pages_count += 1
                    elif is_empty:
                        status = "empty"
                        empty_pages_count += 1
                    else:
                        status = "success"

                    pages.append(
                        PageTextRecord(
                            page_number=page_number,
                            text=raw_text,
                            char_count=char_count,
                            word_count=word_count,
                            image_count=image_count,
                            is_empty=is_empty,
                            suspected_scanned=suspected_scanned,
                            status=status,
                        )
                    )
                except Exception as page_exc:
                    failed_pages_count += 1
                    logger.warning(
                        "Failed extracting text from %s page %d: %s",
                        doc_info.file_name,
                        page_number,
                        page_exc,
                    )
                    pages.append(
                        PageTextRecord(
                            page_number=page_number,
                            text="",
                            char_count=0,
                            word_count=0,
                            image_count=0,
                            is_empty=True,
                            suspected_scanned=False,
                            status="error",
                            error=f"{type(page_exc).__name__}: {page_exc}",
                        )
                    )

            extraction_status = "success" if failed_pages_count == 0 else "partial_errors"
            return ExtractedPDFText(
                document_id=doc_info.document_id,
                file_name=doc_info.file_name,
                category=doc_info.category,
                source_file=doc_info.source_file,
                source_collection=doc_info.source_collection,
                total_pages=total_pages,
                extraction_status=extraction_status,
                pages_extracted=len(pages),
                empty_pages_count=empty_pages_count,
                suspected_scanned_pages_count=suspected_scanned_pages_count,
                failed_pages_count=failed_pages_count,
                pages=pages,
            )
    except (PDFLoadError, Exception) as exc:
        logger.error("Document-level text extraction failed for %s: %s", doc_info.file_name, exc)
        return ExtractedPDFText(
            document_id=doc_info.document_id,
            file_name=doc_info.file_name,
            category=doc_info.category,
            source_file=doc_info.source_file,
            source_collection=doc_info.source_collection,
            total_pages=doc_info.page_count or 0,
            extraction_status="failed",
            error=f"{type(exc).__name__}: {exc}",
            pages_extracted=0,
            empty_pages_count=0,
            suspected_scanned_pages_count=0,
            failed_pages_count=0,
            pages=[],
        )


def save_extracted_text(result: ExtractedPDFText, output_dir: Path) -> Path:
    """Persist extracted document text JSON to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{result.document_id}.json"
    out_path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


# ---------------------------------------------------------------------------
# Structured Table Extraction
# ---------------------------------------------------------------------------

class ExtractedTableRecord(BaseModel):
    """Raw extracted table with structural diagnostics and provenance."""

    table_id: str
    document_id: str
    file_name: str
    category: str
    source_file: str
    source_collection: str = "raw"
    page_number: int = Field(ge=1)
    table_index: int = Field(ge=1)
    row_count: int = Field(ge=0)
    col_count: int = Field(ge=0)
    bbox: list[float] | None = None
    header_names: list[str | None] = Field(default_factory=list)
    has_merged_cells: bool = False
    rows: list[list[str | None]] = Field(default_factory=list)
    extraction_status: str = "extracted"
    issues: list[str] = Field(default_factory=list)


class ExtractedPDFTables(BaseModel):
    """All extracted tables for a single PDF document."""

    document_id: str
    file_name: str
    category: str
    source_file: str
    source_collection: str = "raw"
    total_pages: int = Field(ge=0)
    tables_detected: int = Field(ge=0)
    tables_requiring_review: int = Field(ge=0)
    extraction_status: str = "success"
    error: str | None = None
    failed_pages: list[dict] = Field(default_factory=list)
    tables: list[ExtractedTableRecord] = Field(default_factory=list)


MAX_VECTOR_DRAWINGS_FOR_FULL_PATH_SCAN = 30000
MAX_VECTOR_DRAWINGS_FOR_LAYOUT_ESCALATION = 5000


def _assess_raw_table(
    rows: list[list[str | None]],
    settings: Settings,
) -> tuple[bool, str, list[str]]:
    """Inspect raw table rows without modifying cells or guessing missing values."""
    issues: list[str] = []
    if not rows:
        return False, "review_required", ["empty_table_extraction"]

    row_lengths = {len(r) for r in rows}
    if len(row_lengths) > 1:
        issues.append("inconsistent_row_lengths")

    has_merged = any(cell is None for row in rows for cell in row)
    if has_merged:
        issues.append("contains_merged_or_null_cells")

    col_count = max(row_lengths) if row_lengths else 0
    if len(rows) < settings.min_table_rows:
        issues.append("below_min_row_count")
    if col_count < settings.min_table_cols:
        issues.append("single_column_or_narrow_table")

    first_row = rows[0]
    if all(cell is None or not str(cell).strip() for cell in first_row):
        issues.append("empty_first_row_header")

    total_cells = sum(len(r) for r in rows)
    empty_or_null_cells = sum(
        1 for r in rows for c in r if c is None or not str(c).strip()
    )
    if total_cells > 0 and (empty_or_null_cells / total_cells) > 0.65:
        issues.append("high_sparse_or_empty_cell_ratio")

    review_triggers = {
        "empty_table_extraction",
        "inconsistent_row_lengths",
        "empty_first_row_header",
        "high_sparse_or_empty_cell_ratio",
        "single_column_or_narrow_table",
    }
    status = "review_required" if any(i in review_triggers for i in issues) else "extracted"
    return has_merged, status, issues


def _separate_superscript_footnotes_in_table_rows(
    page: Any,
    bbox: list[float] | None,
    raw_rows: list[list[str | None]],
) -> list[list[str | None]]:
    """Separate superscript PDF footnote markers fused onto numeric table cells.

    Uses PyMuPDF span metadata (superscript flag bit 1 and smaller font size)
    inside the table bounding box rather than broad regex replacements so
    legitimate references like "(see section 2.3)" are never modified.
    """
    if not bbox or len(bbox) != 4 or not raw_rows:
        return raw_rows

    clip = pymupdf.Rect(bbox[0], bbox[1], bbox[2], bbox[3])
    text_dict = page.get_text("dict", clip=clip) or {}
    replacements: dict[str, str] = {}

    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if len(spans) < 2:
                continue
            for idx in range(len(spans) - 1):
                base = spans[idx]
                sup = spans[idx + 1]
                base_text = (base.get("text") or "").strip()
                sup_text = (sup.get("text") or "").strip()
                is_superscript = bool(int(sup.get("flags", 0)) & 1)
                smaller_font = (
                    float(sup.get("size", 0.0)) < float(base.get("size", 0.0)) * 0.8
                )
                # Only split numeric value spans directly followed by superscript "N)".
                if (
                    (is_superscript or smaller_font)
                    and re.fullmatch(r"\d+(?:[.,]\d+)?", base_text)
                    and re.fullmatch(r"\d+\)", sup_text)
                ):
                    replacements[f"{base_text}{sup_text}"] = f"{base_text} [fn {sup_text}]"

    if not replacements:
        return raw_rows

    cleaned_rows: list[list[str | None]] = []
    for row in raw_rows:
        new_row: list[str | None] = []
        for cell in row:
            if not isinstance(cell, str):
                new_row.append(cell)
                continue
            updated_cell = cell
            for fused, separated in replacements.items():
                if fused in updated_cell:
                    updated_cell = updated_cell.replace(fused, separated)
            new_row.append(updated_cell)
        cleaned_rows.append(new_row)
    return cleaned_rows


def extract_tables_from_pdf(
    doc_info: DiscoveredDocument,
    settings: Settings,
    page_range: tuple[int, int] | None = None,
) -> ExtractedPDFTables:
    """Extract tables page by page from a PDF using PyMuPDF find_tables."""
    extracted_tables: list[ExtractedTableRecord] = []
    failed_pages: list[dict] = []
    tables_requiring_review = 0

    try:
        with open_pdf_document(doc_info.absolute_path) as doc:
            total_pages = doc.page_count
            start_idx, end_idx = page_range if page_range is not None else (0, total_pages)
            start_idx = max(0, start_idx)
            end_idx = min(total_pages, end_idx)
            for page_idx in range(start_idx, end_idx):
                page_number = page_idx + 1
                try:
                    page = doc[page_idx]
                    drawings_count = len(page.get_drawings())
                    if drawings_count > MAX_VECTOR_DRAWINGS_FOR_FULL_PATH_SCAN:
                        logger.info(
                            "Dense vector CAD page (%s p.%d, %d drawings); skipping vector table scan and flagging for review.",
                            doc_info.file_name,
                            page_number,
                            drawings_count,
                        )
                        failed_pages.append(
                            {
                                "page_number": page_number,
                                "error": (
                                    f"DenseVectorCADPage: skipped table scan "
                                    f"({drawings_count} vector drawings > {MAX_VECTOR_DRAWINGS_FOR_FULL_PATH_SCAN})"
                                ),
                            }
                        )
                        continue

                    finder = page.find_tables(use_layout=False)
                    page_tables = getattr(finder, "tables", []) or []

                    # Escalate to layout-guided table detection only when line-based
                    # detection fragments a multi-row table into many tiny 1-2 row boxes.
                    if (
                        drawings_count <= MAX_VECTOR_DRAWINGS_FOR_LAYOUT_ESCALATION
                        and len(page_tables) >= 4
                        and sum(1 for tb in page_tables if len(tb.extract() or []) <= 2) >= 4
                    ):
                        finder = page.find_tables(use_layout=True)
                        page_tables = getattr(finder, "tables", []) or []

                    for t_idx, tab in enumerate(page_tables, start=1):
                        raw_rows: list[list[str | None]] = tab.extract() or []
                        row_count = len(raw_rows)
                        col_count = (
                            max((len(r) for r in raw_rows), default=0)
                            if raw_rows
                            else int(getattr(tab, "col_count", 0) or 0)
                        )
                        header_obj = getattr(tab, "header", None)
                        header_names = (
                            list(getattr(header_obj, "names", []) or [])
                            if header_obj is not None
                            else []
                        )
                        bbox_raw = getattr(tab, "bbox", None)
                        bbox = [round(float(x), 2) for x in bbox_raw] if bbox_raw else None

                        raw_rows = _separate_superscript_footnotes_in_table_rows(
                            page=page,
                            bbox=bbox,
                            raw_rows=raw_rows,
                        )

                        has_merged, status, issues = _assess_raw_table(raw_rows, settings)
                        if status == "review_required":
                            tables_requiring_review += 1

                        extracted_tables.append(
                            ExtractedTableRecord(
                                table_id=f"{doc_info.document_id}__p{page_number}_t{t_idx}",
                                document_id=doc_info.document_id,
                                file_name=doc_info.file_name,
                                category=doc_info.category,
                                source_file=doc_info.source_file,
                                source_collection=doc_info.source_collection,
                                page_number=page_number,
                                table_index=t_idx,
                                row_count=row_count,
                                col_count=col_count,
                                bbox=bbox,
                                header_names=header_names,
                                has_merged_cells=has_merged,
                                rows=raw_rows,
                                extraction_status=status,
                                issues=issues,
                            )
                        )
                except Exception as page_exc:
                    logger.warning(
                        "Failed extracting tables from %s page %d: %s",
                        doc_info.file_name,
                        page_number,
                        page_exc,
                    )
                    failed_pages.append(
                        {
                            "page_number": page_number,
                            "error": f"{type(page_exc).__name__}: {page_exc}",
                        }
                    )

            extraction_status = "success" if not failed_pages else "partial_errors"
            return ExtractedPDFTables(
                document_id=doc_info.document_id,
                file_name=doc_info.file_name,
                category=doc_info.category,
                source_file=doc_info.source_file,
                source_collection=doc_info.source_collection,
                total_pages=total_pages,
                tables_detected=len(extracted_tables),
                tables_requiring_review=tables_requiring_review,
                extraction_status=extraction_status,
                failed_pages=failed_pages,
                tables=extracted_tables,
            )
    except (PDFLoadError, Exception) as exc:
        logger.error("Document-level table extraction failed for %s: %s", doc_info.file_name, exc)
        return ExtractedPDFTables(
            document_id=doc_info.document_id,
            file_name=doc_info.file_name,
            category=doc_info.category,
            source_file=doc_info.source_file,
            source_collection=doc_info.source_collection,
            total_pages=doc_info.page_count or 0,
            tables_detected=0,
            tables_requiring_review=0,
            extraction_status="failed",
            error=f"{type(exc).__name__}: {exc}",
            failed_pages=[],
            tables=[],
        )


def save_extracted_tables(result: ExtractedPDFTables, output_dir: Path) -> Path:
    """Persist extracted document tables JSON to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{result.document_id}_tables.json"
    out_path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def extract_tables_chunk_worker(
    doc_payload: dict,
    start_idx: int,
    end_idx: int,
) -> dict:
    """Importable worker entrypoint for parallel page-range table extraction."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from backend.app.config import get_settings

    settings = get_settings()
    doc_info = DiscoveredDocument.model_validate(doc_payload)
    partial = extract_tables_from_pdf(
        doc_info=doc_info,
        settings=settings,
        page_range=(start_idx, end_idx),
    )
    return partial.model_dump(mode="json")
