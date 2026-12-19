"""Structured PDF table extraction preserving raw cells, None spans, and review flags."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from backend.app.core.config import Settings
from backend.app.ingestion.document_loader import DiscoveredDocument
from backend.app.pdf.pdf_loader import PDFLoadError, open_pdf_document
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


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

    from backend.app.core.config import get_settings

    settings = get_settings()
    doc_info = DiscoveredDocument.model_validate(doc_payload)
    partial = extract_tables_from_pdf(
        doc_info=doc_info,
        settings=settings,
        page_range=(start_idx, end_idx),
    )
    return partial.model_dump(mode="json")
