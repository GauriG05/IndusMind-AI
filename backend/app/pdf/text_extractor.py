"""Page-by-page PDF text extraction preserving page numbers and scan diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from backend.app.core.config import Settings
from backend.app.ingestion.document_loader import DiscoveredDocument
from backend.app.pdf.pdf_loader import PDFLoadError, open_pdf_document
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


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
