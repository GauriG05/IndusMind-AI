"""Safe PDF loading and metadata inspection built on PyMuPDF."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pymupdf
from pydantic import BaseModel, Field

from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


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
