"""Tests for page-by-page PDF text extraction and JSON serialization."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.core.config import get_settings
from backend.app.ingestion.document_loader import DiscoveredDocument, build_document_id
from backend.app.pdf.text_extractor import (
    ExtractedPDFText,
    extract_text_from_pdf,
    save_extracted_text,
)


def _weg_discovered_doc() -> DiscoveredDocument:
    settings = get_settings()
    pdf_path = settings.raw_data_dir / "motors" / "WEG_Low_High_Voltage_Motors_Manual.pdf"
    return DiscoveredDocument(
        document_id=build_document_id("motors", pdf_path, settings.project_root),
        file_name=pdf_path.name,
        file_format="PDF",
        file_size_bytes=pdf_path.stat().st_size,
        category="motors",
        page_count=2,
        source_folder="data/raw/motors",
        source_file="data/raw/motors/WEG_Low_High_Voltage_Motors_Manual.pdf",
        source_collection="raw",
        absolute_path=pdf_path,
    )


def test_extract_text_from_actual_weg_manual(tmp_path: Path) -> None:
    settings = get_settings()
    doc_info = _weg_discovered_doc()
    result = extract_text_from_pdf(doc_info, settings)

    assert result.extraction_status == "success"
    assert result.total_pages == 2
    assert result.pages_extracted == 2
    assert [p.page_number for p in result.pages] == [1, 2]
    assert all(p.char_count > 100 for p in result.pages)
    assert result.category == "motors"
    assert result.file_name == "WEG_Low_High_Voltage_Motors_Manual.pdf"

    saved_path = save_extracted_text(result, tmp_path)
    assert saved_path.exists()
    reloaded = ExtractedPDFText.model_validate(
        json.loads(saved_path.read_text(encoding="utf-8"))
    )
    assert reloaded.document_id == result.document_id
    assert len(reloaded.pages) == 2


def test_extract_text_handles_missing_file_gracefully(tmp_path: Path) -> None:
    settings = get_settings()
    missing_path = tmp_path / "missing_manual.pdf"
    doc_info = DiscoveredDocument(
        document_id="motors__missing__00000000",
        file_name="missing_manual.pdf",
        file_format="PDF",
        file_size_bytes=0,
        category="motors",
        page_count=0,
        source_folder="data/raw/motors",
        source_file="data/raw/motors/missing_manual.pdf",
        source_collection="raw",
        absolute_path=missing_path,
    )
    result = extract_text_from_pdf(doc_info, settings)
    assert result.extraction_status == "failed"
    assert result.error is not None
    assert result.pages == []
