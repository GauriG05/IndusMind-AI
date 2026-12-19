"""Tests for project configuration, PDF discovery, and PDF loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import Settings, get_settings
from backend.app.ingestion.document_loader import discover_pdfs
from backend.app.pdf.pdf_loader import PDFLoadError, inspect_pdf_metadata, open_pdf_document


def test_settings_paths_exist_and_resolve() -> None:
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.project_root.exists()
    assert settings.raw_data_dir.exists()
    assert settings.extracted_dir.name == "extracted"
    assert settings.tables_dir.name == "tables"
    assert settings.cleaned_dir.name == "cleaned"
    assert settings.validated_dir.name == "validated"
    assert settings.reports_dir.name == "reports"


def test_discover_raw_industrial_pdfs() -> None:
    settings = get_settings()
    pdfs = discover_pdfs(settings, include_external_manuals=False)
    assert len(pdfs) >= 12
    categories = {d.category for d in pdfs}
    assert {"motors", "pumps", "transformers", "switchgear", "automation"}.issubset(categories)
    for doc in pdfs:
        assert doc.file_name.lower().endswith(".pdf")
        assert doc.page_count is not None and doc.page_count >= 1
        assert doc.source_file.startswith("data/raw/")


def test_inspect_actual_pdf_metadata() -> None:
    settings = get_settings()
    weg_pdf = settings.raw_data_dir / "motors" / "WEG_Low_High_Voltage_Motors_Manual.pdf"
    assert weg_pdf.exists()
    meta = inspect_pdf_metadata(weg_pdf)
    assert meta.file_name == "WEG_Low_High_Voltage_Motors_Manual.pdf"
    assert meta.page_count == 2
    assert meta.file_size_bytes > 0


def test_open_missing_pdf_raises_pdf_load_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(PDFLoadError):
        with open_pdf_document(missing):
            pass


def test_open_corrupt_pdf_raises_pdf_load_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf file")
    with pytest.raises(PDFLoadError):
        with open_pdf_document(bad_pdf):
            pass
