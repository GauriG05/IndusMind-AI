"""Tests for PDF table extraction preserving structure, None cells, and page numbers."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.core.config import get_settings
from backend.app.ingestion.document_loader import DiscoveredDocument, build_document_id
from backend.app.pdf.table_extractor import (
    ExtractedPDFTables,
    _assess_raw_table,
    extract_tables_from_pdf,
    save_extracted_tables,
)


def test_extract_tables_from_actual_grundfos_transport_guide(tmp_path: Path) -> None:
    settings = get_settings()
    pdf_path = (
        settings.raw_data_dir
        / "pumps"
        / "Grundfos_CR_CRN_CRI_CRT_Transport_Bracket_Quick_Guide.pdf"
    )
    assert pdf_path.exists()
    doc_info = DiscoveredDocument(
        document_id=build_document_id("pumps", pdf_path, settings.project_root),
        file_name=pdf_path.name,
        file_format="PDF",
        file_size_bytes=pdf_path.stat().st_size,
        category="pumps",
        page_count=11,
        source_folder="data/raw/pumps",
        source_file="data/raw/pumps/Grundfos_CR_CRN_CRI_CRT_Transport_Bracket_Quick_Guide.pdf",
        source_collection="raw",
        absolute_path=pdf_path,
    )

    result = extract_tables_from_pdf(doc_info, settings)
    assert result.extraction_status == "success"
    assert result.total_pages == 11
    assert result.document_id == doc_info.document_id
    assert result.category == "pumps"

    saved_path = save_extracted_tables(result, tmp_path)
    assert saved_path.exists()
    reloaded = ExtractedPDFTables.model_validate(
        json.loads(saved_path.read_text(encoding="utf-8"))
    )
    assert reloaded.tables_detected == result.tables_detected


def test_raw_table_assessment_preserves_none_and_flags_review() -> None:
    settings = get_settings()
    rows = [
        ["Flange DN [mm]", "Cast iron", None],
        [None, "Force Y [N]", "Force Z [N]"],
        ["25/32", "338", "394"],
    ]
    has_merged, status, issues = _assess_raw_table(rows, settings)
    assert has_merged is True
    assert "contains_merged_or_null_cells" in issues
    # Multi-row header still has valid non-empty row 0 and consistent column count.
    assert status == "extracted"

    broken_rows = [
        [None, None, None],
        ["A", "1"],
    ]
    _, broken_status, broken_issues = _assess_raw_table(broken_rows, settings)
    assert broken_status == "review_required"
    assert "inconsistent_row_lengths" in broken_issues
    assert "empty_first_row_header" in broken_issues
