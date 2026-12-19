"""Tests for text cleaning, table cleaning, metadata preservation, and quality validation."""

from __future__ import annotations

from backend.app.cleaning.quality_validator import validate_dataset
from backend.app.cleaning.table_cleaner import clean_extracted_pdf_tables, clean_single_table
from backend.app.cleaning.text_cleaner import (
    clean_extracted_pdf_text,
    clean_page_text,
    detect_repeated_headers_footers,
)
from backend.app.pdf.table_extractor import ExtractedPDFTables, ExtractedTableRecord
from backend.app.pdf.text_extractor import ExtractedPDFText, PageTextRecord


def test_text_cleaning_preserves_technical_units_symbols_and_warnings() -> None:
    raw = (
        "ABB Motor Manual\r\n"
        "4.1 Operating Conditions\r\n\r\n"
        "Ambient temperature:  -20 °C  to +40 °C (104 °F),  max 1500 rpm / 1500 r/min.\r\n"
        "Rated power ≤ 75 kW, ≥ 400 V, 132 A, pressure < 25 bar (2.5 MPa / 2500000 Pa).\r\n"
        "Weight: 420 kg, shaft 65 mm / 6.5 cm.\r\n"
        "WARNING: Disconnect power before servicing!\r\n"
        "Page 12"
    )
    cleaned, removed, headings, reasons = clean_page_text(
        raw,
        repeated_headers={"abb motor manual"},
        repeated_footers=set(),
    )
    assert "ABB Motor Manual" in removed
    assert "Page 12" in removed
    assert "4.1 Operating Conditions" in headings
    assert "-20 °C to +40 °C (104 °F)" in cleaned
    assert "1500 rpm / 1500 r/min" in cleaned
    assert "≤ 75 kW, ≥ 400 V, 132 A" in cleaned
    assert "< 25 bar" in cleaned and "Pa" in cleaned
    assert "420 kg" in cleaned and "65 mm" in cleaned and "6.5 cm" in cleaned
    assert "WARNING: Disconnect power before servicing!" in cleaned
    assert reasons == []


def test_detect_repeated_headers_and_footers_across_pages() -> None:
    pages = [
        f"SIEMENS SIMOTICS Manual\nSection {i}\nBody content for page {i}.\nConfidential Footer | {i}"
        for i in range(1, 6)
    ]
    headers, footers = detect_repeated_headers_footers(pages)
    assert "siemens simotics manual" in headers
    assert "confidential footer | <NUM>" in footers


def test_table_cleaning_preserves_none_alignment_and_flags_anomalies() -> None:
    raw_table = ExtractedTableRecord(
        table_id="doc1__p5_t1",
        document_id="doc1",
        file_name="Pump_Manual.pdf",
        category="pumps",
        source_file="data/raw/pumps/Pump_Manual.pdf",
        page_number=5,
        table_index=1,
        row_count=4,
        col_count=3,
        has_merged_cells=True,
        rows=[
            ["Parameter", "Min\nValue", "Max\nValue"],
            ["Parameter", "Min\nValue", "Max\nValue"],  # repeated header
            ["Temperature [°C]", "-10.5", "120,5"],  # mixed decimal separators
            ["Pressure [bar]", None, "25"],  # None merged/missing cell preserved
        ],
    )
    cleaned = clean_single_table(
        raw_table=raw_table,
        document_name="Pump Manual",
        category="pumps",
        source_file="data/raw/pumps/Pump_Manual.pdf",
    )
    assert cleaned.headers == ["Parameter", "Min Value", "Max Value"]
    assert cleaned.repeated_header_rows_removed == 1
    assert len(cleaned.rows) == 2
    assert cleaned.rows[1][1] is None  # None not guessed or dropped
    assert cleaned.rows[1][2] == "25"
    assert cleaned.cleaning_status == "review_required"
    assert "merged_or_null_cells_detected" in cleaned.review_reasons
    assert (
        "mixed_decimal_separators_in_column" in cleaned.review_reasons
        or "mixed_decimal_separators_in_table" in cleaned.review_reasons
    )


def test_quality_validation_checks_missing_pages_and_duplicates() -> None:
    extracted_text = ExtractedPDFText(
        document_id="motors__sample__12345678",
        file_name="Sample.pdf",
        category="motors",
        source_file="data/raw/motors/Sample.pdf",
        total_pages=3,
        pages_extracted=2,
        empty_pages_count=0,
        suspected_scanned_pages_count=0,
        failed_pages_count=0,
        pages=[
            PageTextRecord(
                page_number=1,
                text="Rated speed is 1480 rpm at 400 V and 50 Hz.",
                char_count=43,
                word_count=10,
                image_count=0,
            ),
            PageTextRecord(
                page_number=3,
                text="Rated speed is 1480 rpm at 400 V and 50 Hz.",
                char_count=43,
                word_count=10,
                image_count=0,
            ),
        ],
    )
    extracted_tables = ExtractedPDFTables(
        document_id="motors__sample__12345678",
        file_name="Sample.pdf",
        category="motors",
        source_file="data/raw/motors/Sample.pdf",
        total_pages=3,
        tables_detected=1,
        tables_requiring_review=0,
        tables=[
            ExtractedTableRecord(
                table_id="motors__sample__12345678__p1_t1",
                document_id="motors__sample__12345678",
                file_name="Sample.pdf",
                category="motors",
                source_file="data/raw/motors/Sample.pdf",
                page_number=1,
                table_index=1,
                row_count=2,
                col_count=2,
                rows=[["Parameter", "Value"], ["Power [kW]", "15"]],
            )
        ],
    )

    cleaned_pages = clean_extracted_pdf_text(extracted_text)
    cleaned_tables = clean_extracted_pdf_tables(extracted_tables)
    report = validate_dataset(
        total_pdfs_discovered=1,
        extracted_texts=[extracted_text],
        extracted_tables=[extracted_tables],
        cleaned_texts_by_doc={extracted_text.document_id: cleaned_pages},
        cleaned_tables_by_doc={extracted_tables.document_id: cleaned_tables},
    )
    assert report.total_pdfs_processed == 1
    assert report.documents[0].missing_page_numbers == [2]
    assert report.documents[0].duplicate_pages == 1
    assert report.tables_successfully_validated == 1


def test_text_cleaning_protects_diagram_callouts_and_applies_ocr() -> None:
    pages = [
        PageTextRecord(
            page_number=1,
            text="",
            char_count=0,
            word_count=0,
            image_count=1,
            is_empty=True,
            suspected_scanned=True,
            status="suspected_scanned_image",
        ),
        PageTextRecord(
            page_number=2,
            text="x 2\nx 2\n4\n5\n6",
            char_count=13,
            word_count=7,
            image_count=3,
            is_empty=True,
            suspected_scanned=True,
            status="suspected_scanned_image",
        ),
        PageTextRecord(
            page_number=3,
            text="x 2\n7\n8",
            char_count=7,
            word_count=4,
            image_count=2,
            is_empty=True,
            suspected_scanned=True,
            status="suspected_scanned_image",
        ),
        PageTextRecord(
            page_number=4,
            text="x 2\n9\n10",
            char_count=8,
            word_count=4,
            image_count=2,
            is_empty=True,
            suspected_scanned=True,
            status="suspected_scanned_image",
        ),
    ]
    extracted = ExtractedPDFText(
        document_id="motors__ocr_test__00000001",
        file_name="OCR_Test.pdf",
        category="motors",
        source_file="data/raw/motors/OCR_Test.pdf",
        total_pages=4,
        pages_extracted=4,
        empty_pages_count=4,
        suspected_scanned_pages_count=4,
        failed_pages_count=0,
        pages=pages,
    )
    ocr_map = {
        1: {
            "ocr_engine": "rapidocr_onnxruntime",
            "page_classification": "rasterized_front_cover",
            "ocr_text": "INNOMOTICS\nLow Voltage Motors SD",
        }
    }
    cleaned = clean_extracted_pdf_text(extracted, ocr_supplements_by_page=ocr_map)
    assert cleaned[0].cleaning_status == "validated"
    assert cleaned[0].extraction_method == "local_ocr_rapidocr_onnxruntime"
    assert "INNOMOTICS" in cleaned[0].content
    # Diagram quantity 'x 2' and step numbers must not be stripped on sparse diagram pages.
    assert "x 2" in cleaned[1].content
    assert "4" in cleaned[1].content
    assert "illustrated_diagram_page_no_prose" in cleaned[1].review_reasons


def test_table_cleaning_detects_false_positives_split_tokens_and_symbol_typos() -> None:
    toc_raw = ExtractedTableRecord(
        table_id="doc__p2_t1",
        document_id="doc",
        file_name="Manual.pdf",
        category="pumps",
        source_file="data/raw/pumps/Manual.pdf",
        page_number=2,
        table_index=1,
        row_count=3,
        col_count=2,
        rows=[
            ["1", "General....................................................1"],
            ["2", "Safety.....................................................2"],
            ["3", "Installation...............................................5"],
        ],
    )
    toc_cleaned = clean_single_table(toc_raw, "Manual", "pumps", "data/raw/pumps/Manual.pdf")
    assert toc_cleaned.cleaning_status == "review_required"
    assert toc_cleaned.audit_category == "false_positive_tables"
    assert "toc_dot_leader_false_positive" in toc_cleaned.review_reasons

    split_raw = ExtractedTableRecord(
        table_id="doc__p60_t1",
        document_id="doc",
        file_name="Manual.pdf",
        category="pumps",
        source_file="data/raw/pumps/Manual.pdf",
        page_number=60,
        table_index=1,
        row_count=2,
        col_count=4,
        rows=[
            ["Part No.", "Description", "Part No.", "Description"],
            ["102", "Volute casing", "411.01 Joint ring 45", "7.02 Neck ring"],
        ],
    )
    split_cleaned = clean_single_table(split_raw, "Manual", "pumps", "data/raw/pumps/Manual.pdf")
    assert split_cleaned.audit_category == "genuine_extraction_errors"
    assert "split_token_across_columns" in split_cleaned.review_reasons

    typo_raw = ExtractedTableRecord(
        table_id="doc__p103_t1",
        document_id="doc",
        file_name="RM6.pdf",
        category="switchgear",
        source_file="data/raw/switchgear/RM6.pdf",
        page_number=103,
        table_index=1,
        row_count=3,
        col_count=2,
        rows=[
            ["Pressure P", "Status"],
            ["P > 1.08 bar", "OK"],
            ["1.04 bar < P ±1.08 bar", "OK/LOW"],
        ],
    )
    typo_cleaned = clean_single_table(typo_raw, "RM6", "switchgear", "data/raw/switchgear/RM6.pdf")
    assert typo_cleaned.audit_category == "numeric_formatting_anomalies"
    assert "potential_source_pdf_symbol_typo" in typo_cleaned.review_reasons
    assert typo_cleaned.rows[1][0] == "1.04 bar < P ±1.08 bar"  # Preserved verbatim
