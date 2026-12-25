"""End-to-end data ingestion, cleaning, audit overlay, and validation pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from backend.app.cleaning import (
    CleanedTableRecord,
    CleanedTextRecord,
    clean_extracted_pdf_tables,
    clean_extracted_pdf_text,
)
from backend.app.config import Settings, get_logger, get_settings
from backend.app.ingestion import ExtractedPDFTables, ExtractedPDFText, discover_pdfs
from backend.app.validation import (
    DatasetQualityReport,
    save_quality_reports,
    validate_dataset,
)

logger = get_logger(__name__)


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


_NON_SECTION_HEADINGS = frozenset(
    {
        "WARNING",
        "DANGER",
        "CAUTION",
        "NOTICE",
        "IMPORTANT",
        "SAFETY",
        "NOTE",
        "NOTES",
    }
)


def _select_page_section_heading(detected_headings: list[str]) -> str | None:
    """Return the first genuine section heading on a page, ignoring safety labels."""
    for heading in detected_headings:
        cleaned = heading.strip()
        if not cleaned:
            continue
        upper = cleaned.upper().rstrip(":!")
        if upper in _NON_SECTION_HEADINGS or upper.startswith("HAZARD OF "):
            continue
        if len(cleaned) < 3:
            continue
        return cleaned
    return None


def _to_public_text_record(rec: CleanedTextRecord) -> dict:
    return {
        "document_id": rec.document_id,
        "document_name": rec.document_name,
        "category": rec.category,
        "page_number": rec.page_number,
        "content_type": rec.content_type,
        "content": rec.content,
        "source_file": rec.source_file,
        "cleaning_status": rec.cleaning_status,
        "extraction_method": rec.extraction_method,
        "page_classification": rec.page_classification,
        "detected_headings": rec.detected_headings,
        "section_heading": _select_page_section_heading(rec.detected_headings),
        "review_reasons": rec.review_reasons,
        "audit_history": rec.audit_history,
    }


def _to_public_table_record(rec: CleanedTableRecord) -> dict:
    return {
        "table_id": rec.table_id,
        "document_id": rec.document_id,
        "document_name": rec.document_name,
        "category": rec.category,
        "page_number": rec.page_number,
        "content_type": rec.content_type,
        "headers": rec.headers,
        "rows": rec.rows,
        "source_file": rec.source_file,
        "cleaning_status": rec.cleaning_status,
        "audit_category": rec.audit_category,
        "review_reasons": rec.review_reasons,
        "audit_history": rec.audit_history,
    }


def _load_ocr_supplements(cfg: Settings) -> dict[str, dict[int, dict]]:
    sup_path = cfg.processed_dir / "ocr_supplements" / "ocr_page_supplements.json"
    if not sup_path.exists():
        return {}
    payload = json.loads(sup_path.read_text(encoding="utf-8"))
    by_doc: dict[str, dict[int, dict]] = {}
    for item in payload.get("supplements", []):
        by_doc.setdefault(item["document_id"], {})[int(item["page_number"])] = item
    return by_doc


def _load_supplemental_tables(cfg: Settings) -> dict[str, ExtractedPDFTables]:
    sup_dir = cfg.processed_dir / "tables_supplemental"
    if not sup_dir.exists():
        return {}
    result: dict[str, ExtractedPDFTables] = {}
    for sup_file in sorted(sup_dir.glob("*_tables_supplemental.json")):
        payload = json.loads(sup_file.read_text(encoding="utf-8"))
        parsed = ExtractedPDFTables.model_validate(payload)
        result[parsed.document_id] = parsed
    return result


def run_cleaning_and_validation(
    settings: Settings | None = None,
    include_external_manuals: bool = True,
) -> DatasetQualityReport:
    """Clean extracted JSON payloads, apply verified supplements, validate quality, and export JSON/JSONL."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    discovered_pdfs = discover_pdfs(cfg, include_external_manuals=include_external_manuals)
    ocr_supplements = _load_ocr_supplements(cfg)
    table_supplements = _load_supplemental_tables(cfg)

    extracted_texts: list[ExtractedPDFText] = []
    for text_file in sorted(cfg.extracted_dir.glob("*.json")):
        payload = json.loads(text_file.read_text(encoding="utf-8"))
        extracted_texts.append(ExtractedPDFText.model_validate(payload))

    extracted_tables: list[ExtractedPDFTables] = []
    for table_file in sorted(cfg.tables_dir.glob("*_tables.json")):
        payload = json.loads(table_file.read_text(encoding="utf-8"))
        base_doc = ExtractedPDFTables.model_validate(payload)
        sup_doc = table_supplements.get(base_doc.document_id)
        if sup_doc is not None and sup_doc.tables:
            existing_ids = {t.table_id for t in base_doc.tables}
            recovered_pages = {t.page_number for t in sup_doc.tables}
            for sup_tab in sup_doc.tables:
                if sup_tab.table_id not in existing_ids:
                    base_doc.tables.append(sup_tab)
            base_doc.tables.sort(key=lambda t: (t.page_number, t.table_index))
            base_doc.tables_detected = len(base_doc.tables)
            # Re-annotate failed_pages honestly: recovered pages are no longer unextracted,
            # while diagram-only CAD pages are tagged explicitly.
            updated_failed = []
            for fp in base_doc.failed_pages:
                pno = fp.get("page_number")
                if pno in recovered_pages:
                    continue
                updated_failed.append(
                    {
                        "page_number": pno,
                        "status": "cad_diagram_only_verified_no_tables",
                        "error": fp.get("error"),
                    }
                )
            base_doc.failed_pages = updated_failed
            base_doc.tables_requiring_review = sum(
                1 for t in base_doc.tables if t.extraction_status == "review_required"
            )
        extracted_tables.append(base_doc)

    cleaned_texts_by_doc: dict[str, list[CleanedTextRecord]] = {}
    cleaned_tables_by_doc: dict[str, list[CleanedTableRecord]] = {}

    for text_doc in extracted_texts:
        cleaned_pages = clean_extracted_pdf_text(
            text_doc,
            ocr_supplements_by_page=ocr_supplements.get(text_doc.document_id),
        )
        cleaned_texts_by_doc[text_doc.document_id] = cleaned_pages

    for table_doc in extracted_tables:
        cleaned_tabs = clean_extracted_pdf_tables(table_doc)
        cleaned_tables_by_doc[table_doc.document_id] = cleaned_tabs

    report = validate_dataset(
        total_pdfs_discovered=len(discovered_pdfs),
        extracted_texts=extracted_texts,
        extracted_tables=extracted_tables,
        cleaned_texts_by_doc=cleaned_texts_by_doc,
        cleaned_tables_by_doc=cleaned_tables_by_doc,
    )

    all_cleaned_text_dicts: list[dict] = []
    validated_text_dicts: list[dict] = []
    review_text_dicts: list[dict] = []
    for doc_id, pages in cleaned_texts_by_doc.items():
        public_pages = [_to_public_text_record(p) for p in pages]
        all_cleaned_text_dicts.extend(public_pages)
        _write_json(cfg.cleaned_dir / f"{doc_id}_text_cleaned.json", public_pages)
        for rec in public_pages:
            if rec["cleaning_status"] == "validated":
                validated_text_dicts.append(rec)
            else:
                review_text_dicts.append(rec)

    all_cleaned_table_dicts: list[dict] = []
    validated_table_dicts: list[dict] = []
    review_table_dicts: list[dict] = []
    manual_review_table_dicts: list[dict] = []
    false_positive_table_dicts: list[dict] = []
    for doc_id, tabs in cleaned_tables_by_doc.items():
        public_tabs = [_to_public_table_record(t) for t in tabs]
        all_cleaned_table_dicts.extend(public_tabs)
        _write_json(cfg.cleaned_dir / f"{doc_id}_tables_cleaned.json", public_tabs)
        for rec in public_tabs:
            if rec["cleaning_status"] == "validated":
                validated_table_dicts.append(rec)
            else:
                review_table_dicts.append(rec)
                if rec["audit_category"] == "false_positive_tables":
                    false_positive_table_dicts.append(rec)
                else:
                    manual_review_table_dicts.append(rec)

    _write_jsonl(cfg.cleaned_dir / "cleaned_text.jsonl", all_cleaned_text_dicts)
    _write_jsonl(cfg.cleaned_dir / "cleaned_tables.jsonl", all_cleaned_table_dicts)

    _write_jsonl(cfg.validated_dir / "validated_text.jsonl", validated_text_dicts)
    _write_json(cfg.validated_dir / "validated_text.json", validated_text_dicts)
    _write_jsonl(cfg.validated_dir / "validated_tables.jsonl", validated_table_dicts)
    _write_json(cfg.validated_dir / "validated_tables.json", validated_table_dicts)

    _write_jsonl(cfg.validated_dir / "review_required_text.jsonl", review_text_dicts)
    _write_jsonl(cfg.validated_dir / "manual_review_text.jsonl", review_text_dicts)
    _write_jsonl(cfg.validated_dir / "review_required_tables.jsonl", review_table_dicts)
    _write_jsonl(cfg.validated_dir / "manual_review_tables.jsonl", manual_review_table_dicts)
    _write_jsonl(cfg.validated_dir / "false_positive_tables.jsonl", false_positive_table_dicts)

    save_quality_reports(report, cfg.reports_dir)
    logger.info(
        "Cleaning & validation complete: %d/%d pages validated, %d/%d tables validated (%d manual review, %d false positives isolated).",
        report.pages_validated,
        report.total_pages,
        report.tables_successfully_validated,
        report.total_tables_detected,
        len(manual_review_table_dicts),
        len(false_positive_table_dicts),
    )
    return report
