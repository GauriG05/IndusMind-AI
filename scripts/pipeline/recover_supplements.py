"""Snapshot baseline Phase-1 reports and generate non-destructive OCR & RM6 table supplements."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.ingestion import DiscoveredDocument, discover_pdfs
from backend.app.ingestion import ExtractedPDFTables, ExtractedTableRecord, _assess_raw_table
from backend.app.config import get_logger

logger = get_logger("indusmind.recover_supplements")


def archive_baseline_reports(settings) -> None:
    archive_dir = settings.reports_dir / "baseline_phase1"
    if archive_dir.exists():
        logger.info("Baseline Phase-1 archive already exists at %s; preserving it.", archive_dir)
        return
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("quality_report.json", "quality_report.md", "extraction_summary.json"):
        src = settings.reports_dir / fname
        if src.exists():
            shutil.copy2(src, archive_dir / fname)
            logger.info("Archived baseline report: %s", archive_dir / fname)


def _run_rapidocr_on_image(img_path: Path, min_score: float = 0.75) -> tuple[str, list[dict]]:
    """Run local RapidOCR CLI on one rendered page image and return filtered text.

    RapidOCR writes detected boxes as a Python list literal after the log marker
    `` - RapidOCR - INFO: `` where each entry is ``[bbox, text, confidence]``.
    """
    proc = subprocess.run(
        ["rapidocr_onnxruntime.exe", "-img", str(img_path)],
        capture_output=True,
        text=True,
        timeout=60,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        logger.warning(
            "RapidOCR exited with code %d on %s: %s",
            proc.returncode,
            img_path.name,
            (proc.stderr or "").strip()[:200],
        )

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    lines_out: list[str] = []
    items_meta: list[dict] = []
    for log_line in combined.splitlines():
        if " - RapidOCR - INFO: " not in log_line:
            continue
        payload_str = log_line.split(" - RapidOCR - INFO: ", 1)[1].strip()
        try:
            parsed = ast.literal_eval(payload_str)
        except (ValueError, SyntaxError) as exc:
            logger.debug("Skipping non-list RapidOCR log line for %s: %s", img_path.name, exc)
            continue
        if not isinstance(parsed, list):
            continue
        for entry in parsed:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            _, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
            if text and score >= min_score:
                lines_out.append(text)
                items_meta.append({"text": text, "confidence": round(score, 4)})
    return "\n".join(lines_out), items_meta


def generate_ocr_supplements(settings) -> Path:
    """Run local OCR only on the 3 genuinely rasterized cover pages."""
    ocr_targets = [
        ("motors__siemens_simotics_lv_motor_manual__2f9212ac", 1, "rasterized_front_cover"),
        ("motors__siemens_simotics_lv_motor_manual__2f9212ac", 134, "rasterized_back_cover"),
        ("transformers__schneider_etc_oil_immersed_transformer_manual__31139bfc", 1, "rasterized_front_cover"),
    ]
    pdfs_by_id = {d.document_id: d for d in discover_pdfs(settings, include_external_manuals=True)}
    sup_dir = settings.processed_dir / "ocr_supplements"
    sup_dir.mkdir(parents=True, exist_ok=True)
    out_path = sup_dir / "ocr_page_supplements.json"
    if out_path.exists():
        logger.info("OCR supplements already exist at %s; reusing.", out_path)
        return out_path
    tmp_img_dir = sup_dir / "_rendered_tmp"
    tmp_img_dir.mkdir(parents=True, exist_ok=True)

    supplements = []
    for doc_id, pno, reason in ocr_targets:
        doc_info = pdfs_by_id[doc_id]
        img_path = tmp_img_dir / f"{doc_id}__p{pno}.png"
        with pymupdf.open(doc_info.absolute_path) as doc:
            doc[pno - 1].get_pixmap(dpi=200).save(str(img_path))
        ocr_text, items = _run_rapidocr_on_image(img_path, min_score=0.75)
        img_path.unlink(missing_ok=True)
        supplements.append(
            {
                "document_id": doc_id,
                "file_name": doc_info.file_name,
                "page_number": pno,
                "page_classification": reason,
                "ocr_engine": "rapidocr_onnxruntime",
                "ocr_text": ocr_text,
                "ocr_items": items,
            }
        )
        logger.info("OCR recovered %d chars on %s p.%d", len(ocr_text), doc_info.file_name, pno)

    shutil.rmtree(tmp_img_dir, ignore_errors=True)
    out_path = sup_dir / "ocr_page_supplements.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "supplements": supplements,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return out_path


def generate_rm6_table_supplements(settings) -> Path:
    """Safely extract verified technical tables from non-CAD regions of RM6 pages 19, 20, and 103."""
    rm6_id = "switchgear__schneider_rm6_switchgear_installation_manual__cfd628e6"
    doc_info: DiscoveredDocument = next(
        d for d in discover_pdfs(settings, include_external_manuals=True) if d.document_id == rm6_id
    )
    # Verified non-CAD bounding regions containing tables (excluding top schematic drawings)
    page_clips = {
        19: (295.0, 720.0),
        20: (275.0, 440.0),
        103: (605.0, 760.0),
    }

    recovered_tables: list[ExtractedTableRecord] = []
    with pymupdf.open(doc_info.absolute_path) as doc:
        for pno, (y0, y1) in page_clips.items():
            page = doc[pno - 1]
            r = page.rect
            clip = pymupdf.Rect(r.x0, y0, r.x1, y1)
            # Only pass vector paths strictly inside the table clip region
            drawings = [
                d for d in page.get_drawings()
                if d["rect"].y0 >= (y0 - 5) and d["rect"].y1 <= (y1 + 5)
            ]
            finder = page.find_tables(use_layout=False, clip=clip, paths=drawings)
            for t_idx, tab in enumerate(getattr(finder, "tables", []) or [], start=1):
                raw_rows = tab.extract() or []
                row_count = len(raw_rows)
                col_count = max((len(row) for row in raw_rows), default=0)
                header_obj = getattr(tab, "header", None)
                header_names = list(getattr(header_obj, "names", []) or []) if header_obj else []
                bbox_raw = getattr(tab, "bbox", None)
                bbox = [round(float(x), 2) for x in bbox_raw] if bbox_raw else None
                has_merged, status, issues = _assess_raw_table(raw_rows, settings)
                issues.append("recovered_from_dense_cad_page_via_clip")
                recovered_tables.append(
                    ExtractedTableRecord(
                        table_id=f"{rm6_id}__p{pno}_t{t_idx}",
                        document_id=rm6_id,
                        file_name=doc_info.file_name,
                        category=doc_info.category,
                        source_file=doc_info.source_file,
                        source_collection=doc_info.source_collection,
                        page_number=pno,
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
            logger.info("Recovered %d tables on RM6 p.%d", len(getattr(finder, "tables", []) or []), pno)

    sup_dir = settings.processed_dir / "tables_supplemental"
    sup_dir.mkdir(parents=True, exist_ok=True)
    payload = ExtractedPDFTables(
        document_id=rm6_id,
        file_name=doc_info.file_name,
        category=doc_info.category,
        source_file=doc_info.source_file,
        source_collection=doc_info.source_collection,
        total_pages=doc_info.page_count or 120,
        tables_detected=len(recovered_tables),
        tables_requiring_review=sum(1 for t in recovered_tables if t.extraction_status == "review_required"),
        extraction_status="success",
        failed_pages=[],
        tables=recovered_tables,
    )
    out_path = sup_dir / f"{rm6_id}_tables_supplemental.json"
    out_path.write_text(json.dumps(payload.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main() -> int:
    settings = get_settings()
    archive_baseline_reports(settings)
    generate_ocr_supplements(settings)
    generate_rm6_table_supplements(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
