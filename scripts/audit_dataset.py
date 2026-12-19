"""Comprehensive non-destructive data quality audit for IndusMind AI."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings

TECH_OR_SAFETY_RE = re.compile(
    r"(?:\b(?:danger|warning|caution|notice|important|safety|hazard|lubricat\w*|grease|torque|interval|fault|troubleshoot\w*|install\w*|maint\w*|oil|bearing|insulation|voltage|current|temperature|pressure)\b"
    r"|°C|°F|\bkW\b|\bMW\b|\bkVA\b|\bHz\b|\bbar\b|\bMPa\b|\brpm\b|r/min|\bkg\b|\bNm\b|≤|≥)",
    re.IGNORECASE,
)


def _audit_tables(settings) -> dict:
    rev_path = settings.validated_dir / "review_required_tables.jsonl"
    val_path = settings.validated_dir / "validated_tables.jsonl"
    rev_tables = [json.loads(l) for l in rev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_tables = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Load raw tables for original header_names / bbox diagnostics
    raw_by_id = {}
    for tf in settings.tables_dir.glob("*_tables.json"):
        payload = json.loads(tf.read_text(encoding="utf-8"))
        for t in payload.get("tables", []):
            raw_by_id[t["table_id"]] = t

    categories: dict[str, list[dict]] = defaultdict(list)

    for tab in rev_tables:
        tid = tab["table_id"]
        reasons = set(tab.get("review_reasons", []))
        headers = tab.get("headers", [])
        rows = tab.get("rows", [])
        raw = raw_by_id.get(tid, {})
        bbox = raw.get("bbox")
        col_count = len(headers) if headers else (max((len(r) for r in rows), default=0))
        row_count = len(rows)

        # Heuristic audit classification
        if "all_cells_empty" in reasons or "inconsistent_column_counts" in reasons:
            bucket = "genuine_extraction_errors"
        elif any(
            r in reasons
            for r in (
                "mixed_decimal_separators_in_column",
                "mixed_decimal_separators_in_table",
                "spaced_numeric_punctuation",
                "suspicious_ocr_digit_characters",
            )
        ):
            bucket = "numeric_formatting_anomalies"
        elif "header_only_or_single_row_table" in reasons or "single_column_table" in reasons:
            # 0 data rows or 1-column boxes are typically callout/diagram frames or TOC/caption boxes
            bucket = "false_positive_tables"
        elif "high_sparse_cell_ratio" in reasons and row_count <= 3 and col_count >= 4:
            bucket = "false_positive_tables"
        elif reasons.issubset({"incomplete_or_multi_row_header", "merged_or_null_cells_detected"}):
            # Distinguish multi-row header vs merged body cells
            body_nulls = sum(1 for r in rows for c in r if c is None)
            # Check if row 0 has None (horizontal colspan) and row 1 looks like sub-headers
            has_header_nulls = any(c is None or c == "" for c in headers)
            if body_nulls == 0 and has_header_nulls:
                bucket = "valid_multi_row_headers"
            elif row_count >= 2 and body_nulls > 0:
                # Check if row 1 is subheader (making header_nulls + subheader) vs body grouped cells
                first_body_empty_ratio = (
                    sum(1 for c in rows[0] if c is None or c == "") / max(1, len(rows[0]))
                    if rows
                    else 0
                )
                remaining_body_nulls = sum(1 for r in rows[1:] for c in r if c is None)
                if remaining_body_nulls == 0 and has_header_nulls:
                    bucket = "valid_multi_row_headers"
                else:
                    bucket = "valid_merged_cells"
            else:
                bucket = "valid_multi_row_headers"
        else:
            bucket = "tables_requiring_visual_inspection"

        categories[bucket].append(
            {
                "table_id": tid,
                "document_id": tab["document_id"],
                "file_name": raw.get("file_name", tab["document_name"]),
                "page_number": tab["page_number"],
                "row_count": row_count,
                "col_count": col_count,
                "review_reasons": tab["review_reasons"],
                "headers_sample": headers[:6],
                "first_row_sample": rows[0][:6] if rows else [],
                "bbox": bbox,
            }
        )

    # Also check validated_tables for any hidden false positives (e.g., dot-leader TOCs, "b" icon glyphs, 1-char headers)
    suspect_validated = []
    for tab in val_tables:
        headers_str = " ".join(str(h or "") for h in tab["headers"])
        rows = tab.get("rows", [])
        # Detect dot leaders (....) or icon bullet glyphs ('b', 'n', 'l')
        if "...." in headers_str or any(
            str(c or "").strip() in {"b", "n", "l", "•", "ü"} for r in rows for c in r
        ):
            suspect_validated.append(
                {
                    "table_id": tab["table_id"],
                    "document_id": tab["document_id"],
                    "page_number": tab["page_number"],
                    "headers": tab["headers"],
                    "first_row": rows[0] if rows else [],
                    "issue": "toc_dot_leader_or_icon_glyph",
                }
            )

    return {
        "total_review_required_tables": len(rev_tables),
        "category_counts": {k: len(v) for k, v in sorted(categories.items())},
        "samples_per_category": {k: v[:10] for k, v in categories.items()},
        "full_categorization": {k: [x["table_id"] for x in v] for k, v in categories.items()},
        "suspect_currently_validated_tables_count": len(suspect_validated),
        "suspect_currently_validated_samples": suspect_validated[:15],
    }


def _audit_scanned_pages(settings) -> list[dict]:
    rev_path = settings.validated_dir / "review_required_text.jsonl"
    rev_text = [json.loads(l) for l in rev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    scanned = [r for r in rev_text if "suspected_scanned_image" in r.get("review_reasons", [])]

    doc_paths = {
        f"{p.parent.name}__{p.stem}": p
        for p in list(settings.raw_data_dir.rglob("*.pdf")) + list(settings.external_manuals_dir.rglob("*.pdf"))
    }
    # Map document_id -> source_file
    findings = []
    for rec in scanned:
        pdf_path = settings.project_root / rec["source_file"]
        pno = rec["page_number"]
        with pymupdf.open(pdf_path) as doc:
            page = doc[pno - 1]
            page_area = abs(page.rect.width * page.rect.height) or 1.0
            raw_text = (page.get_text("text") or "").strip()
            imgs = page.get_images(full=True)
            img_infos = []
            max_img_coverage = 0.0
            for img in imgs:
                xref = img[0]
                rects = page.get_image_rects(xref)
                for r in rects:
                    cov = abs(r.width * r.height) / page_area
                    max_img_coverage = max(max_img_coverage, cov)
                img_infos.append({"xref": xref, "width": img[2], "height": img[3]})
            drawings = len(page.get_drawings())

        findings.append(
            {
                "document_id": rec["document_id"],
                "source_file": rec["source_file"],
                "page_number": pno,
                "raw_char_count": len(raw_text),
                "raw_text_preview": raw_text[:200],
                "cleaned_content_preview": rec["content"][:200],
                "image_count": len(imgs),
                "max_image_page_coverage_ratio": round(max_img_coverage, 3),
                "image_dimensions": [(i["width"], i["height"]) for i in img_infos[:5]],
                "vector_drawings": drawings,
            }
        )
    return findings


def _audit_rm6_cad_pages(settings) -> list[dict]:
    rm6_path = settings.raw_data_dir / "switchgear" / "Schneider_RM6_Switchgear_Installation_Manual.pdf"
    cad_pages = [10, 14, 19, 20, 33, 68, 69, 71, 103]
    results = []
    with pymupdf.open(rm6_path) as doc:
        for pno in cad_pages:
            page = doc[pno - 1]
            raw_text = (page.get_text("text") or "").strip()
            blocks = page.get_text("blocks")
            text_blocks = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
            imgs = len(page.get_images(full=False))
            drawings = len(page.get_drawings())
            # Safe paths=[] check via find_tables(use_layout=False, paths=[]) takes 0s and never touches vector edges
            # Also check how many lines look tabular vs short dimension callouts
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            results.append(
                {
                    "page_number": pno,
                    "vector_drawings": drawings,
                    "image_count": imgs,
                    "text_char_count": len(raw_text),
                    "text_block_count": len(text_blocks),
                    "line_count": len(lines),
                    "sample_lines": lines[:20],
                }
            )
    return results


def _audit_cleaned_text(settings) -> dict:
    removed_counter: Counter[str] = Counter()
    suspicious_removals: list[dict] = []
    empty_after_cleaning_pages: list[dict] = []

    for ext_file in sorted(settings.extracted_dir.glob("*.json")):
        doc_id = ext_file.stem
        cleaned_file = settings.cleaned_dir / f"{doc_id}_text_cleaned.json"
        ext_doc = json.loads(ext_file.read_text(encoding="utf-8"))
        cleaned_pages = json.loads(cleaned_file.read_text(encoding="utf-8"))

        ext_by_page = {p["page_number"]: p for p in ext_doc["pages"]}
        for cpage in cleaned_pages:
            pno = cpage["page_number"]
            epage = ext_by_page[pno]
            # Look up removed headers/footers by re-running or comparing line loss
            raw_lines = [ln.strip() for ln in (epage.get("text") or "").splitlines() if ln.strip()]
            cleaned_text = cpage.get("content", "")
            for ln in raw_lines[:2] + raw_lines[-2:]:
                collapsed = re.sub(r"\s+", " ", ln)
                if collapsed and collapsed not in re.sub(r"\s+", " ", cleaned_text):
                    removed_counter[collapsed] += 1
                    if TECH_OR_SAFETY_RE.search(collapsed) or len(collapsed) > 95:
                        suspicious_removals.append(
                            {
                                "document_id": doc_id,
                                "page_number": pno,
                                "removed_line": collapsed,
                                "reason": "matched_tech_or_safety_or_long_line",
                            }
                        )
            if "empty_after_cleaning" in cpage.get("review_reasons", []):
                empty_after_cleaning_pages.append(
                    {
                        "document_id": doc_id,
                        "page_number": pno,
                        "raw_text": (epage.get("text") or "").strip()[:300],
                    }
                )

    return {
        "top_30_removed_edge_lines": removed_counter.most_common(30),
        "suspicious_removals_count": len(suspicious_removals),
        "suspicious_removals_samples": suspicious_removals[:40],
        "empty_after_cleaning_count": len(empty_after_cleaning_pages),
        "empty_after_cleaning_pages": empty_after_cleaning_pages,
    }


def main() -> int:
    settings = get_settings()
    findings = {
        "table_audit": _audit_tables(settings),
        "scanned_pages_audit": _audit_scanned_pages(settings),
        "rm6_cad_pages_audit": _audit_rm6_cad_pages(settings),
        "cleaned_text_audit": _audit_cleaned_text(settings),
    }
    out_path = settings.reports_dir / "audit_findings.json"
    out_path.write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Table audit category counts:", findings["table_audit"]["category_counts"])
    print("Suspect validated tables:", findings["table_audit"]["suspect_currently_validated_tables_count"])
    print("Scanned pages inspected:", len(findings["scanned_pages_audit"]))
    print("RM6 CAD pages inspected:", len(findings["rm6_cad_pages_audit"]))
    print("Suspicious text removals:", findings["cleaned_text_audit"]["suspicious_removals_count"])
    print("Empty after cleaning:", findings["cleaned_text_audit"]["empty_after_cleaning_count"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
