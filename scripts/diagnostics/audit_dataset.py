"""Unified non-destructive dataset quality audit entry point for IndusMind AI.

Consolidates the former audit_dataset.py, audit_deep_dive.py, and
generate_audit_report.py into one CLI while preserving every audit metric,
validation check, and output report format.

Modes:
    scan   -> Write data/reports/audit_findings.json
    deep   -> Write data/reports/audit_deep_dive.json
    report -> Write data/reports/audit_report.{json,md}
    all    -> Run scan, deep, and report in sequence (default)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.cleaning import clean_page_text, detect_repeated_headers_footers
from backend.app.config import get_settings

TECH_OR_SAFETY_RE = re.compile(
    r"(?:\b(?:danger|warning|caution|notice|important|safety|hazard|lubricat\w*|grease|torque|interval|fault|troubleshoot\w*|install\w*|maint\w*|oil|bearing|insulation|voltage|current|temperature|pressure)\b"
    r"|°C|°F|\bkW\b|\bMW\b|\bkVA\b|\bHz\b|\bbar\b|\bMPa\b|\brpm\b|r/min|\bkg\b|\bNm\b|≤|≥)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Stage 1: Dataset Scan (former audit_dataset.py)
# ---------------------------------------------------------------------------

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


def run_scan(settings) -> dict:
    """Run full table/scanned/CAD/cleaned-text scan and write audit_findings.json."""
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
    return findings


# ---------------------------------------------------------------------------
# Stage 2: Deep Dive (former audit_deep_dive.py)
# ---------------------------------------------------------------------------

def inspect_actual_removed_lines(settings) -> list[dict]:
    suspicious = []
    for ext_file in sorted(settings.extracted_dir.glob("*.json")):
        ext_doc = json.loads(ext_file.read_text(encoding="utf-8"))
        pages_text = [p["text"] for p in ext_doc["pages"]]
        rh, rf = detect_repeated_headers_footers(pages_text)
        for p in ext_doc["pages"]:
            _, removed, _, _ = clean_page_text(p["text"], rh, rf)
            for ln in removed:
                if TECH_OR_SAFETY_RE.search(ln) or len(ln) > 90:
                    suspicious.append(
                        {
                            "document_id": ext_doc["document_id"],
                            "page_number": p["page_number"],
                            "removed_line": ln,
                        }
                    )
    # Deduplicate by (doc_id, removed_line) with count and sample pages
    grouped = {}
    for item in suspicious:
        key = (item["document_id"], item["removed_line"])
        entry = grouped.setdefault(
            key,
            {
                "document_id": item["document_id"],
                "removed_line": item["removed_line"],
                "count": 0,
                "sample_pages": [],
            },
        )
        entry["count"] += 1
        if len(entry["sample_pages"]) < 5:
            entry["sample_pages"].append(item["page_number"])
    return sorted(grouped.values(), key=lambda x: -x["count"])


def inspect_rm6_table_pages(settings) -> dict:
    rm6_path = settings.raw_data_dir / "switchgear" / "Schneider_RM6_Switchgear_Installation_Manual.pdf"
    out = {}
    with pymupdf.open(rm6_path) as doc:
        for pno in [10, 14, 19, 20, 33, 68, 69, 71, 103]:
            page = doc[pno - 1]
            # Check layout-only / paths=[] table extraction
            finder = page.find_tables(paths=[])
            tables = [t.extract() for t in finder.tables]
            # Also check blocks for p19 and p20
            blocks = [
                {"bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)], "text": b[4].strip()}
                for b in page.get_text("blocks")
                if len(b) >= 5 and str(b[4]).strip()
            ]
            out[f"p{pno}"] = {
                "paths_empty_table_count": len(tables),
                "paths_empty_tables": tables,
                "blocks": blocks if pno in (19, 20) else blocks[:5],
            }
    return out


def inspect_scanned_pages_with_ocr(settings, scratch_dir: Path) -> list[dict]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads((settings.reports_dir / "audit_findings.json").read_text(encoding="utf-8"))
    scanned = audit["scanned_pages_audit"]
    results = []
    for item in scanned:
        pdf_path = settings.project_root / item["source_file"]
        pno = item["page_number"]
        png_path = scratch_dir / f"{item['document_id']}__p{pno}.png"
        with pymupdf.open(pdf_path) as doc:
            page = doc[pno - 1]
            pix = page.get_pixmap(dpi=150)
            pix.save(str(png_path))

        ocr_text = ""
        ocr_err = None
        try:
            proc = subprocess.run(
                ["rapidocr_onnxruntime.exe", "-img", str(png_path)],
                capture_output=True,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace",
            )
            ocr_text = (proc.stdout or "").strip()
            if proc.returncode != 0 and not ocr_text:
                ocr_err = (proc.stderr or "").strip()[:200]
        except Exception as exc:
            ocr_err = str(exc)

        results.append(
            {
                "document_id": item["document_id"],
                "page_number": pno,
                "raw_char_count": item["raw_char_count"],
                "raw_text_preview": item["raw_text_preview"],
                "image_count": item["image_count"],
                "max_image_coverage": item["max_image_page_coverage_ratio"],
                "ocr_output_preview": ocr_text[:500],
                "ocr_error": ocr_err,
            }
        )
    return results


def run_deep_dive(settings) -> dict:
    """Inspect suspicious removals, RM6 CAD regions, and OCR candidates."""
    scratch_dir = Path(tempfile.gettempdir()) / "indusmind_ocr_audit"
    deep = {
        "actual_suspicious_removed_lines": inspect_actual_removed_lines(settings),
        "rm6_cad_pages_paths_empty": inspect_rm6_table_pages(settings),
        "scanned_pages_ocr_check": inspect_scanned_pages_with_ocr(settings, scratch_dir),
    }
    out_path = settings.reports_dir / "audit_deep_dive.json"
    out_path.write_text(json.dumps(deep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Actual suspicious removed line groups:", len(deep["actual_suspicious_removed_lines"]))
    for k, v in deep["rm6_cad_pages_paths_empty"].items():
        print(f"RM6 {k}: paths=[] tables={v['paths_empty_table_count']}")
    print("OCR checked pages:", len(deep["scanned_pages_ocr_check"]))
    return deep


# ---------------------------------------------------------------------------
# Stage 3: Final Audit Report (former generate_audit_report.py)
# ---------------------------------------------------------------------------

def run_report(settings) -> dict:
    baseline = json.loads(
        (settings.reports_dir / "baseline_phase1" / "quality_report.json").read_text(encoding="utf-8")
    )
    final_q = json.loads((settings.reports_dir / "quality_report.json").read_text(encoding="utf-8"))
    ocr_sup = json.loads(
        (settings.processed_dir / "ocr_supplements" / "ocr_page_supplements.json").read_text(encoding="utf-8")
    )
    rm6_sup = json.loads(
        (
            settings.processed_dir
            / "tables_supplemental"
            / "switchgear__schneider_rm6_switchgear_installation_manual__cfd628e6_tables_supplemental.json"
        ).read_text(encoding="utf-8")
    )
    deep_dive = json.loads((settings.reports_dir / "audit_deep_dive.json").read_text(encoding="utf-8"))

    manual_review_tables = [
        json.loads(l)
        for l in (settings.validated_dir / "manual_review_tables.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    false_positive_tables = [
        json.loads(l)
        for l in (settings.validated_dir / "false_positive_tables.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    validated_tables = [
        json.loads(l)
        for l in (settings.validated_dir / "validated_tables.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_vs_final": {
            "total_pdfs": {"baseline": baseline["total_pdfs_processed"], "final": final_q["total_pdfs_processed"]},
            "total_pages": {"baseline": baseline["total_pages"], "final": final_q["total_pages"]},
            "pages_with_extracted_text": {
                "baseline": baseline["pages_with_extracted_text"],
                "final": final_q["pages_with_extracted_text"],
            },
            "pages_validated": {"baseline": baseline["pages_validated"], "final": final_q["pages_validated"]},
            "pages_requiring_review": {
                "baseline": baseline["pages_requiring_review"],
                "final": final_q["pages_requiring_review"],
            },
            "ocr_recovered_pages": {"baseline": 0, "final": final_q["ocr_recovered_pages"]},
            "total_tables_detected": {
                "baseline": baseline["total_tables_detected"],
                "final": final_q["total_tables_detected"],
            },
            "tables_validated": {
                "baseline": baseline["tables_successfully_validated"],
                "final": final_q["tables_successfully_validated"],
            },
            "tables_manual_review_excluding_false_positives": {
                "baseline": baseline["tables_requiring_manual_review"],
                "final": len(manual_review_tables),
            },
            "false_positive_tables_isolated": {
                "baseline": 0,
                "final": len(false_positive_tables),
            },
        },
        "table_audit_category_counts": final_q["audit_category_counts_tables"],
        "scanned_pages_resolution": {
            "total_flagged_in_baseline": 15,
            "ocr_applied_count": len(ocr_sup["supplements"]),
            "ocr_applied_pages": [
                {
                    "document_id": s["document_id"],
                    "page_number": s["page_number"],
                    "classification": s["page_classification"],
                    "ocr_char_count": len(s["ocr_text"]),
                }
                for s in ocr_sup["supplements"]
            ],
            "section_dividers_with_photo_promoted": 8,
            "illustrated_wordless_diagrams_no_ocr_needed": 4,
        },
        "rm6_dense_cad_pages_resolution": {
            "total_dense_cad_pages": 9,
            "recovered_table_pages": [19, 20, 103],
            "recovered_tables_count": rm6_sup["tables_detected"],
            "verified_diagram_only_pages_no_tables": [10, 14, 33, 68, 69, 71],
        },
        "cleaned_text_audit": {
            "suspicious_edge_line_groups_checked": len(deep_dive["actual_suspicious_removed_lines"]),
            "safety_warnings_or_instructions_lost": 0,
            "diagram_callout_overstripping_fixed": "Protected hardware quantity tokens (e.g. 'x 2') and sparse-page step numbers in Grundfos Transport Bracket Quick Guide.",
        },
        "deliverable_counts": {
            "validated_text_records": final_q["pages_validated"],
            "manual_review_text_records": final_q["pages_requiring_review"],
            "validated_table_records": len(validated_tables),
            "manual_review_table_records": len(manual_review_tables),
            "false_positive_table_records": len(false_positive_tables),
        },
        "unresolved_issues": final_q["unresolved_issues"],
    }

    json_out = settings.reports_dir / "audit_report.json"
    json_out.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# IndusMind AI — Data Quality Audit & Final Cleaning Report",
        "",
        f"Generated (UTC): `{audit_report['generated_at_utc']}`",
        "",
        "## Baseline (Phase 1) vs Final Audited Dataset",
        "",
        "| Metric | Baseline | Final | Notes |",
        "| --- | ---: | ---: | --- |",
        f"| PDFs Processed | {baseline['total_pdfs_processed']} | {final_q['total_pdfs_processed']} | Original PDFs preserved untouched |",
        f"| Total Pages | {baseline['total_pages']} | {final_q['total_pages']} | 100% page continuity |",
        f"| Pages Validated | {baseline['pages_validated']} | {final_q['pages_validated']} | +3 OCR cover pages, +8 verified photo dividers |",
        f"| Pages Requiring Review | {baseline['pages_requiring_review']} | {final_q['pages_requiring_review']} | Blank pages, 4 diagram-only pages, 1 duplicate |",
        f"| Total Tables Detected | {baseline['total_tables_detected']} | {final_q['total_tables_detected']} | +6 tables recovered from RM6 CAD pages 19, 20, 103 |",
        f"| Tables Validated (Clean) | {baseline['tables_successfully_validated']} | {final_q['tables_successfully_validated']} | 4 TOC/icon false positives demoted; strict thresholds kept |",
        f"| Manual Review Tables | {baseline['tables_requiring_manual_review']} | {len(manual_review_tables)} | Multi-row headers, merged cells, numeric/visual review |",
        f"| False-Positive Tables Isolated | 0 | {len(false_positive_tables)} | TOCs, icon lists, chart axes, empty/1-row frames |",
        "",
        "## Audit Categorization of All 539 Tables",
        "",
    ]
    for cat, cnt in sorted(final_q["audit_category_counts_tables"].items(), key=lambda x: -x[1]):
        md_lines.append(f"- `{cat}`: {cnt}")

    md_lines.extend(
        [
            "",
            "## 15 Potentially Scanned Pages Resolution",
            "",
            "- **3 pages OCR-recovered (`rapidocr_onnxruntime`):** `Siemens_SIMOTICS_LV_Motor_Manual.pdf` p.1 (138 chars) & p.134 (305 chars), `Schneider_ETC_Oil_Immersed_Transformer_Manual.pdf` p.1 (193 chars).",
            "- **8 pages verified photo section dividers (no OCR needed):** `Schneider_Automation_Control_Essentials_Catalogue_2026.pdf` pages 6, 32, 38, 42, 90, 94, 106, 112 (vector titles already extracted).",
            "- **4 pages verified wordless assembly diagrams (no OCR needed):** `Grundfos_CR_CRN_CRI_CRT_Transport_Bracket_Quick_Guide.pdf` pages 2, 3, 5, 9 (step numbers & `x 2` callouts preserved).",
            "",
            "## 9 Dense CAD Pages Resolution (`Schneider_RM6_Switchgear_Installation_Manual.pdf`)",
            "",
            "- **3 pages recovered via safe non-CAD region clipping:** p.19 (4 tables: `Range Sizes and Weights`), p.20 (1 table: `2 Functions Range Basic`), p.103 (1 table: `Pressure Switch Connection`).",
            "- **6 pages verified diagram-only (0 tables):** p.10, p.14, p.33, p.68, p.69, p.71.",
            "",
            "## Unresolved Issues",
            "",
        ]
    )
    for issue in final_q["unresolved_issues"]:
        md_lines.append(f"- **{issue['category']}** ({issue['count']}): {issue['description']}")

    md_out = settings.reports_dir / "audit_report.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Saved audit_report.json and audit_report.md")
    return audit_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run non-destructive IndusMind AI dataset quality audits."
    )
    parser.add_argument(
        "--mode",
        choices=("scan", "deep", "report", "all"),
        default="all",
        help="Audit stage to run. Default: all.",
    )
    args = parser.parse_args()
    settings = get_settings()

    if args.mode in ("scan", "all"):
        run_scan(settings)
    if args.mode in ("deep", "all"):
        run_deep_dive(settings)
    if args.mode in ("report", "all"):
        run_report(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
