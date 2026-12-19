"""Generate final before/after audit report comparing Phase-1 baseline and audited dataset."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings


def main() -> int:
    settings = get_settings()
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
