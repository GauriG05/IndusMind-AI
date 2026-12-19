"""Deep-dive inspection for OCR need, RM6 CAD pages 19-20, and actual text removals."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.cleaning.text_cleaner import (
    clean_page_text,
    detect_repeated_headers_footers,
)
from backend.app.core.config import get_settings

TECH_OR_SAFETY_RE = re.compile(
    r"(?:\b(?:danger|warning|caution|notice|important|safety|hazard|lubricat\w*|grease|torque|interval|fault|troubleshoot\w*|install\w*|maint\w*|oil|bearing|insulation|voltage|current|temperature|pressure)\b"
    r"|°C|°F|\bkW\b|\bMW\b|\bkVA\b|\bHz\b|\bbar\b|\bMPa\b|\brpm\b|r/min|\bkg\b|\bNm\b|≤|≥)",
    re.IGNORECASE,
)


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


def main() -> int:
    settings = get_settings()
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
