"""Generate a complete recursive inventory of raw and external data files."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.ingestion.document_loader import generate_full_inventory
from backend.app.utils.logger import get_logger

logger = get_logger("indusmind.inventory")


def main() -> int:
    settings = get_settings()
    settings.ensure_directories()

    records = generate_full_inventory(settings)
    serialized = [
        {
            "document_id": rec.document_id,
            "filename": rec.file_name,
            "file_format": rec.file_format,
            "file_size_bytes": rec.file_size_bytes,
            "file_size_mb": round(rec.file_size_bytes / (1024 * 1024), 3),
            "category": rec.category,
            "page_count": rec.page_count,
            "source_folder": rec.source_folder,
            "source_file": rec.source_file,
            "source_collection": rec.source_collection,
        }
        for rec in records
    ]

    format_counts = Counter(item["file_format"] for item in serialized)
    category_counts = Counter(item["category"] for item in serialized)
    collection_counts = Counter(item["source_collection"] for item in serialized)
    total_pdf_pages = sum(item["page_count"] or 0 for item in serialized if item["file_format"] == "PDF")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(serialized),
        "total_size_mb": round(sum(item["file_size_bytes"] for item in serialized) / (1024 * 1024), 3),
        "total_pdf_pages": total_pdf_pages,
        "counts_by_format": dict(format_counts),
        "counts_by_category": dict(category_counts),
        "counts_by_collection": dict(collection_counts),
        "files": serialized,
    }

    json_path = settings.reports_dir / "inventory_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = settings.reports_dir / "inventory_report.csv"
    pd.DataFrame(serialized).to_csv(csv_path, index=False, encoding="utf-8")

    logger.info(
        "Inventory complete: %d files (%.2f MB), %d total PDF pages. Reports saved to %s and %s",
        report["total_files"],
        report["total_size_mb"],
        total_pdf_pages,
        json_path,
        csv_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
