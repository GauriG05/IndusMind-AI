"""Run data cleaning, quality validation, and report generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.main import run_cleaning_and_validation
from backend.app.utils.logger import get_logger

logger = get_logger("indusmind.validate_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and validate extracted PDF datasets.")
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Count only raw PDFs as discovered (exclude external manuals).",
    )
    args = parser.parse_args()

    settings = get_settings()
    report = run_cleaning_and_validation(
        settings=settings,
        include_external_manuals=not args.raw_only,
    )
    logger.info(
        "Quality report saved under %s | PDFs=%d/%d | Pages=%d | Tables=%d",
        settings.reports_dir,
        report.total_pdfs_processed,
        report.total_pdfs_discovered,
        report.total_pages,
        report.total_tables_detected,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
