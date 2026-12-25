"""Run PDF text and table extraction across all discovered industrial PDFs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# Limit BLAS/OpenMP threads per worker process so parallel PDF table workers
# do not compete for the same CPU cores and slow each other down.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.ingestion import DiscoveredDocument, discover_pdfs
from backend.app.ingestion import (
    ExtractedPDFTables,
    extract_tables_chunk_worker,
    save_extracted_tables,
)
from backend.app.ingestion import (
    ExtractedPDFText,
    extract_text_from_pdf,
    save_extracted_text,
)
from backend.app.config import get_logger

logger = get_logger("indusmind.process_pdfs")


def run_extraction(
    include_external_manuals: bool = True,
    limit: int | None = None,
    pattern: str | None = None,
    workers: int | None = None,
    chunk_pages: int = 10,
    skip_existing: bool = False,
) -> dict:
    """Extract text and tables for all discovered PDFs and return a summary."""
    settings = get_settings()
    settings.ensure_directories()

    pdfs = discover_pdfs(settings, include_external_manuals=include_external_manuals)
    if pattern:
        pdfs = [d for d in pdfs if pattern.lower() in d.file_name.lower()]
    if limit is not None:
        pdfs = pdfs[:limit]

    # Process smaller documents first so fast documents complete immediately.
    pdfs.sort(key=lambda d: d.page_count or 0)

    max_workers = workers or min(4, max(2, (os.cpu_count() or 4) // 3))
    logger.info(
        "Discovered %d PDF documents (%d total pages). Workers=%d, chunk_pages=%d, skip_existing=%s.",
        len(pdfs),
        sum(d.page_count or 0 for d in pdfs),
        max_workers,
        chunk_pages,
        skip_existing,
    )

    t_start = time.perf_counter()
    text_results: dict[str, ExtractedPDFText] = {}
    text_paths: dict[str, Path] = {}

    # Stage 1: Page-by-page text extraction (fast across all PDFs).
    for idx, doc_info in enumerate(pdfs, start=1):
        out_text = settings.extracted_dir / f"{doc_info.document_id}.json"
        if skip_existing and out_text.exists():
            text_res = ExtractedPDFText.model_validate(
                json.loads(out_text.read_text(encoding="utf-8"))
            )
            text_results[doc_info.document_id] = text_res
            text_paths[doc_info.document_id] = out_text
            continue
        t0 = time.perf_counter()
        text_res = extract_text_from_pdf(doc_info, settings)
        text_path = save_extracted_text(text_res, settings.extracted_dir)
        text_results[doc_info.document_id] = text_res
        text_paths[doc_info.document_id] = text_path
        logger.info(
            "[Text %d/%d] %s | pages=%d | empty=%d | scanned=%d | %.2fs",
            idx,
            len(pdfs),
            doc_info.file_name,
            text_res.total_pages,
            text_res.empty_pages_count,
            text_res.suspected_scanned_pages_count,
            time.perf_counter() - t0,
        )

    # Stage 2: Parallel page-chunk table extraction with incremental per-document saves.
    chunk_jobs: list[tuple[str, dict, int, int]] = []
    doc_lookup: dict[str, DiscoveredDocument] = {d.document_id: d for d in pdfs}
    expected_chunks_by_doc: dict[str, int] = {}
    partial_by_doc: dict[str, list[ExtractedPDFTables]] = {}
    final_table_results: dict[str, ExtractedPDFTables] = {}
    final_table_paths: dict[str, Path] = {}

    for doc_info in pdfs:
        doc_id = doc_info.document_id
        out_tables = settings.tables_dir / f"{doc_id}_tables.json"
        if skip_existing and out_tables.exists():
            loaded = ExtractedPDFTables.model_validate(
                json.loads(out_tables.read_text(encoding="utf-8"))
            )
            final_table_results[doc_id] = loaded
            final_table_paths[doc_id] = out_tables
            logger.info("Skipping existing tables for %s (%d tables).", doc_info.file_name, loaded.tables_detected)
            continue

        total = text_results[doc_id].total_pages or (doc_info.page_count or 0)
        doc_payload = doc_info.model_dump(mode="json")
        partial_by_doc[doc_id] = []
        if total <= 0:
            chunk_jobs.append((doc_id, doc_payload, 0, 0))
            expected_chunks_by_doc[doc_id] = 1
            continue
        doc_chunks = 0
        for start_idx in range(0, total, chunk_pages):
            end_idx = min(total, start_idx + chunk_pages)
            chunk_jobs.append((doc_id, doc_payload, start_idx, end_idx))
            doc_chunks += 1
        expected_chunks_by_doc[doc_id] = doc_chunks

    def _finalize_document(doc_id: str) -> None:
        doc_info = doc_lookup[doc_id]
        text_res = text_results[doc_id]
        parts = partial_by_doc[doc_id]
        merged_tables = []
        merged_failed_pages = []
        doc_errors = []
        for part in parts:
            merged_tables.extend(part.tables)
            merged_failed_pages.extend(part.failed_pages)
            if part.error:
                doc_errors.append(part.error)

        merged_tables.sort(key=lambda t: (t.page_number, t.table_index))
        merged_failed_pages.sort(key=lambda f: f.get("page_number", 0))
        tables_requiring_review = sum(
            1 for t in merged_tables if t.extraction_status == "review_required"
        )
        if text_res.extraction_status == "failed" and doc_errors:
            tab_status = "failed"
        elif merged_failed_pages or doc_errors:
            tab_status = "partial_errors"
        else:
            tab_status = "success"

        merged_result = ExtractedPDFTables(
            document_id=doc_id,
            file_name=doc_info.file_name,
            category=doc_info.category,
            source_file=doc_info.source_file,
            source_collection=doc_info.source_collection,
            total_pages=text_res.total_pages,
            tables_detected=len(merged_tables),
            tables_requiring_review=tables_requiring_review,
            extraction_status=tab_status,
            error="; ".join(doc_errors) if doc_errors else None,
            failed_pages=merged_failed_pages,
            tables=merged_tables,
        )
        tables_path = save_extracted_tables(merged_result, settings.tables_dir)
        final_table_results[doc_id] = merged_result
        final_table_paths[doc_id] = tables_path
        logger.info(
            "[Doc Complete] %s | pages=%d | tables=%d (review=%d)",
            doc_info.file_name,
            text_res.total_pages,
            merged_result.tables_detected,
            merged_result.tables_requiring_review,
        )

    if chunk_jobs:
        logger.info("Scheduled %d table-extraction chunks.", len(chunk_jobs))
        completed_chunks = 0
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(extract_tables_chunk_worker, payload, s, e): (doc_id, s, e)
                for doc_id, payload, s, e in chunk_jobs
            }
            for future in as_completed(future_map):
                doc_id, s, e = future_map[future]
                completed_chunks += 1
                try:
                    part = ExtractedPDFTables.model_validate(future.result())
                except Exception as exc:
                    logger.error("Chunk failed for %s (%d-%d): %s", doc_id, s, e, exc)
                    doc_info = doc_lookup[doc_id]
                    part = ExtractedPDFTables(
                        document_id=doc_id,
                        file_name=doc_info.file_name,
                        category=doc_info.category,
                        source_file=doc_info.source_file,
                        source_collection=doc_info.source_collection,
                        total_pages=text_results[doc_id].total_pages,
                        tables_detected=0,
                        tables_requiring_review=0,
                        extraction_status="partial_errors",
                        error=f"WorkerError: {exc}",
                        failed_pages=[
                            {"page_number": p + 1, "error": str(exc)}
                            for p in range(s, e)
                        ],
                        tables=[],
                    )
                partial_by_doc[doc_id].append(part)
                logger.info(
                    "Chunk %d/%d finished: %s pages %d-%d (tables=%d, %.1fs elapsed)",
                    completed_chunks,
                    len(chunk_jobs),
                    doc_lookup[doc_id].file_name,
                    s + 1,
                    e,
                    part.tables_detected,
                    time.perf_counter() - t_start,
                )
                if len(partial_by_doc[doc_id]) == expected_chunks_by_doc[doc_id]:
                    _finalize_document(doc_id)

    summary_docs = []
    for doc_info in pdfs:
        doc_id = doc_info.document_id
        text_res = text_results[doc_id]
        merged_result = final_table_results[doc_id]
        tables_path = final_table_paths[doc_id]
        summary_docs.append(
            {
                "document_id": doc_id,
                "file_name": doc_info.file_name,
                "category": doc_info.category,
                "source_collection": doc_info.source_collection,
                "total_pages": text_res.total_pages,
                "text_extraction_status": text_res.extraction_status,
                "empty_pages_count": text_res.empty_pages_count,
                "suspected_scanned_pages_count": text_res.suspected_scanned_pages_count,
                "failed_text_pages_count": text_res.failed_pages_count,
                "tables_detected": merged_result.tables_detected,
                "tables_requiring_review": merged_result.tables_requiring_review,
                "table_extraction_status": merged_result.extraction_status,
                "extracted_text_file": text_paths[doc_id].relative_to(settings.project_root).as_posix(),
                "extracted_tables_file": tables_path.relative_to(settings.project_root).as_posix(),
            }
        )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pdfs_processed": len(summary_docs),
        "total_elapsed_seconds": total_elapsed,
        "documents": summary_docs,
    }
    summary_path = settings.reports_dir / "extraction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Extraction complete in %.2fs. Summary saved to %s", total_elapsed, summary_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract text and tables from industrial PDFs.")
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Process only PDFs under data/raw (exclude data/external/manuals).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of PDFs to process.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Optional filename substring filter.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes for table extraction.",
    )
    parser.add_argument(
        "--chunk-pages",
        type=int,
        default=10,
        help="Pages per worker chunk for parallel table extraction.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip documents whose extracted JSON files already exist.",
    )
    args = parser.parse_args()
    run_extraction(
        include_external_manuals=not args.raw_only,
        limit=args.limit,
        pattern=args.pattern,
        workers=args.workers,
        chunk_pages=args.chunk_pages,
        skip_existing=args.skip_existing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
