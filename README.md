# IndusMind AI — Industrial Document Processing & Chunking Pipeline

Data engineering and document-preparation foundation for **IndusMind AI**, converting heterogeneous industrial equipment manuals (motors, pumps, transformers, switchgear, and automation catalogs) into cleaned, quality-validated, metadata-rich, offset-traceable text chunks.

> **Current Scope:** Dataset discovery, PDF text and table extraction, OCR/table supplement recovery, technical text and table cleaning, automated quality validation, recursive boundary-aware text chunking, and automated verification tests.  
> Embeddings, vector databases, retrieval pipelines, reranking, and LLM generation are **not** implemented in this stage.

---

## Problem Statement

Industrial equipment manuals contain multi-column layouts, safety warnings (`DANGER`/`WARNING`/`CAUTION`), dense specification tables, technical units (`°C`, `MPa`, `kW`, `rpm`, `±`, `≤`, `≥`), part numbers, scanned pages, and repeated headers/footers. Naive extraction or fixed-size slicing drops provenance, breaks units/tables, or loses exact source traceability. This repository implements a reproducible, audit-verified pipeline up through validated, page-wise recursive text chunking.

---

## Architecture & Processing Workflow

```text
Raw & External PDFs (13 manuals)
        │
        ▼
[1] Discovery & Inventory      (scripts/discover_datasets.py, scripts/inventory_data.py)
        │
        ▼
[2] PDF Text & Table Extraction (scripts/process_pdfs.py)
        │  └─ Optional Supplement Recovery (scripts/recover_supplements.py)
        ▼
[3] Cleaning & Quality Validation (scripts/validate_dataset.py -> backend/app/main.py)
        │  ├─ data/processed/cleaned/
        │  ├─ data/processed/validated/validated_text.jsonl   (1,151 pages)
        │  └─ data/processed/validated/validated_tables.jsonl (111 clean tables)
        ▼
[4] Page-wise Recursive Chunking (scripts/chunk_documents.py)
        │  └─ data/processed/chunks/recursive_text_chunks.jsonl (3,108 chunks)
        ▼
[5] Full-Dataset Chunk Audit    (scripts/validate_chunks.py)
```

---

## Project Structure

```text
IndusMind AI/
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py                      # Cleaning, supplement overlay & validation orchestrator
│       ├── core/
│       │   └── config.py                # Centralized Pydantic + dotenv configuration
│       ├── utils/
│       │   └── logger.py                # Consistent application logger
│       ├── ingestion/
│       │   └── document_loader.py       # Recursive file/PDF discovery & inventory helpers
│       ├── pdf/
│       │   ├── pdf_loader.py            # Safe PyMuPDF loading & metadata inspection
│       │   ├── text_extractor.py        # Page-by-page text & scan-detection extractor
│       │   └── table_extractor.py       # Raw PyMuPDF table extraction preserving None/spans
│       ├── cleaning/
│       │   ├── metadata_cleaner.py      # Canonical category & provenance normalization
│       │   ├── text_cleaner.py          # Technical-unit-safe cleaning & boilerplate removal
│       │   ├── table_cleaner.py         # Alignment-safe table cleaning & anomaly flagging
│       │   └── quality_validator.py     # Dataset validation & JSON/Markdown report builder
│       └── chunking/
│           └── text_chunker.py          # Page-wise recursive chunker with exact source offsets
├── data/
│   ├── raw/                             # Original manufacturer PDFs (gitignored — proprietary)
│   ├── external/                        # Public-domain manual & CC BY/Apache datasets (gitignored)
│   ├── processed/
│   │   ├── extracted/                   # Page-level extracted text JSON per PDF
│   │   ├── tables/                      # Raw extracted tables JSON per PDF
│   │   ├── tables_supplemental/         # Recovered supplemental table extractions
│   │   ├── ocr_supplements/             # Local RapidOCR recovery supplements (3 pages)
│   │   ├── cleaned/                     # Cleaned per-document & combined JSON/JSONL records
│   │   ├── validated/                   # Validated & review-flagged JSON/JSONL datasets
│   │   └── chunks/                      # recursive_text_chunks.jsonl, sample & baseline
│   └── reports/                         # 6 summary reports tracked; detailed audit JSONs & Phase 1 snapshot gitignored
├── scripts/
│   ├── discover_datasets.py             # External dataset cataloging & downloading
│   ├── inventory_data.py                # Recursive inventory of raw & external files
│   ├── process_pdfs.py                  # Text & table extraction runner
│   ├── recover_supplements.py           # Supplement recovery helper
│   ├── validate_dataset.py              # Cleaning, validation & report runner
│   ├── audit_dataset.py                 # Dataset quality deep audit
│   ├── audit_deep_dive.py               # Targeted extraction anomaly audit
│   ├── generate_audit_report.py         # Generates data/reports/audit_report.{json,md}
│   ├── chunk_documents.py               # Recursive text chunking runner (--limit / --all)
│   ├── validate_chunks.py               # Full-dataset chunk integrity & offset auditor
│   ├── analyze_chunk_quality.py         # Short-chunk distribution diagnostic
│   ├── inspect_chunking.py              # Single-page chunking spot-checker
│   ├── inspect_small_chunk_neighbors.py # Short first-chunk overlap inspector
│   └── find_longest_pages.py            # Longest validated page inspector
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_text_extraction.py
│   ├── test_table_extraction.py
│   ├── test_data_cleaning.py
│   └── test_text_chunking.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technology Stack

- **Language:** Python 3.12+
- **PDF & Table Extraction:** `pymupdf` (`>=1.24.0`)
- **Data Validation & Schemas:** `pydantic` (`>=2.7.0`)
- **Tabular Inventory & Utilities:** `pandas` (`>=2.2.0`), `python-dotenv` (`>=1.0.1`), `requests` (`>=2.31.0`)
- **Testing:** `pytest` (`>=8.2.0`)

---

## Dataset Sources & Licensing

| Collection | Location | Contents | License / Handling |
| --- | --- | --- | --- |
| Raw Industrial Manuals | `data/raw/` | 12 manufacturer PDFs (ABB, Siemens, Nidec Leroy-Somer, WEG, Grundfos, KSB, Schneider Electric) | **Manufacturer Proprietary** — kept local only (excluded from Git; review required before redistribution) |
| External Public Manual | `data/external/manuals/motors/` | DOE *Motor and Drive System Sourcebook* | U.S. Government Public Domain (`17 U.S.C. 105`) |
| Predictive Maintenance CSVs | `data/external/datasets/predictive_maintenance/` | AI4I 2020 (UCI), Ball Bearing Vibration (Zenodo), CIRA Centrifugal Pump (Zenodo) | `CC BY 4.0` (excluded from Git; cataloged in `data/reports/dataset_discovery.json`) |
| External Technical QA Dataset | `data/external/datasets/evaluation_qa/` | `nvidia/TechQA-RAG-Eval` (`train.json`) | `Apache-2.0` (kept locally only; **not** used in this phase) |

---

## Pipeline Stages & Verified Metrics

### PDF Extraction, Cleaning & Validation
Verified from `data/reports/quality_report.json` / `quality_report.md`:
- **PDFs discovered & processed:** `13` (`12` raw + `1` external public-domain manual)
- **Total pages:** `1,185`
- **Pages with extracted text:** `1,156` (`29` empty pages)
- **OCR-recovered pages (local RapidOCR):** `3`
- **Diagram / non-prose pages flagged:** `4`
- **Validated pages (`validated_text.jsonl`):** **`1,151`** (`34` pages flagged for review)
- **Tables detected:** `539` (`111` validated clean, `428` routed to manual review including `90` isolated false positives)
- **Boilerplate headers/footers removed:** `1,916` (safety keywords `DANGER`/`WARNING`/`CAUTION`/`NOTICE`/`SAFETY`/`IMPORTANT` and short diagram callouts protected)

### Recursive, Boundary-Aware Text Chunking
Implemented in `backend/app/chunking/text_chunker.py` and executed via `scripts/chunk_documents.py --all`:
- **Unit:** Characters (deterministic, zero external tokenizer dependency)
- **Boundary priority (`SEPARATORS`):** `\n\n` → `\n` → `. ` → `? ` → `! ` → `" "` → `""` (character fallback)
- **Configuration:**
  - `chunk_size`: **`1,200`** characters (maximum final size including overlap)
  - `overlap`: **`200`** characters (extended backward in source coordinates so every chunk stays contiguous with the original page)
  - Internal split target: `source_chunk_size = chunk_size - overlap = 1,000` characters
  - Small-chunk merging: raw segments under `200` characters are merged with adjacent segments on the same page whenever the combined span stays within `1,000` characters
- **Page isolation:** Each validated page is chunked independently; chunks never span PDF page boundaries.
- **Metadata & traceability schema per JSONL record:**
  - `chunk_id` (`{document_id}_page_{page_number}_chunk_{index:03d}`)
  - `document_id`, `document_name`, `category`, `page_number`
  - `content` (exact slice `source_text[char_start:char_end]`)
  - `char_start`, `char_end` (0-based inclusive/exclusive offsets into source page content)
  - Optional pass-through provenance when present: `source_file`, `extraction_method`, `content_type`, `cleaning_status`

### Verified Chunking Metrics (`data/reports/chunking_summary.json` & `scripts/validate_chunks.py`)
- **Pages processed:** **`1,151`** (`0` empty pages)
- **Recursive chunks created:** **`3,108`**
- **Minimum chunk size:** `5` characters
- **Average chunk size:** **`805.11`** characters
- **Maximum chunk size:** **`1,200`** characters
- **Source offsets validated:** **`true`** (100% unique `chunk_id`, exact source text matching, complete page coverage, valid overlap boundaries)
- **Chunks by category:**
  - `motors`: `1,734`
  - `transformers`: `462`
  - `pumps`: `433`
  - `automation`: `322`
  - `switchgear`: `157`
- **Legacy baseline preserved separately:** `data/processed/chunks/text_chunks.jsonl` (`2,575` fixed-size chunks) and `recursive_text_chunks_sample.jsonl` (`5`-page sample).

---

## Installation & Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # optional local path/threshold overrides
```

---

## Commands to Run Scripts & Tests

```powershell
# 1. Discover permitted external datasets and inventory files
.\.venv\Scripts\python.exe scripts/discover_datasets.py
.\.venv\Scripts\python.exe scripts/inventory_data.py

# 2. Extract page text and raw tables from PDFs
.\.venv\Scripts\python.exe scripts/process_pdfs.py

# 3. Clean, validate, and generate quality reports
.\.venv\Scripts\python.exe scripts/validate_dataset.py

# 4. Run recursive chunking (sample of 5 pages by default, or full dataset with --all)
.\.venv\Scripts\python.exe scripts/chunk_documents.py --limit 5
.\.venv\Scripts\python.exe scripts/chunk_documents.py --all

# 5. Validate generated chunks (read-only audit)
.\.venv\Scripts\python.exe scripts/validate_chunks.py

# 6. Run automated test suite
# Offline unit tests (no local PDFs required — 31 tests):
.\.venv\Scripts\python.exe -m pytest -v tests/test_data_cleaning.py tests/test_text_chunking.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_pdf_loader.py tests/test_text_extraction.py tests/test_table_extraction.py -k "missing or corrupt or assessment"

# Full suite (36 tests — requires original PDFs placed locally under data/raw/):
.\.venv\Scripts\python.exe -m pytest -v
```

*(Note: Diagnostic helpers `analyze_chunk_quality.py`, `inspect_chunking.py`, `inspect_small_chunk_neighbors.py`, and `find_longest_pages.py` are also available under `scripts/`.)*

---

## Testing Notes (Local PDFs vs Fresh Clone)

Because proprietary manufacturer PDFs under `data/raw/` are excluded from Git, a fresh clone does **not** include the source documents needed by 5 PDF integration tests:

- **Offline unit tests (31 tests — run on any fresh clone without PDFs):**
  - `tests/test_data_cleaning.py` (all 6 tests)
  - `tests/test_text_chunking.py` (all 21 tests)
  - `tests/test_pdf_loader.py` (`test_open_missing_pdf_raises_pdf_load_error`, `test_open_corrupt_pdf_raises_pdf_load_error` — 2 tests)
  - `tests/test_text_extraction.py` (`test_extract_text_handles_missing_file_gracefully` — 1 test)
  - `tests/test_table_extraction.py` (`test_raw_table_assessment_preserves_none_and_flags_review` — 1 test)
- **PDF-dependent tests (5 tests — require original PDFs locally under `data/raw/`):**
  - `tests/test_pdf_loader.py`: `test_settings_paths_exist_and_resolve`, `test_discover_raw_industrial_pdfs`, `test_inspect_actual_pdf_metadata`
  - `tests/test_text_extraction.py`: `test_extract_text_from_actual_weg_manual`
  - `tests/test_table_extraction.py`: `test_extract_tables_from_actual_grundfos_transport_guide`

On the author's local workspace with all source PDFs present:
- **`pytest -v`:** **`36 passed`**
- **`scripts/validate_chunks.py`:** **`FULL DATASET AUDIT PASSED`**

---

## Known Limitations & Future Scope

### Known Limitations
- Character-based chunking (not tokenizer-aligned to a specific embedding model).
- `section_heading` / `detected_headings` are computed internally during cleaning (`CleanedTextRecord`) but not yet exported into `validated_text.jsonl`.
- `111` validated tables exist in `validated_tables.jsonl`, while `428` tables remain in manual review (multi-row headers, merged/null cells, or formatting anomalies); table serialization/chunking is not yet implemented.
- Some short validated divider/page-label pages (e.g., `5–13` characters) remain preserved verbatim in `validated_text.jsonl` and emit single short chunks.
- Chunks do not cross PDF page boundaries, so sentences spanning two pages are split at the page break.

### Future Scope (Not Implemented Yet)
- Exporting section headings into validated text records for heading-aware chunk metadata.
- Dedicated table serialization/chunking for `validated_tables.jsonl`.
- Optional token-aware sizing and downstream embedding, vector indexing, retrieval, and evaluation stages.
