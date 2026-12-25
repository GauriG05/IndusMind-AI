# IndusMind AI

IndusMind AI is an industrial document intelligence project designed to process technical manuals (motors, pumps, transformers, switchgear, and automation catalogs) and prepare reliable, traceable chunks for future retrieval-augmented generation (RAG).

---

## 1. Problem Being Solved

Industrial manuals mix multi-column text, safety warnings (`DANGER`, `WARNING`, `CAUTION`), specification tables, units (`°C`, `MPa`, `kW`, `rpm`, `≤`, `≥`), part numbers, scanned covers, and repeated headers/footers. Extracting and splitting them naively breaks specifications, loses page provenance, or turns warnings into noisy headers. This repository builds a clean, testable data-preparation pipeline that preserves technical meaning and exact source offsets.

---

## 2. What Is Currently Implemented

**Implemented and tested (through chunking & indexing preparation):**
- Dataset discovery and file inventory (`13` PDFs: `12` raw manufacturer manuals + `1` DOE public-domain manual)
- Page-by-page PDF text extraction and structured table extraction with PyMuPDF (`1,185` pages, `539` tables)
- Non-destructive local RapidOCR recovery for `3` rasterized cover pages + RM6 CAD table recovery supplements
- Technical-unit-safe text cleaning, metadata normalization, and alignment-safe table cleaning
- Automated quality validation and reporting (`1,151` validated pages, `111` validated clean tables)
- Section-heading export (`detected_headings` and filtered `section_heading`, excluding warning banners)
- Page-wise recursive text chunking (`chunk_size=1200`, `overlap=200`, second-pass tiny-chunk merging, boilerplate flagging)
- Structured Markdown table chunking with repeated headers and contiguous row coverage
- Unified indexing-ready output (`data/processed/chunks/indexing_chunks.jsonl`: **`2,998`** unique chunks = `2,864` text + `134` table)
- `43` passing automated tests across `6` test files

**Experimental (isolated, not imported by the application):**
- `experiments/embedding_prototype/` preserves an early lazy-loaded `Qwen/Qwen3-Embedding-0.6B` smoke test. **BGE-M3** remains the finalized embedding model for IndusMind AI.

**Not implemented yet:**
- Production BGE-M3 embeddings, Qdrant Cloud indexing, hybrid retrieval, BGE Reranker v2 M3, Gemini API generation, LangGraph orchestration, RAGAS evaluation, FastAPI API, MongoDB Atlas persistence, Docker deployment, and Next.js frontend.

---

## 3. Architecture Diagram

```text
[Implemented]
  Raw & External PDFs (13 manuals)
           │
           ▼
  Ingestion (backend/app/ingestion.py)
  ├─ Document discovery & ID generation
  ├─ PyMuPDF page-by-page text & scan detection
  └─ PyMuPDF table extraction (preserves None cells)
           │
           ▼  (+ RapidOCR cover & RM6 table supplements)
  Cleaning & Validation (cleaning.py, validation.py, main.py)
  ├─ Metadata, text & table cleaning (protects units & warnings)
  ├─ Heading export (detected_headings + section_heading)
  └─ validated_text.jsonl (1,151 pages) & validated_tables.jsonl (111 tables)
           │
           ▼
  Chunking (backend/app/chunking.py)
  ├─ Recursive text chunks (2,875 total, 2,864 index-eligible)
  ├─ Structured table chunks (134 total, headers repeated)
  └─ indexing_chunks.jsonl (2,998 unique chunks ready for embeddings)

[Planned — Not Implemented Yet]
  indexing_chunks.jsonl ─► BGE-M3 Embeddings ─► Qdrant Cloud
                                                     │
  User ─► Next.js UI ─► FastAPI ─► Hybrid Retrieval + BGE Reranker ─► Gemini API (LangGraph)
                                   └─ MongoDB Atlas & RAGAS Evaluation
```

---

## 4. Folder Structure

```text
IndusMind AI/
├── backend/
│   ├── __init__.py
│   └── app/
│       ├── __init__.py
│       ├── config.py          # Environment settings, paths & shared logger
│       ├── ingestion.py       # Discovery, safe PDF loading, text & table extraction
│       ├── cleaning.py        # Metadata normalization, text cleaning & table cleaning
│       ├── validation.py      # Dataset quality validation & report generation
│       ├── chunking.py        # Recursive text chunking & Markdown table chunking
│       └── main.py            # Cleaning, supplement overlay & validation workflow
├── scripts/
│   ├── pipeline/              # Core runnable pipeline commands
│   │   ├── discover_datasets.py
│   │   ├── inventory_data.py
│   │   ├── process_pdfs.py
│   │   ├── recover_supplements.py
│   │   ├── validate_dataset.py
│   │   ├── chunk_documents.py
│   │   └── validate_chunks.py
│   └── diagnostics/           # Audit and inspection helpers
│       ├── audit_dataset.py   # Unified audit CLI (--mode scan|deep|report|all)
│       ├── analyze_chunk_quality.py
│       ├── inspect_chunking.py
│       ├── inspect_small_chunk_neighbors.py
│       └── find_longest_pages.py
├── experiments/
│   └── embedding_prototype/   # Isolated experimental Qwen3 test (not used by app)
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_text_extraction.py
│   ├── test_table_extraction.py
│   ├── test_data_cleaning.py
│   ├── test_text_chunking.py
│   └── test_indexing_preparation.py
├── data/
│   ├── raw/                   # Original manufacturer PDFs (gitignored)
│   ├── external/              # Public-domain manual & CC BY/Apache datasets (gitignored)
│   ├── processed/             # Extracted, cleaned, validated & chunk outputs (gitignored)
│   └── reports/               # 6 summary reports tracked; detailed/baseline reports local
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Technology Stack

| Layer | Technology | Status |
| --- | --- | --- |
| Language | Python 3.12 | Implemented |
| PDF & Table Processing | PyMuPDF | Implemented |
| OCR | RapidOCR (`rapidocr_onnxruntime.exe` CLI) | Partially implemented (3 cover supplements) |
| Schemas & Config | Pydantic, `python-dotenv`, `pandas`, `requests` | Implemented |
| Chunking | Custom Python recursive text & Markdown table chunker | Implemented |
| Testing | Pytest | Implemented |
| Backend API | FastAPI | Planned |
| Operational Database | MongoDB Atlas | Planned |
| Vector Database | Qdrant Cloud | Planned |
| Embeddings | BGE-M3 | Planned |
| Retrieval | Dense + sparse hybrid retrieval | Planned |
| Reranking | BGE Reranker v2 M3 | Planned |
| LLM & Orchestration | Gemini API, LangGraph | Planned |
| Evaluation | RAGAS | Planned |
| Containerization | Docker | Planned |
| Frontend | Next.js, TypeScript, Tailwind CSS | Planned |

---

## 6. Installation & Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # optional path/threshold overrides
```

No API keys or cloud services are required to run the currently implemented pipeline.

---

## 7. Pipeline Execution Commands

```powershell
# 1. Discover permitted external datasets & build file inventory
.\.venv\Scripts\python.exe scripts/pipeline/discover_datasets.py
.\.venv\Scripts\python.exe scripts/pipeline/inventory_data.py

# 2. Extract page text and raw tables from PDFs
.\.venv\Scripts\python.exe scripts/pipeline/process_pdfs.py

# 3. Clean, overlay supplements, validate & generate quality reports
.\.venv\Scripts\python.exe scripts/pipeline/validate_dataset.py

# 4. Generate heading-aware recursive text chunks, table chunks & indexing_chunks.jsonl
.\.venv\Scripts\python.exe scripts/pipeline/chunk_documents.py --limit 5
.\.venv\Scripts\python.exe scripts/pipeline/chunk_documents.py --all

# 5. Validate text, table & unified indexing chunks (read-only)
.\.venv\Scripts\python.exe scripts/pipeline/validate_chunks.py

# 6. Run dataset quality audit (scan | deep | report | all)
.\.venv\Scripts\python.exe scripts/diagnostics/audit_dataset.py --mode report
```

---

## 8. Testing Commands

```powershell
# Offline unit tests (no local PDFs required — 38 tests if generated chunks exist, 37 if skipped):
.\.venv\Scripts\python.exe -m pytest -v tests/test_data_cleaning.py tests/test_text_chunking.py tests/test_indexing_preparation.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_pdf_loader.py tests/test_text_extraction.py tests/test_table_extraction.py -k "missing or corrupt or assessment"

# Full suite (43 tests — requires original PDFs locally under data/raw/):
.\.venv\Scripts\python.exe -m pytest -v
```

> Five integration tests (`test_settings_paths_exist_and_resolve`, `test_discover_raw_industrial_pdfs`, `test_inspect_actual_pdf_metadata`, `test_extract_text_from_actual_weg_manual`, and `test_extract_tables_from_actual_grundfos_transport_guide`) require the local manufacturer PDFs under `data/raw/`, which are excluded from Git.

---

## 9. Verified Pipeline Metrics

- **PDFs processed:** `13` (`1,185` total pages; `3` OCR-recovered cover pages)
- **Validated text pages:** `1,151` (`828` with `detected_headings`, `767` with filtered `section_heading`)
- **Validated clean tables:** `111` (out of `539` detected; `90` false positives isolated, `338` manual review)
- **Recursive text chunks:** `2,875` (`min=5`, `max=1,200`, `avg=863.54` chars; `1,724/1,724` exact `200`-char overlaps; `98.0%` with `section_heading`; `11` pure boilerplate labels flagged `index_eligible=False`)
- **Structured table chunks:** `134` (`min=265`, `max=1,205`, `avg=718.10` chars; `100%` row coverage; headers repeated on every split part; `97.8%` with `section_heading`)
- **Unified indexing dataset (`indexing_chunks.jsonl`):** **`2,998` chunks** (`2,864` text + `134` table, all unique IDs)

---

## 10. Dataset & Licensing Information

- **`data/raw/` (`12` PDFs):** Manufacturer proprietary manuals (ABB, Siemens, Nidec Leroy-Somer, WEG, Grundfos, KSB, Schneider Electric). Excluded from Git — review licensing before redistribution.
- **`data/external/manuals/motors/`:** DOE *Motor and Drive System Sourcebook* (U.S. Government Public Domain, `17 U.S.C. 105`).
- **`data/external/datasets/predictive_maintenance/`:** AI4I 2020, Ball Bearing Vibration, and CIRA Pump CSVs (`CC BY 4.0`, excluded from Git).
- **`data/external/datasets/evaluation_qa/`:** `nvidia/TechQA-RAG-Eval` (`Apache-2.0`, kept local, unused in current stage).
- **`data/processed/`:** Local generated outputs (excluded from Git).

---

## 11. Current Limitations

- OCR relies on the host `rapidocr_onnxruntime.exe` CLI (not declared in `requirements.txt`) for `3` cover pages.
- `428` non-validated tables (multi-row headers, merged cells, or false positives) are excluded from `table_chunks.jsonl`.
- One single table row exceeds `1,200` chars by `5` characters (`1,205` chars) and is preserved intact (`oversized_single_row=True`).
- Text chunking uses characters rather than BGE-M3 tokens.
- Acronym-only uppercase lines (e.g., `TVSS`) can occasionally be picked as inherited `section_heading`.

---

## 12. Future Roadmap

1. Generate **BGE-M3** embeddings from `data/processed/chunks/indexing_chunks.jsonl`
2. Index vectors and metadata in **Qdrant Cloud**
3. Build dense + sparse hybrid retrieval with **BGE Reranker v2 M3**
4. Wire **Gemini API** generation + **LangGraph** workflow + **MongoDB Atlas** history
5. Add **RAGAS** evaluation and **FastAPI** endpoints
6. Build **Next.js** (TypeScript + Tailwind CSS) frontend and containerize with **Docker**
