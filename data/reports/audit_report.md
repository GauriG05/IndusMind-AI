# IndusMind AI — Data Quality Audit & Final Cleaning Report

Generated (UTC): `2026-12-17T12:37:50.454939+00:00`

## Baseline (Phase 1) vs Final Audited Dataset

| Metric | Baseline | Final | Notes |
| --- | ---: | ---: | --- |
| PDFs Processed | 13 | 13 | Original PDFs preserved untouched |
| Total Pages | 1185 | 1185 | 100% page continuity |
| Pages Validated | 1140 | 1151 | +3 OCR cover pages, +8 verified photo dividers |
| Pages Requiring Review | 45 | 34 | Blank pages, 4 diagram-only pages, 1 duplicate |
| Total Tables Detected | 533 | 539 | +6 tables recovered from RM6 CAD pages 19, 20, 103 |
| Tables Validated (Clean) | 115 | 111 | 4 TOC/icon false positives demoted; strict thresholds kept |
| Manual Review Tables | 418 | 338 | Multi-row headers, merged cells, numeric/visual review |
| False-Positive Tables Isolated | 0 | 90 | TOCs, icon lists, chart axes, empty/1-row frames |

## Audit Categorization of All 539 Tables

- `valid_merged_cells`: 201
- `validated_clean`: 111
- `false_positive_tables`: 90
- `valid_multi_row_headers`: 89
- `tables_requiring_visual_inspection`: 29
- `numeric_formatting_anomalies`: 17
- `genuine_extraction_errors`: 2

## 15 Potentially Scanned Pages Resolution

- **3 pages OCR-recovered (`rapidocr_onnxruntime`):** `Siemens_SIMOTICS_LV_Motor_Manual.pdf` p.1 (138 chars) & p.134 (305 chars), `Schneider_ETC_Oil_Immersed_Transformer_Manual.pdf` p.1 (193 chars).
- **8 pages verified photo section dividers (no OCR needed):** `Schneider_Automation_Control_Essentials_Catalogue_2026.pdf` pages 6, 32, 38, 42, 90, 94, 106, 112 (vector titles already extracted).
- **4 pages verified wordless assembly diagrams (no OCR needed):** `Grundfos_CR_CRN_CRI_CRT_Transport_Bracket_Quick_Guide.pdf` pages 2, 3, 5, 9 (step numbers & `x 2` callouts preserved).

## 9 Dense CAD Pages Resolution (`Schneider_RM6_Switchgear_Installation_Manual.pdf`)

- **3 pages recovered via safe non-CAD region clipping:** p.19 (4 tables: `Range Sizes and Weights`), p.20 (1 table: `2 Functions Range Basic`), p.103 (1 table: `Pressure Switch Connection`).
- **6 pages verified diagram-only (0 tables):** p.10, p.14, p.33, p.68, p.69, p.71.

## Unresolved Issues

- **table_extraction_errors** (2): Tables with empty cells or cross-column token splits (e.g., KSB p.60 split part number) retained in manual review.
- **numeric_formatting_anomalies** (17): Tables with mixed decimal separators, spaced numeric punctuation, or source-PDF symbol typos (e.g., RM6 p.103 ±) preserved verbatim for review.
- **illustrated_diagram_pages** (4): Wordless pictorial assembly diagram pages (Grundfos Transport Bracket Quick Guide) containing only numeric step/quantity callouts.
- **dense_cad_vector_pages** (1): Dense vector CAD schematic pages with >30,000 drawings verified to contain diagrams/callouts only (no extractable tables) after recovering tables on pages 19, 20, and 103.
