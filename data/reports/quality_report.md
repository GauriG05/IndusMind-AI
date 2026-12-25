# IndusMind AI — Dataset Quality & Validation Report

Generated (UTC): `2026-12-25T06:44:48.488065+00:00`

## Overview

- **Total PDFs discovered:** 13
- **Total PDFs processed:** 13
- **Total pages:** 1185
- **Pages with extracted text:** 1156
- **Empty pages:** 29
- **OCR-recovered pages (local RapidOCR):** 3
- **Diagram/non-prose pages flagged:** 4
- **Pages validated:** 1151
- **Pages requiring review:** 34
- **Total tables detected:** 539
- **Tables successfully validated:** 111
- **Tables requiring manual review (all non-validated):** 428
- **False-positive tables isolated:** 90
- **Failed/partial extraction records:** 1

## Cleaning Statistics

- `repeated_headers_footers_removed`: 1916
- `headings_detected`: 5851
- `duplicate_pages_flagged`: 1
- `duplicate_tables_flagged`: 11
- `repeated_table_header_rows_removed`: 1

## Table Audit Category Breakdown

- `valid_merged_cells`: 201
- `validated_clean`: 111
- `false_positive_tables`: 90
- `valid_multi_row_headers`: 89
- `tables_requiring_visual_inspection`: 29
- `numeric_formatting_anomalies`: 17
- `genuine_extraction_errors`: 2

## Category Breakdown

| Category | Docs | Pages | Pages Validated | Pages Review | Tables | Tables Validated | Tables Review | False Positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| automation | 1 | 120 | 120 | 0 | 150 | 1 | 149 | 3 |
| motors | 5 | 560 | 535 | 25 | 123 | 25 | 98 | 29 |
| pumps | 4 | 178 | 171 | 7 | 117 | 63 | 54 | 2 |
| switchgear | 1 | 120 | 119 | 1 | 100 | 15 | 85 | 44 |
| transformers | 2 | 207 | 206 | 1 | 49 | 7 | 42 | 12 |

## Per-Document Summary

| Document | Category | Pages | Text Validated | Text Review | OCR | Tables | Tables Validated | Tables Review |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Schneider_Automation_Control_Essentials_Catalogue_2026.pdf | automation | 120 | 120 | 0 | 0 | 150 | 1 | 149 |
| ABB_Low_Voltage_Motor_Manual.pdf | motors | 272 | 255 | 17 | 0 | 27 | 0 | 27 |
| DOE_Motor_and_Drive_System_Sourcebook.pdf | motors | 96 | 90 | 6 | 0 | 10 | 1 | 9 |
| Nidec_Leroy_Somer_Three_Phase_Induction_Motor_Manual.pdf | motors | 56 | 56 | 0 | 0 | 30 | 4 | 26 |
| Siemens_SIMOTICS_LV_Motor_Manual.pdf | motors | 134 | 132 | 2 | 2 | 56 | 20 | 36 |
| WEG_Low_High_Voltage_Motors_Manual.pdf | motors | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| Grundfos_CR_CRI_CRN_037_75kW_Installation_Operating_Manual.pdf | pumps | 73 | 72 | 1 | 0 | 65 | 38 | 27 |
| Grundfos_CR_CRN_95_255_Service_Instructions.pdf | pumps | 32 | 31 | 1 | 0 | 4 | 2 | 2 |
| Grundfos_CR_CRN_CRI_CRT_Transport_Bracket_Quick_Guide.pdf | pumps | 11 | 6 | 5 | 0 | 0 | 0 | 0 |
| KSB_GAMMA_Pump_Operation_Installation_Manual.pdf | pumps | 62 | 62 | 0 | 0 | 48 | 23 | 25 |
| Schneider_RM6_Switchgear_Installation_Manual.pdf | switchgear | 120 | 119 | 1 | 0 | 100 | 15 | 85 |
| Schneider_Dry_Type_Transformer_Manual.pdf | transformers | 48 | 47 | 1 | 0 | 8 | 3 | 5 |
| Schneider_ETC_Oil_Immersed_Transformer_Manual.pdf | transformers | 159 | 159 | 0 | 1 | 41 | 4 | 37 |

## Text Review Reasons

- `empty_after_cleaning`: 21
- `empty_text`: 8
- `illustrated_diagram_page_no_prose`: 4
- `duplicate_page_content`: 1

## Table Review Reasons

- `incomplete_or_multi_row_header`: 365
- `merged_or_null_cells_detected`: 350
- `header_only_or_single_row_table`: 65
- `high_sparse_cell_ratio`: 62
- `spaced_numeric_punctuation`: 15
- `duplicate_table`: 11
- `chart_axis_box_false_positive`: 9
- `mixed_decimal_separators_in_column`: 7
- `mixed_decimal_separators_in_table`: 4
- `toc_dot_leader_false_positive`: 3
- `single_column_table`: 1
- `icon_bullet_list_false_positive`: 1
- `split_token_across_columns`: 1
- `all_cells_empty`: 1
- `potential_source_pdf_symbol_typo`: 1

## Unresolved Issues

- **table_extraction_errors** (2): Tables with empty cells or cross-column token splits (e.g., KSB p.60 split part number) retained in manual review.
- **numeric_formatting_anomalies** (17): Tables with mixed decimal separators, spaced numeric punctuation, or source-PDF symbol typos (e.g., RM6 p.103 ±) preserved verbatim for review.
- **illustrated_diagram_pages** (4): Wordless pictorial assembly diagram pages (Grundfos Transport Bracket Quick Guide) containing only numeric step/quantity callouts.
- **dense_cad_vector_pages** (1): Dense vector CAD schematic pages with >30,000 drawings verified to contain diagrams/callouts only (no extractable tables) after recovering tables on pages 19, 20, and 103.
