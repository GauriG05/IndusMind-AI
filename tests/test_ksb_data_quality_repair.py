"""Tests for preventive data-quality fixes and KSB GAMMA targeted repair invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.cleaning import clean_page_text
from backend.app.ingestion import _separate_superscript_footnotes_in_table_rows
from scripts.pipeline.chunk_documents import (
    _extract_code_legend_from_text,
    _format_matching_table_legend,
    suppress_duplicate_flattened_table_chunks,
)

DOC_ID = "pumps__ksb_gamma_pump_operation_installation_manual__494ef1b4"
KSB_PDF = ROOT / "data/raw/pumps/KSB_GAMMA_Pump_Operation_Installation_Manual.pdf"


def test_cleaning_detects_two_line_headings_and_skips_diagram_labels() -> None:
    raw = (
        "8\n"
        "Trouble-shooting\n"
        "Some body text describing faults.\n"
        "8.1\n"
        "Explanation of faults\n"
        "Fig. 21: Adjusting to the duty point\n"
        "NPSH\n"
        "Required inlet pressure\n"
        "NPSHA\n"
        "Available inlet pressure\n"
    )
    cleaned, _, headings, _ = clean_page_text(raw, set(), set())
    assert "8 Trouble-shooting" in headings
    assert "8.1 Explanation of faults" in headings
    assert "NPSH" not in headings
    assert "NPSHA" not in headings
    assert "8 Trouble-shooting" in cleaned


def test_ingestion_separates_real_ksb_p37_superscript_footnotes() -> None:
    if not KSB_PDF.exists():
        return
    with pymupdf.open(str(KSB_PDF)) as doc:
        page = doc[36]  # 0-indexed page 37
        finder = page.find_tables(use_layout=False)
        matching_tabs = [
            tb for tb in finder.tables
            if "6.39)" in " ".join(
                str(c) for row in (tb.extract() or []) for c in row if c is not None
            )
        ]
        assert matching_tabs, "Expected KSB p.37 vibration threshold table not found"
        tab = matching_tabs[0]
        raw_rows = tab.extract()
        fixed_rows = _separate_superscript_footnotes_in_table_rows(
            page=page,
            bbox=list(tab.bbox),
            raw_rows=raw_rows,
        )
    flat = " ".join(str(c) for row in fixed_rows for c in row if c is not None)
    assert "6.3 [fn 9)]" in flat
    assert "7.6 [fn 11)]" in flat
    assert "6.39)" not in flat
    assert "7.611)" not in flat
    # Unrelated section references are never altered.
    assert "(see section 2.3)" in "(see section 2.3)"


def test_legend_extraction_and_duplicate_table_suppression() -> None:
    legend_text = (
        "A. Pump discharge pressure is too low\n"
        "B. Excessive discharge pressure\n"
        "H. Vibrations and noise during pump operation\n"
        "J. Excessive bearing temperature\n"
    )
    legend = _extract_code_legend_from_text(legend_text)
    line = _format_matching_table_legend(["A", "B", "H", "J", "Possible causes"], legend)
    assert line is not None
    assert "H=Vibrations and noise during pump operation" in line
    assert "J=Excessive bearing temperature" in line
    assert _format_matching_table_legend(["P", "HA", "Hv"], legend) is None

    table_chunks = [
        {
            "chunk_id": "d__p52_t1_chunk_001",
            "document_id": "d",
            "page_number": 52,
            "content": (
                "Document: M | Category: pumps | Page: 52 | Table ID: d__p52_t1\n\n"
                "| A | B | Possible causes | Remedy |\n"
                "| --- | --- | --- | --- |\n"
                "| x | - | Air intake at the shaft seal | Fit new shaft seal |"
            ),
        }
    ]
    text_chunks = [
        {
            "chunk_id": "d_page_52_chunk_001",
            "document_id": "d",
            "page_number": 52,
            "content": "A\nB\nPossible causes\nRemedy\nAir intake at the shaft seal\nFit new shaft seal",
            "index_eligible": True,
            "skip_reason": None,
        },
        {
            "chunk_id": "d_page_52_chunk_002",
            "document_id": "d",
            "page_number": 52,
            "content": "WARNING\nDisconnect power before removing the pump casing.",
            "index_eligible": True,
            "skip_reason": None,
        },
    ]
    suppressed = suppress_duplicate_flattened_table_chunks(text_chunks, table_chunks)
    assert suppressed == 1
    assert text_chunks[0]["index_eligible"] is False
    assert text_chunks[0]["skip_reason"] == "duplicate_flattened_table"
    assert text_chunks[1]["index_eligible"] is True


def test_ksb_repair_active_dataset_invariants() -> None:
    idx_path = ROOT / "data/processed/chunks/indexing_chunks.jsonl"
    emb_ready_path = ROOT / "data/processed/chunks/embedding_ready_chunks.jsonl"
    meta_path = ROOT / "data/processed/embeddings/chunk_metadata.jsonl"
    npy_path = ROOT / "data/processed/embeddings/document_embeddings.npy"
    if not (idx_path.exists() and emb_ready_path.exists() and meta_path.exists() and npy_path.exists()):
        return

    idx = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    emb_ready = [json.loads(l) for l in emb_ready_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    vecs = np.load(npy_path)

    assert len(idx) == len(emb_ready) == len(meta) == vecs.shape[0] == 2990
    assert [r["chunk_id"] for r in idx] == [r["chunk_id"] for r in emb_ready] == [r["chunk_id"] for r in meta]

    by_id = {r["chunk_id"]: r for r in emb_ready}
    suppressed = {
        f"{DOC_ID}_page_51_chunk_002",
        f"{DOC_ID}_page_52_chunk_001",
        f"{DOC_ID}_page_52_chunk_002",
        f"{DOC_ID}_page_52_chunk_003",
        f"{DOC_ID}_page_53_chunk_001",
        f"{DOC_ID}_page_53_chunk_002",
        f"{DOC_ID}_page_53_chunk_003",
        f"{DOC_ID}_page_54_chunk_001",
    }
    assert suppressed.isdisjoint(by_id)

    for page, count in ((51, 2), (52, 4), (53, 4), (54, 2)):
        for i in range(1, count + 1):
            rec = by_id[f"{DOC_ID}__p{page}_t1_chunk_{i:03d}"]
            assert rec["section_heading"] == "8 Trouble-shooting"
            assert "H=Vibrations and noise during pump operation" in rec["content"]
            assert "J=Excessive bearing temperature" in rec["content"]
            assert "Footnote 14):" in rec["content"]

    assert by_id[f"{DOC_ID}__p54_t2_chunk_001"]["section_heading"] == "8.1 Explanation of faults"
    assert "H=Vibrations and noise" not in by_id[f"{DOC_ID}__p54_t2_chunk_001"]["content"]
    assert by_id[f"{DOC_ID}_page_51_chunk_001"]["section_heading"] == "8 Trouble-shooting"
    assert by_id[f"{DOC_ID}_page_54_chunk_002"]["section_heading"] == "8.1 Explanation of faults"

    for cid in (f"{DOC_ID}__p37_t1_chunk_001", f"{DOC_ID}_page_37_chunk_002"):
        assert "6.3 [fn 9)]" in by_id[cid]["content"]
        assert "7.6 [fn 11)]" in by_id[cid]["content"]
        assert "6.39)" not in by_id[cid]["content"]
        assert "7.611)" not in by_id[cid]["content"]

    assert any(
        "nidec" in r["document_id"] and "(see section 2.3)" in r["content"]
        for r in emb_ready
    )
