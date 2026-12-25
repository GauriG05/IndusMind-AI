"""Unit and integration tests for heading export, tiny-chunk merging, table chunking, and unified indexing readiness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.chunking import create_table_chunks
from backend.app.chunking import (
    classify_chunk_indexability,
    create_chunks,
    is_genuine_section_heading,
    is_toc_like_page,
    merge_tiny_chunks_within_final_budget,
)
from backend.app.cleaning import CleanedTextRecord
from backend.app.main import _select_page_section_heading, _to_public_text_record

ROOT = Path(__file__).resolve().parents[1]


def test_main_exports_detected_headings_and_filters_safety_labels() -> None:
    assert _select_page_section_heading(["WARNING", "DANGER", "7 Maintenance"]) == "7 Maintenance"
    assert _select_page_section_heading(["WARNING", "HAZARD OF ELECTRIC SHOCK"]) is None

    rec = CleanedTextRecord(
        document_id="motors__sample__12345678",
        document_name="Sample Motor Manual",
        category="motors",
        page_number=19,
        content="WARNING\n\n7 Maintenance\n\nCheck bearings annually.",
        source_file="data/raw/motors/sample.pdf",
        detected_headings=["WARNING", "7 Maintenance"],
        char_count=49,
    )
    public = _to_public_text_record(rec)
    assert public["detected_headings"] == ["WARNING", "7 Maintenance"]
    assert public["section_heading"] == "7 Maintenance"


def test_chunk_heading_resolution_and_inheritance() -> None:
    record = {
        "document_id": "motors__sample__12345678",
        "document_name": "Sample Motor Manual",
        "category": "motors",
        "page_number": 9,
        "source_file": "data/raw/motors/sample.pdf",
        "detected_headings": ["WARNING", "4 Installation"],
        "section_heading": "4 Installation",
        "content": "WARNING\n\n4 Installation\n\n" + ("Mount motor on rigid base. " * 45),
    }
    chunks = create_chunks(record, chunk_size=600, overlap=100)
    assert len(chunks) >= 2
    assert all(c["section_heading"] == "4 Installation" for c in chunks)
    assert all(c["detected_headings"] == ["WARNING", "4 Installation"] for c in chunks)

    # Page with no heading inherits fallback_section_heading from previous page.
    no_heading_rec = {
        "document_id": "motors__sample__12345678",
        "document_name": "Sample Motor Manual",
        "category": "motors",
        "page_number": 10,
        "source_file": "data/raw/motors/sample.pdf",
        "detected_headings": ["WARNING"],
        "section_heading": None,
        "content": "WARNING\n\nCheck alignment before energizing.",
    }
    inherited = create_chunks(
        no_heading_rec,
        chunk_size=600,
        overlap=100,
        fallback_section_heading="4 Installation",
    )
    assert len(inherited) == 1
    assert inherited[0]["section_heading"] == "4 Installation"
    assert inherited[0]["section_heading_source"] == "inherited_from_previous_page"
    assert is_genuine_section_heading("WARNING") is False
    assert is_toc_like_page("1 Intro . . . . . 1\n2 Safety . . . . . 5\n3 Ops . . . . . 9\n4 Maint . . . . . 15") is True


def test_merge_tiny_chunks_within_final_budget_preserves_offsets() -> None:
    text = "—\n\n3 Handling\n\n" + ("Check shaft ends and flanges immediately upon receipt. " * 18)
    raw = [(text[:15], 0, 15), (text[15:], 15, len(text))]
    assert len(raw[1][0]) < 1000
    assert len(text) <= 1200

    merged = merge_tiny_chunks_within_final_budget(
        text, raw, chunk_size=1200, overlap=200, min_size=200
    )
    assert len(merged) == 1
    assert merged[0] == (text, 0, len(text))


def test_boilerplate_classifier_keeps_technical_specs() -> None:
    assert classify_chunk_indexability("") == (False, "empty_or_whitespace")
    assert classify_chunk_indexability("   \n  ") == (False, "empty_or_whitespace")
    assert classify_chunk_indexability("Notes") == (False, "generic_divider_label_only")
    assert classify_chunk_indexability("APPENDICES") == (False, "generic_divider_label_only")
    assert classify_chunk_indexability("71 | P a g e") == (False, "page_number_label_only")
    assert classify_chunk_indexability("127 | P a g e\n\nNOTES") == (False, "generic_divider_label_only")

    # Technical codes, short specs, and warnings must NEVER be filtered out.
    assert classify_chunk_indexability("3GZF500730-85 RÉV. H ML 05-2022") == (True, None)
    assert classify_chunk_indexability("TM02 7125 2703") == (True, None)
    assert classify_chunk_indexability("400 V, 75 kW, 1500 rpm") == (True, None)
    assert classify_chunk_indexability("WARNING: Disconnect power.") == (True, None)


def test_table_chunker_small_and_multipart_with_repeated_headers() -> None:
    small = {
        "table_id": "motors__sample__12345678__p20_t1",
        "document_id": "motors__sample__12345678",
        "document_name": "Sample Motor Manual",
        "category": "motors",
        "page_number": 20,
        "source_file": "data/raw/motors/sample.pdf",
        "cleaning_status": "validated",
        "audit_category": "validated_clean",
        "headers": ["Frame Size", "Duty Hours (25 C)", "Duty Hours (40 C)"],
        "rows": [
            ["160", "60 000", "38 000"],
            ["180", "55 000", "34 000"],
        ],
    }
    small_chunks = create_table_chunks(
        small, chunk_size=1200, section_heading="7 Maintenance", section_heading_source="inherited_from_previous_page"
    )
    assert len(small_chunks) == 1
    c = small_chunks[0]
    assert c["chunk_id"] == "motors__sample__12345678__p20_t1_chunk_001"
    assert c["content_type"] == "table"
    assert c["section_heading"] == "7 Maintenance"
    assert c["row_start"] == 0 and c["row_end"] == 2
    assert "| Frame Size | Duty Hours (25 C) | Duty Hours (40 C) |" in c["content"]
    assert "| 160 | 60 000 | 38 000 |" in c["content"]

    # Large table splits cleanly across multiple row batches, repeating headers on every part.
    large = dict(small)
    large["rows"] = [[f"Frame-{i}", f"{50000 - i*100} hours", f"{30000 - i*50} hours"] for i in range(40)]
    parts = create_table_chunks(large, chunk_size=450, section_heading="7 Maintenance")
    assert len(parts) > 2
    cursor = 0
    for idx, part in enumerate(parts, start=1):
        assert part["chunk_id"] == f"motors__sample__12345678__p20_t1_chunk_{idx:03d}"
        assert part["total_table_chunks"] == len(parts)
        assert part["row_start"] == cursor
        cursor = part["row_end"]
        assert "| Frame Size | Duty Hours (25 C) | Duty Hours (40 C) |" in part["content"]
        assert len(part["content"]) <= 450
    assert cursor == 40


def test_table_chunker_edge_cases_and_oversized_row() -> None:
    base = {
        "table_id": "t1",
        "document_id": "d1",
        "document_name": "Doc",
        "category": "pumps",
        "page_number": 1,
        "headers": ["Parameter", "Description"],
        "rows": [["Note", "X" * 300]],
    }
    parts = create_table_chunks(base, chunk_size=200)
    assert len(parts) == 1
    assert parts[0]["oversized_single_row"] is True
    assert "X" * 300 in parts[0]["content"]  # never truncated

    empty = dict(base, rows=[])
    assert create_table_chunks(empty) == []

    with pytest.raises(ValueError):
        create_table_chunks(base, chunk_size=0)

    broken = {"table_id": "t1"}
    with pytest.raises(ValueError):
        create_table_chunks(broken)


def test_generated_indexing_dataset_integration() -> None:
    text_path = ROOT / "data/processed/chunks/recursive_text_chunks.jsonl"
    table_path = ROOT / "data/processed/chunks/table_chunks.jsonl"
    indexing_path = ROOT / "data/processed/chunks/indexing_chunks.jsonl"
    if not (text_path.exists() and table_path.exists() and indexing_path.exists()):
        pytest.skip("Generated chunk datasets not present locally.")

    text_chunks = [json.loads(l) for l in text_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    table_chunks = [json.loads(l) for l in table_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    indexing_chunks = [json.loads(l) for l in indexing_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Unique deterministic IDs across combined dataset
    ids = [c["chunk_id"] for c in indexing_chunks]
    assert len(ids) == len(set(ids))
    assert len(indexing_chunks) == sum(1 for c in text_chunks if c["index_eligible"]) + len(table_chunks)
    assert all(c["content"].strip() for c in indexing_chunks)
    assert all("section_heading" in c for c in indexing_chunks)
    assert all(
        (c["section_heading"] or "").upper() not in {"WARNING", "DANGER", "CAUTION", "NOTICE", "IMPORTANT", "SAFETY"}
        for c in indexing_chunks
    )
    assert len({c["table_id"] for c in table_chunks}) == 111
