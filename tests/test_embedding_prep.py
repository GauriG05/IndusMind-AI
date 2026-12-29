"""Unit and integration tests for lightweight pre-embedding preparation."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.embedding_prep import (
    build_embedding_text,
    classify_content_role,
    clean_section_heading_for_embedding,
    detect_language,
    prepare_chunk_for_embedding,
)

ROOT = Path(__file__).resolve().parents[1]


def test_language_detection_and_uncertainty() -> None:
    en_text = (
        "Check the motor before starting it for the first time. "
        "All power cables must be disconnected and grounded when servicing the bearings."
    )
    lang, conf = detect_language(en_text)
    assert lang == "en"
    assert conf == "high"

    es_text = (
        "Antes de poner en marcha el motor, debe comprobar que los cables de "
        "instalación están desconectados y que los motores no presentan daños."
    )
    assert detect_language(es_text)[0] == "es"

    de_text = (
        "Vor der Inbetriebnahme muss der Motor geprüft werden und alle Kabel "
        "sind sicher zu trennen, wenn die Wartung durchgeführt wird."
    )
    assert detect_language(de_text)[0] == "de"

    # Short / numeric / ambiguous strings must return ("unknown", "low") rather than guess.
    assert detect_language("400 V, 75 kW, 1500 rpm") == ("unknown", "low")
    assert detect_language("GV2L07 GV3L25 GV3L32") == ("unknown", "low")
    assert detect_language("") == ("unknown", "low")


def test_clean_section_heading_filters_noise_only_in_prepared_view() -> None:
    assert clean_section_heading_for_embedding("7 Maintenance") == "7 Maintenance"
    assert clean_section_heading_for_embedding("ATH630U22N4") == "ATH630U22N4"
    assert clean_section_heading_for_embedding("AVERTISSEMENT") is None
    assert clean_section_heading_for_embedding("AVISO") is None
    assert clean_section_heading_for_embedding("WARNUNG") is None
    assert clean_section_heading_for_embedding("UYARI") is None
    assert clean_section_heading_for_embedding("TM01 9988 3600") is None
    assert clean_section_heading_for_embedding("L1D30272269A") is None
    assert clean_section_heading_for_embedding("11 Universal enclosures.............. 110") is None
    assert clean_section_heading_for_embedding("HAZARD OF ELECTRIC SHOCK") is None


def test_content_role_classification_protects_technical_specs() -> None:
    # Cover / front matter
    cover = {
        "content_type": "text",
        "page_number": 1,
        "page_classification": "standard_text_page",
        "content": "www.se.com\nEverything you need for your control panels\nAutomation Catalog 2026",
    }
    assert classify_content_role(cover) == "front_matter"

    # Back cover
    back = {
        "content_type": "text",
        "page_number": 134,
        "page_classification": "rasterized_back_cover",
        "content": "Company address and trademark notice.",
    }
    assert classify_content_role(back) == "back_matter"

    # TOC
    toc = {
        "content_type": "text",
        "page_number": 3,
        "page_classification": "standard_text_page",
        "content": "Contents\n1 Intro . . . . . 4\n2 Safety . . . . . 6\n3 Handling . . . . . 7\n4 Ops . . . . . 14",
    }
    assert classify_content_role(toc) == "toc"

    # Legal
    legal = {
        "content_type": "text",
        "page_number": 4,
        "page_classification": "standard_text_page",
        "content": "Copyright 2024. All rights reserved. Trademarks are registered.",
    }
    assert classify_content_role(legal) == "legal"

    # Divider
    divider = {
        "content_type": "text",
        "page_number": 6,
        "page_classification": "section_divider_with_photo",
        "content": "www.se.com\n01. Harmony control",
    }
    assert classify_content_role(divider) == "divider"

    # Short but technically valuable torque & model-code chunk MUST stay technical_content!
    short_torque = {
        "content_type": "text",
        "page_number": 37,
        "page_classification": "standard_text_page",
        "content": "E TM02 8542 3620 F TM02 8515 0304 M6 - 13 Nm M8 - 27 Nm M10 - 62 Nm",
    }
    assert classify_content_role(short_torque) == "technical_content"

    # Legal keywords mixed with real safety warning MUST stay technical_content!
    safety_legal = {
        "content_type": "text",
        "page_number": 6,
        "page_classification": "standard_text_page",
        "content": "Copyright notice. WARNING: Disconnect power before servicing this motor.",
    }
    assert classify_content_role(safety_legal) == "technical_content"


def test_table_embedding_text_avoids_duplicate_metadata_and_preserves_original() -> None:
    table_rec = {
        "chunk_id": "automation__schneider__p65_t3_chunk_001",
        "document_id": "automation__schneider",
        "document_name": "Schneider Automation Catalogue 2026",
        "category": "automation",
        "page_number": 65,
        "content_type": "table",
        "section_heading": "ATH630U22N4",
        "source_file": "data/raw/automation/cat.pdf",
        "cleaning_status": "validated",
        "index_eligible": True,
        "content": (
            "Document: Schneider Automation Catalogue 2026 | Category: automation | Page: 65 "
            "| Section: ATH630U22N4 | Table ID: automation__schneider__p65_t3\n\n"
            "| Circuit breaker | Icu (kA) for 380…415 V |\n"
            "| --- | --- |\n"
            "| GV3L25 | 100 |"
        ),
    }
    prepared = prepare_chunk_for_embedding(table_rec)
    assert prepared["content_role"] == "table"
    assert prepared["content"] == table_rec["content"]  # untouched
    assert prepared["section_heading"] == "ATH630U22N4"  # untouched
    assert prepared["embedding_text"].count("Document:") == 1
    assert prepared["embedding_text"].count("Page: 65") == 1
    assert "Table ID:" not in prepared["embedding_text"]
    assert "| Circuit breaker | Icu (kA) for 380…415 V |" in prepared["embedding_text"]
    assert "| GV3L25 | 100 |" in prepared["embedding_text"]


def test_text_embedding_text_omits_noisy_heading_but_preserves_original_metadata() -> None:
    text_rec = {
        "chunk_id": "motors__abb__page_10_chunk_001",
        "document_id": "motors__abb",
        "document_name": "ABB Low Voltage Motor Manual",
        "category": "motors",
        "page_number": 10,
        "content_type": "text",
        "section_heading": "AVERTISSEMENT",
        "source_file": "data/raw/motors/abb.pdf",
        "content": "Ambient temperature must not exceed 40 °C for rated output.",
    }
    prepared = prepare_chunk_for_embedding(text_rec)
    assert prepared["section_heading"] == "AVERTISSEMENT"  # original preserved!
    assert prepared["clean_section_heading"] is None
    assert "Section:" not in prepared["embedding_text"]
    assert "Document: ABB Low Voltage Motor Manual | Category: motors | Page: 10" in prepared["embedding_text"]
    assert text_rec["content"] in prepared["embedding_text"]


def test_generated_embedding_ready_dataset_integration() -> None:
    src_path = ROOT / "data/processed/chunks/indexing_chunks.jsonl"
    out_path = ROOT / "data/processed/chunks/embedding_ready_chunks.jsonl"
    if not (src_path.exists() and out_path.exists()):
        return

    src = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(src) == len(out) == 2990
    assert [r["chunk_id"] for r in src] == [r["chunk_id"] for r in out]
    for s, o in zip(src, out):
        assert s["content"] == o["content"]
        assert s["section_heading"] == o["section_heading"]
        assert o["language"] in {"en", "de", "fr", "es", "it", "pt", "sv", "fi", "tr", "unknown"}
        assert o["content_role"] in {
            "technical_content", "table", "toc", "front_matter", "back_matter", "legal", "divider"
        }
        assert o["embedding_text"].strip()
        if o["content_type"] == "table":
            assert o["embedding_text"].count("Document:") == 1
