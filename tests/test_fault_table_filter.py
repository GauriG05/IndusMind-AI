"""Tests for deterministic fault-matrix table filtering."""

from __future__ import annotations

from unittest.mock import patch

from backend.app.generation import answer_generator as ag


def _sample_ksb_context() -> str:
    return (
        "[S2]\n"
        "Document: KSB GAMMA Pump Operation Installation Manual\n"
        "Page: 53\n"
        "Content:\n"
        "Document: KSB GAMMA Pump Operation Installation Manual | Category: pumps | Page: 53 | Section: 8 Trouble-shooting | Table ID: p53_t1\n\n"
        "Legend: A=Pump discharge pressure is too low; B=Excessive discharge pressure; "
        "C=Excessive flow rate; D=Insufficient flow rate; E=Excessive power consumption; "
        "F=Pump is running, but does not deliver; G=Pump stops during operation; "
        "H=Vibrations and noise during pump operation; I=Impermissible temperature increase in the pump; "
        "J=Excessive bearing temperature; K=Excessive leakage at the shaft seal; "
        "L=Motor is overloaded; M=Leakage at the pump.\n"
        "Footnote 14): Pump pressure must be released before attempting to remedy faults.\n\n"
        "| A | B | C | D | E | F | G | H | I | J | K | L | M | Possible causes | Remedy14) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| - | - | - | - | - | - | - | ✘ | - | ✘ | - | - | - | Pump is warped or sympathetic vibrations in the piping. | ▪ Re-align pump/drive. |\n"
        "| - | - | - | - | - | - | - | - | - | ✘ | - | - | - | Increased axial thrust | ▪ Check duty point. |\n"
        "| - | - | - | - | - | - | - | - | - | ✘ | - | - | - | Unsuitable lubricant | ▪ Change lubricant. |\n"
        "| ✘ | - | - | ✘ | - | - | - | - | - | - | - | - | - | Wrong speed | ▪ Increase speed. |\n"
    )


def test_filter_vibration_column_h_excludes_j_only_rows() -> None:
    filtered, info = ag.filter_fault_tables_for_query(
        "What are the causes of excessive vibration in an industrial pump?",
        _sample_ksb_context(),
    )
    assert info["applied"] is True
    assert info["matched_columns"] == ["H"]
    assert info["rows_included"] == 1
    assert info["rows_excluded"] == 3
    assert info["source_ids_filtered"] == ["S2"]
    assert "[S2] Row 1" in filtered
    assert "Pump is warped or sympathetic vibrations in the piping." in filtered
    assert "also marked in: J" in filtered
    assert "Re-align pump/drive." in filtered
    assert "Increased axial thrust" not in filtered
    assert "Unsuitable lubricant" not in filtered
    assert "Wrong speed" not in filtered
    assert "Footnote 14):" in filtered


def test_filter_bearing_temperature_column_j_includes_multi_column_row() -> None:
    filtered, info = ag.filter_fault_tables_for_query(
        "What causes excessive bearing temperature in a pump?",
        _sample_ksb_context(),
    )
    assert info["applied"] is True
    assert info["matched_columns"] == ["J"]
    assert info["rows_included"] == 3
    assert info["rows_excluded"] == 1
    assert "Pump is warped or sympathetic vibrations in the piping." in filtered
    assert "Increased axial thrust" in filtered
    assert "Unsuitable lubricant" in filtered
    assert "Check duty point." in filtered
    assert "Wrong speed" not in filtered


def test_filter_supports_alternative_mark_symbols_and_column_names() -> None:
    context = (
        "[S1]\n"
        "Document: Generic Manual\n"
        "Page: 12\n"
        "Content:\n"
        "Legend: F1=Seal leakage; F2=Abnormal overheating.\n\n"
        "| F1 | F2 | Cause | Action |\n"
        "| --- | --- | --- | --- |\n"
        "| × | - | Worn gasket | Replace gasket |\n"
        "| - | ✓ | Blocked fan | Clean fan |\n"
    )
    filtered, info = ag.filter_fault_tables_for_query(
        "What causes seal leakage?",
        context,
    )
    assert info["applied"] is True
    assert info["matched_columns"] == ["F1"]
    assert info["rows_included"] == 1
    assert "Worn gasket" in filtered
    assert "Replace gasket" in filtered
    assert "Blocked fan" not in filtered


def test_filter_falls_back_on_missing_legend_or_malformed_table() -> None:
    no_legend = (
        "[S1]\n"
        "Document: Manual\n"
        "Page: 5\n"
        "Content:\n"
        "| A | B | C | Cause |\n"
        "| --- | --- | --- | --- |\n"
        "| ✘ | - | - | Bad seal |\n"
    )
    out1, info1 = ag.filter_fault_tables_for_query("What causes vibration?", no_legend)
    assert info1["applied"] is False
    assert info1["blocks"][0]["reason"] == "no_legend"
    assert "| ✘ | - | - | Bad seal |" in out1

    malformed = (
        "[S1]\n"
        "Document: Manual\n"
        "Page: 5\n"
        "Content:\n"
        "Legend: H=Vibrations; J=Bearing temperature.\n\n"
        "| H | J | Cause |\n"
        "| --- | --- | --- |\n"
        "| ✘ | - | Good row |\n"
        "| ✘ | Broken row missing column |\n"
    )
    out2, info2 = ag.filter_fault_tables_for_query("What causes vibration?", malformed)
    assert info2["applied"] is False
    assert info2["blocks"][0]["reason"] == "malformed_row_width"
    assert "Broken row missing column" in out2


def test_filter_falls_back_for_unrelated_non_fault_query() -> None:
    original = _sample_ksb_context()
    filtered, info = ag.filter_fault_tables_for_query(
        "What is the recommended lubrication interval in hours?",
        original,
    )
    assert info["applied"] is False
    assert info["blocks"][0]["reason"] == "no_confident_column_match"
    # Preserves original table verbatim plus standard column-mapping annotation.
    assert "Pump is warped or sympathetic vibrations in the piping." in filtered
    assert "Increased axial thrust" in filtered
    assert "EXPLICIT ROW-TO-COLUMN MAPPING" in filtered


def test_filter_returns_structured_selected_rows_and_footnotes() -> None:
    _, info = ag.filter_fault_tables_for_query(
        "What causes excessive bearing temperature in a pump?",
        _sample_ksb_context(),
    )
    assert info["matched_legend"] == {"J": "Excessive bearing temperature"}
    assert len(info["selected_rows"]) == 3
    first = info["selected_rows"][0]
    assert first["source_id"] == "S2"
    assert first["row_number"] == 1
    assert first["marked_columns"] == ["J"]
    assert first["other_marked_columns"] == ["H"]
    assert "Pump is warped" in first["fields"]["Possible causes"]
    assert "Re-align pump/drive." in first["fields"]["Remedy14)"]
    assert any("Footnote 14):" in fn for fn in info["footnotes"])


def test_generate_answer_bypasses_llm_for_filtered_fault_matrix() -> None:
    context_data = {
        "context": _sample_ksb_context(),
        "sources": [
            {
                "source_id": "S2",
                "document_id": "ksb_gamma",
                "document_name": "KSB GAMMA Pump Operation Installation Manual",
                "page_number": 53,
            }
        ],
        "source_count": 1,
        "chunk_count": 1,
    }

    with patch.object(ag, "_call_ollama", side_effect=AssertionError("LLM must not be called")), \
         patch.object(ag, "_call_groq", side_effect=AssertionError("LLM must not be called")):
        result = ag.generate_answer(
            "What causes excessive bearing temperature in a pump?",
            context_data,
        )

    assert result["generation_mode"] == "deterministic_fault_table"
    assert result["provider"] == "deterministic_table_filter"
    assert result["model"] == "none"
    assert result["invalid_citations"] == []
    assert result["cited_source_ids"] == ["S2"]
    assert result["citation_validation"]["status"] == "valid_ids_only"
    answer = result["answer"]
    # All 3 column-J rows, remedies, document name, page, and footnote preserved.
    assert "Pump is warped or sympathetic vibrations in the piping." in answer
    assert "Re-align pump/drive." in answer
    assert "Increased axial thrust" in answer
    assert "Check duty point." in answer
    assert "Unsuitable lubricant" in answer
    assert "Change lubricant." in answer
    assert "KSB GAMMA Pump Operation Installation Manual, p. 53 [S2]" in answer
    assert "Footnote 14):" in answer
    # Non-J row excluded.
    assert "Wrong speed" not in answer


def test_generate_answer_calls_llm_when_no_fault_matrix_matches() -> None:
    context_data = {
        "context": (
            "[S1]\n"
            "Document: Motor Manual\n"
            "Page: 19\n"
            "Content:\n"
            "Disconnect and lock out the power supply before servicing."
        ),
        "sources": [
            {
                "source_id": "S1",
                "document_id": "motor_manual",
                "document_name": "Motor Manual",
                "page_number": 19,
            }
        ],
        "source_count": 1,
        "chunk_count": 1,
    }
    mocked = "Disconnect and lock out the power supply before servicing. [S1]"
    with patch.object(ag, "_call_ollama", return_value=mocked) as mock_ollama, \
         patch.object(ag.settings, "llm_provider", "ollama"):
        result = ag.generate_answer("What precautions before servicing?", context_data)

    mock_ollama.assert_called_once()
    assert result["generation_mode"] == "llm"
    assert result["provider"] == "ollama"
    assert result["answer"] == mocked


def test_unused_footnote_dropped_and_display_spacing_cleaned() -> None:
    context = (
        "[S1]\n"
        "Document: KSB Manual\n"
        "Page: 53\n"
        "Content:\n"
        "Legend: H=Vibrations and noise; J=Excessive bearing temperature.\n"
        "Footnote 14): Release pressure first.\n"
        "Footnote 15): If any\n\n"
        "| H | J | Possible causes | Remedy14) |\n"
        "| --- | --- | --- | --- |\n"
        "| ✘ | ✘ | Pump warped | ▪ C heck piping. ▪ F ix anti- vibration mount. |\n"
    )
    context_data = {
        "context": context,
        "sources": [
            {
                "source_id": "S1",
                "document_id": "synthetic_doc",
                "document_name": "KSB Manual",
                "page_number": 53,
            }
        ],
        "source_count": 1,
        "chunk_count": 1,
    }
    res = ag.generate_answer("What causes vibration?", context_data)
    assert "Footnote 14): Release pressure first." in res["answer"]
    assert "Footnote 15)" not in res["answer"]
    assert "Check piping." in res["answer"]
    assert "Fix anti-vibration mount." in res["answer"]
    assert "C heck" not in res["answer"]
    # Underlying structured row stays verbatim.
    assert "C heck" in res["fault_table_filter"]["selected_rows"][0]["fields"]["Remedy14)"]


def test_clean_display_text_never_joins_normal_phrases() -> None:
    assert ag._clean_display_text("A pump and I impermissible") == "A pump and I impermissible"
    assert ag._clean_display_text("C lean, A lter, F ully, V erify") == "Clean, Alter, Fully, Verify"


def test_deterministic_answer_lists_additional_fallback_sources() -> None:
    context = (
        "[S1]\n"
        "Document: KSB Manual\n"
        "Page: 37\n"
        "Content:\n"
        "Vibration warning value: 6.3 mm/s rms.\n\n"
        + _sample_ksb_context()
    )
    context_data = {
        "context": context,
        "sources": [
            {
                "source_id": "S1",
                "document_id": "synthetic_ksb",
                "document_name": "KSB Manual",
                "page_number": 37,
                "chunk_ids": ["c37"],
            },
            {
                "source_id": "S2",
                "document_id": "synthetic_ksb",
                "document_name": "KSB Manual",
                "page_number": 53,
                "chunk_ids": ["c53"],
            },
        ],
        "source_count": 2,
        "chunk_count": 2,
    }
    res = ag.generate_answer("What causes vibration?", context_data)
    assert "Additional retrieved sources (not part of the filtered fault matrix):" in res["answer"]
    assert "KSB Manual, p. 37 [S1]" in res["answer"]
    assert res["invalid_citations"] == []


def test_expand_fault_table_siblings_loads_all_ksb_h_and_j_rows() -> None:
    import json
    from pathlib import Path

    meta_path = Path(__file__).resolve().parents[1] / "data/processed/embeddings/chunk_metadata.jsonl"
    if not meta_path.exists():
        return

    doc_id = "pumps__ksb_gamma_pump_operation_installation_manual__494ef1b4"
    seed_id = f"{doc_id}__p53_t1_chunk_002"
    seed = next(
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and f'"{seed_id}"' in line
    )
    context_data = {
        "context": (
            "[S1]\n"
            f"Document: {seed['document_name']}\n"
            f"Page: {seed['page_number']}\n"
            f"Content:\n{seed['content']}"
        ),
        "sources": [
            {
                "source_id": "S1",
                "document_id": doc_id,
                "document_name": seed["document_name"],
                "page_number": seed["page_number"],
                "chunk_ids": [seed_id],
            }
        ],
        "source_count": 1,
        "chunk_count": 1,
    }

    res_h = ag.generate_answer(
        "What are the causes of excessive vibration in an industrial pump?",
        context_data,
    )
    assert res_h["generation_mode"] == "deterministic_fault_table"
    assert res_h["fault_table_filter"]["rows_included"] == 19
    assert res_h["fault_table_filter"]["siblings_added_count"] == 11
    assert res_h["invalid_citations"] == []
    assert "Footnote 15)" not in res_h["answer"]
    assert "Footnote 14)" in res_h["answer"]
    # Original caller context_data was not mutated.
    assert len(context_data["sources"]) == 1
    assert context_data["sources"][0]["chunk_ids"] == [seed_id]

    res_j = ag.generate_answer(
        "What are the causes of excessive bearing temperature in an industrial pump?",
        context_data,
    )
    assert res_j["generation_mode"] == "deterministic_fault_table"
    assert res_j["fault_table_filter"]["rows_included"] == 8
    assert res_j["fault_table_filter"]["siblings_added_count"] == 11
    assert res_j["invalid_citations"] == []
    assert "Footnote 15)" not in res_j["answer"]
