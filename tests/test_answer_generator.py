"""Unit tests for citation validation and answer generation formatting."""

from unittest.mock import patch

from backend.app.generation import answer_generator as ag


def _sample_context_and_sources():
    sources = [
        {
            "source_id": "S1",
            "document_id": "ksb_gamma",
            "document_name": "KSB GAMMA Manual",
            "page_number": 53,
        },
        {
            "source_id": "S3",
            "document_id": "ksb_gamma",
            "document_name": "KSB GAMMA Manual",
            "page_number": 54,
        },
    ]
    context = (
        "[S1]\n"
        "Document: KSB GAMMA Manual\n"
        "Page: 53\n"
        "Content:\n"
        "Pump distortion, increased axial thrust, and lubrication issues cause vibration.\n\n"
        "[S3]\n"
        "Document: KSB GAMMA Manual\n"
        "Page: 54\n"
        "Content:\n"
        "Air intake, cavitation, foundation problems, and impeller imbalance cause vibration."
    )
    return context, sources


def test_extract_source_ids_supports_grouped_and_repeated_citations():
    answer = "Claim A. [S1] Claim B. [S1, S3] Claim C. [S2][S3] Invalid [S99] Ignore [Section 1]."
    assert ag._extract_source_ids(answer) == ["S1", "S3", "S2", "S99"]


def test_validate_citations_flags_invalid_ids_and_never_claims_factual_verification():
    context, sources = _sample_context_and_sources()
    answer = "- Pump distortion causes vibration. [S1]\n- Unknown note. [S9]"

    result = ag._validate_citations(answer=answer, sources=sources, context=context)

    assert result["status"] == "invalid_citations_found"
    assert result["factual_verification_performed"] is False
    assert result["cited_source_ids"] == ["S1"]
    assert result["invalid_citations"] == ["S9"]
    assert result["uncited_available_source_ids"] == ["S3"]
    assert result["warnings"]


def test_validate_citations_flags_possible_misattribution_heuristic():
    context, sources = _sample_context_and_sources()
    answer = "- Air intake, cavitation, foundation problems, and impeller imbalance cause vibration. [S1]"

    result = ag._validate_citations(answer=answer, sources=sources, context=context)

    assert result["status"] == "valid_ids_with_warnings"
    assert result["factual_verification_performed"] is False
    assert result["claims"][0]["potential_misattribution"] is True
    assert "S3" in result["claims"][0]["best_lexical_match_sources"]


def test_build_user_prompt_includes_source_mapping():
    context, sources = _sample_context_and_sources()
    prompt = ag._build_user_prompt("What causes vibration?", context, sources)

    assert "AVAILABLE SOURCES" in prompt
    assert "- [S1]: KSB GAMMA Manual, Page 53" in prompt
    assert "- [S3]: KSB GAMMA Manual, Page 54" in prompt


def test_generate_answer_preserves_original_keys_and_adds_validation():
    context, sources = _sample_context_and_sources()
    context_data = {
        "context": context,
        "sources": sources,
        "source_count": 2,
        "chunk_count": 2,
    }
    mocked_answer = (
        "- Pump distortion and increased axial thrust. [S1]\n"
        "- Air intake, cavitation, and impeller imbalance. [S3]"
    )

    with patch.object(ag, "_call_ollama", return_value=mocked_answer), \
         patch.object(ag.settings, "llm_provider", "ollama"):
        output = ag.generate_answer("What causes excessive vibration?", context_data)

    for key in (
        "question", "answer", "sources", "cited_source_ids",
        "invalid_citations", "citation_validation",
        "source_count", "chunk_count", "provider", "model",
    ):
        assert key in output

    assert output["answer"] == mocked_answer
    assert output["cited_source_ids"] == ["S1", "S3"]
    assert output["invalid_citations"] == []
    assert output["citation_validation"]["status"] == "valid_ids_only"
    assert output["citation_validation"]["factual_verification_performed"] is False


def test_annotate_table_columns_preserves_fault_matrix_associations():
    context = (
        "[S1]\n"
        "Document: KSB GAMMA Pump Operation Installation Manual\n"
        "Page: 53\n"
        "Content:\n"
        "| A | B | C | D | E | F | G | H | I | J | K | L | M | Possible causes | Remedy14) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| - | - | - | - | - | - | - | ✘ | - | ✘ | - | - | - | Pump is warped | Re-align pump |\n"
        "| - | - | - | - | - | - | - | - | - | ✘ | - | - | - | Increased axial thrust | Check duty point |\n"
        "| - | - | - | - | - | - | - | - | - | ✘ | - | - | - | Unsuitable lubricant | Change lubricant |"
    )

    annotated = ag.annotate_table_columns(context)

    assert "EXPLICIT ROW-TO-COLUMN MAPPING" in annotated
    assert "Marked columns: H, J | Unmarked columns: A, B, C, D, E, F, G, I, K, L, M | Possible causes: Pump is warped" in annotated
    assert "Marked columns: J | Unmarked columns: A, B, C, D, E, F, G, H, I, K, L, M | Possible causes: Increased axial thrust" in annotated
    assert "Marked columns: J | Unmarked columns: A, B, C, D, E, F, G, H, I, K, L, M | Possible causes: Unsuitable lubricant" in annotated
    # Original Markdown table remains verbatim
    assert "| - | - | - | - | - | - | - | - | - | ✘ | - | - | - | Increased axial thrust |" in annotated


def test_annotate_table_columns_skips_non_matrix_spec_table():
    context = (
        "[S2]\n"
        "Document: KSB GAMMA Manual\n"
        "Page: 37\n"
        "Content:\n"
        "| Sensors | Warning value | Cut-out value |\n"
        "| --- | --- | --- |\n"
        "| Vibrations < 200 kW | 6.3 | 9.5 |\n"
    )
    assert ag.annotate_table_columns(context) == context


def test_validate_citations_clean_abstention_without_citations():
    context, sources = _sample_context_and_sources()
    answer = "The requested warranty claim phone number is not available in the retrieved manuals."

    result = ag._validate_citations(answer=answer, sources=sources, context=context)

    assert result["status"] == "abstained_no_citations"
    assert result["cited_source_ids"] == []
    assert result["abstention_claim_count"] == 1
    assert result["abstention_with_citations_count"] == 0
    assert result["warnings"] == []

    short_result = ag._validate_citations(
        answer="Not available in the retrieved manuals.",
        sources=sources,
        context=context,
    )
    assert short_result["status"] == "abstained_no_citations"
    assert short_result["abstention_claim_count"] == 1


def test_validate_citations_flags_citations_on_abstention_statements():
    context, sources = _sample_context_and_sources()
    answer = (
        "The replacement shipping fee is not specified in the provided context. [S1][S3]"
    )

    result = ag._validate_citations(answer=answer, sources=sources, context=context)

    assert result["status"] == "valid_ids_with_warnings"
    assert result["abstention_claim_count"] == 1
    assert result["abstention_with_citations_count"] == 1
    assert any("Abstention statement should not cite" in w for w in result["warnings"])


def test_prompt_enforces_table_and_specific_value_grounding():
    context, sources = _sample_context_and_sources()
    prompt = ag._build_user_prompt(
        "What is the warranty claim phone number and replacement shipping fee?",
        context,
        sources,
    )

    assert "TABLE COLUMN ALIGNMENT" in ag.SYSTEM_PROMPT
    assert "regional sales or branch office phone number" in ag.SYSTEM_PROMPT
    assert "NO source citations attached" in prompt
    assert "phone number, price, value, spec, model number, or interval" in prompt


def test_table_chunking_preserves_headers_and_column_alignment():
    from backend.app.chunking import create_table_chunks

    record = {
        "table_id": "test_doc__p53_t1",
        "document_id": "test_doc",
        "document_name": "Test Manual",
        "category": "pumps",
        "page_number": 53,
        "headers": ["A", "H", "J", "Possible causes"],
        "rows": [
            ["-", "✘", "✘", "Pump warped"],
            ["-", "-", "✘", "Increased axial thrust"],
        ],
    }

    chunks = create_table_chunks(record, chunk_size=1200)
    assert len(chunks) == 1
    content = chunks[0]["content"]
    assert "| A | H | J | Possible causes |" in content
    assert "| - | ✘ | ✘ | Pump warped |" in content
    assert "| - | - | ✘ | Increased axial thrust |" in content
    assert chunks[0]["table_headers"] == ["A", "H", "J", "Possible causes"]
