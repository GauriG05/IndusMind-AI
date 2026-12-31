"""Tests for RAG grounding, evidence-sufficiency gating, BM25 filtering, and API abstention."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.app.api import main as api_main
from backend.app.generation import answer_generator as ag
from backend.app.workflows import industrial_graph as ig
from backend.app.retrieval.bm25_search import (
    BM25_STOPWORDS,
    bm25_search,
    build_bm25_index,
    tokenize,
)
from backend.app.retrieval.context_builder import build_context
from backend.app.retrieval.hybrid_search import reciprocal_rank_fusion


_GRUNDFOS_JAPAN_DIRECTORY = (
    "Hungary\nGRUNDFOS Hungária Kft.\nPhone: +36-23 511 110\nTelefax: +36-23 511 111\n"
    "India\nGRUNDFOS Pumps India Private Limited\nPhone: +91-44 2496 6800\n"
    "Indonesia\nPT. GRUNDFOS POMPA\nPhone: +62 21-469-51900\nTelefax: +62 21-460 6910\n"
    "Italy\nGRUNDFOS Pompe Italia S.r.l.\nTel.: +39-02-95838112\nTelefax: +39-02-95309290\n"
    "Japan\nGRUNDFOS Pumps K.K.\n1-2-3, Shin-Miyakoda, Kita-ku, Hamamatsu\n431-2103 Japan\n"
    "Phone: +81 53 428 4760\nTelefax: +81 53 428 5005\n"
)


def _japan_context_data(semantic_distance: float | None = 0.6768, reranker_score: float = 0.6704):
    chunk = {
        "chunk_id": "grundfos_p71_c5",
        "content": _GRUNDFOS_JAPAN_DIRECTORY,
        "metadata": {
            "document_id": "grundfos_manual",
            "document_name": "Grundfos CR Manual",
            "page_number": 71,
        },
        "reranker_score": reranker_score,
    }
    if semantic_distance is not None:
        chunk["semantic_distance"] = semantic_distance
    return build_context([chunk])


# ---------------------------------------------------------------------------
# BM25 stopword filtering and content-term matching
# ---------------------------------------------------------------------------


def test_bm25_tokenize_removes_stopwords_but_keeps_operational_terms():
    tokens = tokenize("What is the cause of no flow and low discharge pressure?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "of" not in tokens
    assert "and" not in tokens
    # Operational/polarity terms remain intact
    for term in ("no", "low", "off", "on", "out", "over", "under", "high", "not"):
        assert term not in BM25_STOPWORDS
    assert "no" in tokens
    assert "low" in tokens
    assert "cause" in tokens
    assert "flow" in tokens
    assert "discharge" in tokens
    assert "pressure" in tokens


def test_bm25_search_returns_empty_for_stopword_only_query():
    chunks = [
        {"chunk_id": "c1", "content": "The pump is in operation for a motor of high power."},
    ]
    bm25, _ = build_bm25_index(chunks)
    assert bm25_search("What is the of in?", chunks, bm25, top_k=5) == []


def test_bm25_search_ignores_stopword_only_matches_and_tracks_matched_terms():
    chunks = [
        {"chunk_id": "c_stop", "content": "What is the output of this unit for a process?"},
        {"chunk_id": "c_cav", "content": "Cavitation causes rattling noise in centrifugal pump suction."},
        {"chunk_id": "c_tx", "content": "Transformer oil dielectric strength test interval."},
        {"chunk_id": "c_sw", "content": "Switchgear grounding blade safety interlock procedure."},
    ]
    bm25, _ = build_bm25_index(chunks)
    results = bm25_search(
        "What are the possible causes of cavitation in a centrifugal pump?",
        chunks,
        bm25,
        top_k=5,
    )
    assert len(results) == 1
    assert results[0]["chunk_id"] == "c_cav"
    assert "cavitation" in results[0]["matched_terms"]
    assert "centrifugal" in results[0]["matched_terms"]
    assert "pump" in results[0]["matched_terms"]
    assert results[0]["query_term_count"] == 5


# ---------------------------------------------------------------------------
# Score preservation across RRF and context_builder
# ---------------------------------------------------------------------------


def test_rrf_preserves_semantic_distance_and_bm25_score():
    sem = [
        {
            "chunk_id": "c1",
            "content": "Pump cavitation causes noise.",
            "metadata": {"document_id": "d1", "page_number": 54},
            "distance": 0.34,
        }
    ]
    bm = [
        {
            "chunk_id": "c1",
            "content": "Pump cavitation causes noise.",
            "metadata": {"document_id": "d1", "page_number": 54},
            "score": 15.6,
            "matched_terms": ["cavitation", "pump"],
            "query_term_count": 3,
        }
    ]
    fused = reciprocal_rank_fusion(sem, bm)
    assert len(fused) == 1
    assert fused[0]["semantic_distance"] == 0.34
    assert fused[0]["bm25_score"] == 15.6
    assert fused[0]["bm25_matched_terms"] == ["cavitation", "pump"]
    assert fused[0]["bm25_query_term_count"] == 3


def test_build_context_preserves_retrieval_signals_without_breaking_keys():
    ctx = build_context([
        {
            "chunk_id": "c1",
            "content": "Vibration fault entry.",
            "metadata": {"document_id": "d1", "document_name": "Manual", "page_number": 53},
            "semantic_distance": 0.38,
            "bm25_score": 12.4,
            "bm25_matched_terms": ["vibration"],
            "reranker_score": 0.302,
            "rrf_score": 0.032,
        }
    ])
    for key in ("context", "sources", "source_count", "chunk_count", "retrieval_signals"):
        assert key in ctx
    sig = ctx["retrieval_signals"]
    assert sig["has_semantic_distances"] is True
    assert sig["min_semantic_distance"] == 0.38
    assert sig["max_reranker_score"] == 0.302
    assert sig["max_bm25_score"] == 12.4
    assert sig["chunks"][0]["chunk_id"] == "c1"


# ---------------------------------------------------------------------------
# Evidence-sufficiency gating (no global reranker threshold)
# ---------------------------------------------------------------------------


def test_evidence_gate_rejects_japan_even_with_high_reranker_score():
    ctx = _japan_context_data(semantic_distance=0.6768, reranker_score=0.6704)
    ev = ag.assess_evidence_sufficiency("What is the capital of Japan?", ctx["context"], ctx["retrieval_signals"])
    assert ev["sufficient"] is False
    assert ev["reason"] == "semantic_distance_exceeded"

    # Even without semantic distance telemetry, contact-directory boilerplate filter rejects it.
    ctx_no_dist = _japan_context_data(semantic_distance=None, reranker_score=0.6704)
    ev_no_dist = ag.assess_evidence_sufficiency(
        "What is the capital of Japan?",
        ctx_no_dist["context"],
        ctx_no_dist["retrieval_signals"],
    )
    assert ev_no_dist["sufficient"] is False
    assert ev_no_dist["reason"] == "boilerplate_only_context"


def test_evidence_gate_allows_legitimate_contact_query():
    ctx = _japan_context_data(semantic_distance=0.2393, reranker_score=0.80)
    ev = ag.assess_evidence_sufficiency(
        "What is the phone number for Grundfos Japan?",
        ctx["context"],
        ctx["retrieval_signals"],
    )
    assert ev["sufficient"] is True
    assert ev["is_contact_query"] is True


def test_evidence_gate_rejects_ood_queries_and_generate_answer_skips_llm():
    for question, dist in [
        ("What is the capital of Japan?", 0.6768),
        ("What is the recommended maintenance interval for a Tesla electric vehicle battery?", 0.5080),
        ("Who won the 2022 FIFA World Cup?", 0.6953),
        ("What is the torque spec for a Toyota Corolla wheel nut?", 0.4805),
    ]:
        ctx = build_context([
            {
                "chunk_id": "c1",
                "content": "Standard industrial pump bearing lubrication notes.",
                "metadata": {"document_id": "d1", "document_name": "Pump Manual", "page_number": 10},
                "semantic_distance": dist,
                "reranker_score": 0.67,
            }
        ])
        with patch.object(ag, "_call_ollama", side_effect=AssertionError("LLM must not be called")), \
             patch.object(ag, "_call_groq", side_effect=AssertionError("LLM must not be called")):
            result = ag.generate_answer(question, ctx)
        assert result["answer"] == ag.ABSTENTION_TEXT
        assert result["sources"] == []
        assert result["source_count"] == 0
        assert result["chunk_count"] == 0
        assert result["cited_source_ids"] == []
        assert result["invalid_citations"] == []
        assert result["generation_mode"] == "abstained_insufficient_evidence"
        assert result["citation_validation"]["status"] == "abstained_no_citations"
        assert result["citation_validation"]["factual_verification_performed"] is False


def test_evidence_gate_allows_low_reranker_score_when_semantically_relevant():
    ctx = build_context([
        {
            "chunk_id": "c_cav",
            "content": "The pump inlet pressure is too low (cavitation). Check the inlet conditions.",
            "metadata": {"document_id": "grundfos", "document_name": "Grundfos Manual", "page_number": 23},
            "semantic_distance": 0.3850,
            "reranker_score": 0.1367,
        }
    ])
    ev = ag.assess_evidence_sufficiency(
        "What are the possible causes of cavitation in a centrifugal pump?",
        ctx["context"],
        ctx["retrieval_signals"],
    )
    assert ev["sufficient"] is True


# ---------------------------------------------------------------------------
# Citation validation zero-overlap blind spot & abstention enforcement
# ---------------------------------------------------------------------------


def test_validate_citations_flags_zero_overlap_unsupported_claim():
    sources = [
        {"source_id": "S4", "document_id": "grundfos", "document_name": "Grundfos CR Manual", "page_number": 71}
    ]
    context = (
        "[S4]\n"
        "Document: Grundfos CR Manual\n"
        "Page: 71\n"
        "Content:\n"
        "GRUNDFOS Pumps K.K., Hamamatsu. Phone: +81 53 428 4760."
    )
    res = ag._validate_citations("The capital of Japan is Tokyo. [S4]", sources, context)
    assert res["status"] == "valid_ids_with_warnings"
    assert res["factual_verification_performed"] is False
    assert res["unsupported_claim_count"] == 1
    assert res["claims"][0]["unsupported_claim"] is True
    assert any("Unsupported citation" in w for w in res["warnings"])


def test_generate_answer_overrides_ungrounded_llm_answer_with_abstention():
    sources = [
        {"source_id": "S4", "document_id": "grundfos", "document_name": "Grundfos CR Manual", "page_number": 71}
    ]
    # Include a non-boilerplate snippet mentioning "capital" so the pre-gate passes
    # and we explicitly test the post-generation enforcement layer.
    context_data = {
        "context": (
            "[S4]\n"
            "Document: Grundfos CR Manual\n"
            "Page: 71\n"
            "Content:\n"
            "Capital equipment depreciation schedule for centrifugal pump systems."
        ),
        "sources": sources,
        "source_count": 1,
        "chunk_count": 1,
        "retrieval_signals": {
            "has_semantic_distances": True,
            "min_semantic_distance": 0.40,
            "has_reranker_scores": True,
            "max_reranker_score": 0.67,
            "has_bm25_scores": False,
            "max_bm25_score": None,
            "chunks": [],
        },
    }
    # Pretend LLM hallucinated a Tokyo answer with zero overlap on "Tokyo"/"Japan"
    with patch.object(ag, "_call_ollama", return_value="Tokyo is the largest metropolitan city in Honshu. [S4]"), \
         patch.object(ag.settings, "llm_provider", "ollama"):
        result = ag.generate_answer("What is the capital cost?", context_data)

    assert result["answer"] == ag.ABSTENTION_TEXT
    assert result["sources"] == []
    assert result["source_count"] == 0
    assert result["chunk_count"] == 0
    assert result["cited_source_ids"] == []
    assert result["generation_mode"] == "abstained_ungrounded_output"
    assert result["citation_validation"]["status"] == "abstained_no_citations"
    assert result["citation_validation"]["factual_verification_performed"] is False


def test_generate_answer_strips_citations_from_abstention_response():
    context_data = {
        "context": (
            "[S1]\n"
            "Document: KSB Manual\n"
            "Page: 62\n"
            "Content:\n"
            "KSB warranty terms apply according to contract."
        ),
        "sources": [
            {"source_id": "S1", "document_id": "ksb", "document_name": "KSB Manual", "page_number": 62}
        ],
        "source_count": 1,
        "chunk_count": 1,
    }
    with patch.object(
        ag,
        "_call_ollama",
        return_value="The warranty claim phone number is not available in the retrieved manuals. [S1]",
    ), patch.object(ag.settings, "llm_provider", "ollama"):
        result = ag.generate_answer("What is the warranty claim phone number?", context_data)

    assert result["answer"] == ag.ABSTENTION_TEXT
    assert result["sources"] == []
    assert result["source_count"] == 0
    assert result["cited_source_ids"] == []
    assert result["citation_validation"]["status"] == "abstained_no_citations"


def test_build_user_prompt_cleans_pdf_spacing_and_warns_against_self_cause():
    context = (
        "[S1]\n"
        "Document: KSB Manual\n"
        "Page: 54\n"
        "Content:\n"
        "R educe flow velocity. C heck suction line."
    )
    sources = [{"source_id": "S1", "document_id": "ksb", "document_name": "KSB Manual", "page_number": 54}]
    prompt = ag._build_user_prompt("What causes cavitation?", context, sources)
    assert "Reduce flow velocity." in prompt
    assert "Check suction line." in prompt
    assert "R educe" not in prompt
    assert "never list the asked phenomenon as a cause of itself" in prompt


# ---------------------------------------------------------------------------
# FastAPI /ask endpoint abstention contract
# ---------------------------------------------------------------------------


def test_api_ask_returns_200_abstention_with_empty_sources_when_no_chunks():
    mock_collection = MagicMock()
    mock_collection.count.return_value = 1

    with patch.object(api_main, "get_chroma_client", return_value=MagicMock()), \
         patch.object(api_main, "get_collection", return_value=mock_collection), \
         patch.object(api_main, "load_chunks", return_value=[{"chunk_id": "c1", "content": "test"}]), \
         patch.object(api_main, "build_bm25_index", return_value=(MagicMock(), [])), \
         patch.object(ig, "hybrid_search", return_value=[]) as mock_hybrid, \
         patch.object(ig, "rerank_results", return_value=[]):
        with TestClient(api_main.app) as client:
            resp = client.post("/ask", json={"question": "What is the capital of Japan?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == ag.ABSTENTION_TEXT
    assert body["sources"] == []
    assert body["source_count"] == 0
    assert body["cited_source_ids"] == []
    assert body["generation_mode"] == "abstained_insufficient_evidence"
    assert body["citation_validation"]["status"] == "abstained_no_citations"
    # Confirms startup ChromaDB collection was reused instead of reopened
    assert mock_hybrid.call_args.kwargs.get("collection") is mock_collection


def test_api_ask_returns_200_abstention_when_evidence_gate_rejects():
    mock_collection = MagicMock()
    mock_collection.count.return_value = 1
    fake_chunk = {
        "chunk_id": "c_jp",
        "content": _GRUNDFOS_JAPAN_DIRECTORY,
        "metadata": {"document_id": "grundfos", "document_name": "Grundfos Manual", "page_number": 71},
        "semantic_distance": 0.6768,
        "reranker_score": 0.6704,
    }

    with patch.object(api_main, "get_chroma_client", return_value=MagicMock()), \
         patch.object(api_main, "get_collection", return_value=mock_collection), \
         patch.object(api_main, "load_chunks", return_value=[{"chunk_id": "c_jp", "content": _GRUNDFOS_JAPAN_DIRECTORY}]), \
         patch.object(api_main, "build_bm25_index", return_value=(MagicMock(), [])), \
         patch.object(ig, "hybrid_search", return_value=[fake_chunk]), \
         patch.object(ig, "rerank_results", return_value=[fake_chunk]), \
         patch.object(ag, "_call_ollama", side_effect=AssertionError("LLM must not be called")):
        with TestClient(api_main.app) as client:
            resp = client.post("/ask", json={"question": "What is the capital of Japan?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == ag.ABSTENTION_TEXT
    assert body["sources"] == []
    assert body["source_count"] == 0
    assert body["cited_source_ids"] == []
    assert body["generation_mode"] == "abstained_insufficient_evidence"
    assert body["citation_validation"]["factual_verification_performed"] is False


# ---------------------------------------------------------------------------
# Cavitation row-level filtering & unrelated fault-table contamination
# ---------------------------------------------------------------------------

_KSB_P54_TABLE_BLOCK = (
    "[S1]\n"
    "Document: KSB GAMMA Pump Operation Installation Manual\n"
    "Page: 54\n"
    "Content:\n"
    "Document: KSB GAMMA Pump Operation Installation Manual | Category: pumps | Page: 54 | Section: 8 Trouble-shooting\n\n"
    "Legend: A=Pump discharge pressure is too low; B=Excessive discharge pressure; "
    "C=Excessive flow rate; D=Insufficient flow rate; E=Excessive power consumption; "
    "F=Pump is running, but does not deliver; G=Pump stops during operation; "
    "H=Vibrations and noise during pump operation; I=Impermissible temperature increase in the pump; "
    "J=Excessive bearing temperature; K=Excessive leakage at the shaft seal; "
    "L=Motor is overloaded; M=Leakage at the pump.\n"
    "Footnote 14): Pump pressure must be released before attempting to remedy faults on parts which are subjected to pressure.\n\n"
    "| A | B | C | D | E | F | G | H | I | J | K | L | M | Possible causes | Remedy14) |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    "| ✘ | - | - | ✘ | - | ✘ | ✘ | ✘ | - | - | - | - | - | Air intake at pump inlet | ▪ Correct suction conditions. ▪ R educe flow velocity at suction line inlet. ▪ Increase suction head. |\n"
    "| - | - | - | - | - | - | - | ✘ | - | - | - | - | - | Cavitation (rattling noise) | ▪ Correct suction conditions. ▪ Check operating mode. ▪ Increase suction head. ▪ Install pump at a lower level. |\n"
    "| - | - | - | - | - | - | - | ✘ | - | ✘ | - | - | - | Foundation not rigid enough | ▪ Check. ▪ Adjust. |\n"
    "| ✘ | - | - | ✘ | - | ✘ | ✘ | ✘ | - | - | - | - | - | Impermissible parallel operation | ▪ Re-adjust to duty point. ▪ Adjust pump characteristic H. |\n"
    "| - | - | - | - | - | - | - | ✘ | - | - | ✘ | - | - | Shaft is out of true. | ▪ Replace. |"
)

_GRUNDFOS_P23_CHUNK_1 = (
    "[S2]\n"
    "Document: Grundfos CR CRI CRN 037 75kW Installation Operating Manual\n"
    "Page: 23\n"
    "Content:\n"
    "5.\nThe pump performance\nis not constant.\n"
    "a)\nThe pump inlet pressure is too\nlow (cavitation).\nCheck the inlet conditions.\n"
    "b)\nThe inlet pipe or pump is partly\nblocked by impurities.\nClean the inlet pipe or pump.\n"
    "8.\nLeakage in shaft seal.\n"
    "a)\nThe shaft seal is defective.\nReplace the shaft seal.\n"
    "9."
)

_GRUNDFOS_P23_CHUNK_2 = (
    "[S2]\n"
    "Document: Grundfos CR CRI CRN 037 75kW Installation Operating Manual\n"
    "Page: 23\n"
    "Content:\n"
    "8.\nLeakage in shaft seal.\n"
    "a)\nThe shaft seal is defective.\nReplace the shaft seal.\n"
    "9.\nNoise.\n"
    "a)\nCavitation.\nCheck the inlet conditions.\n"
    "b)\nThe pump does not rotate freely due to incorrect pump shaft position.\nAdjust the pump shaft.\n"
    "Fault\nCause\nRemedy"
)

_KSB_P6_PREVENTION = (
    "[S3]\n"
    "Document: KSB GAMMA Pump Operation Installation Manual\n"
    "Page: 6\n"
    "Content:\n"
    "▪ Do not throttle the flow rate on the suction side of the pump (to prevent cavitation damage)."
)

_CAVITATION_SOURCES = [
    {"source_id": "S1", "document_id": "ksb", "document_name": "KSB GAMMA Pump Operation Installation Manual", "page_number": 54},
    {"source_id": "S2", "document_id": "grundfos", "document_name": "Grundfos CR CRI CRN 037 75kW Installation Operating Manual", "page_number": 23},
    {"source_id": "S3", "document_id": "ksb", "document_name": "KSB GAMMA Pump Operation Installation Manual", "page_number": 6},
]


def test_filter_fault_matrix_rows_isolates_cavitation_and_excludes_shaft_row():
    filtered, info = ag.filter_fault_tables_for_query(
        "What are the possible causes of cavitation in a centrifugal pump?",
        _KSB_P54_TABLE_BLOCK,
    )
    assert info["applied"] is False  # keeps LLM path active
    assert info["row_filtered"] is True
    assert info["source_ids_row_filtered"] == ["S1"]
    assert "cavitation" in info["matched_row_terms"]
    assert "Cavitation (rattling noise)" in filtered
    assert "Correct suction conditions." in filtered
    assert "Increase suction head." in filtered
    assert "Install pump at a lower level." in filtered
    assert "H (Vibrations and noise during pump operation)" in filtered
    assert "Footnote 14):" in filtered
    # Unrelated rows and unrelated legend labels must be excluded.
    assert "Shaft is out of true" not in filtered
    assert "Foundation not rigid enough" not in filtered
    assert "Impermissible parallel operation" not in filtered
    assert "Air intake at pump inlet" not in filtered
    assert "shaft seal" not in filtered.lower()
    assert len(info["excluded_row_entries"]) == 4


def test_filter_numbered_fault_block_isolates_cavitation_and_excludes_shaft_seal():
    context = _GRUNDFOS_P23_CHUNK_1 + "\n\n" + _GRUNDFOS_P23_CHUNK_2
    filtered, info = ag.filter_fault_tables_for_query(
        "What are the possible causes of cavitation in a centrifugal pump?",
        context,
    )
    assert info["row_filtered"] is True
    assert "The pump inlet pressure is too low (cavitation). Check the inlet conditions." in filtered
    assert "Noise. a) Cavitation. Check the inlet conditions." in filtered
    assert "Leakage in shaft seal" not in filtered
    assert "Replace the shaft seal" not in filtered
    assert "incorrect pump shaft position" not in filtered
    assert "blocked by impurities" not in filtered


def test_build_user_prompt_for_cavitation_contains_no_shaft_leakage():
    context = "\n\n".join([_KSB_P54_TABLE_BLOCK, _GRUNDFOS_P23_CHUNK_1, _GRUNDFOS_P23_CHUNK_2, _KSB_P6_PREVENTION])
    prompt = ag._build_user_prompt(
        "What are the possible causes of cavitation in a centrifugal pump?",
        context,
        _CAVITATION_SOURCES,
    )
    assert "Cavitation (rattling noise)" in prompt
    assert "inlet pressure is too low (cavitation)" in prompt
    assert "Do not throttle the flow rate on the suction side" in prompt
    assert "Shaft is out of true" not in prompt
    assert "Replace the shaft seal" not in prompt
    assert "shaft seal" not in prompt.lower()


def test_validate_citations_flags_excluded_row_leak_even_with_valid_id():
    context = "\n\n".join([_KSB_P54_TABLE_BLOCK, _GRUNDFOS_P23_CHUNK_2])
    filtered, info = ag.filter_fault_tables_for_query(
        "What are the possible causes of cavitation in a centrifugal pump?",
        context,
    )
    val = ag._validate_citations(
        "Shaft is out of true: Replace the shaft seal. [S1]",
        _CAVITATION_SOURCES[:2],
        filtered,
        excluded_fault_rows=info["excluded_row_entries"],
        matched_row_terms=info["matched_row_terms"],
    )
    assert val["status"] == "valid_ids_with_warnings"
    assert val["factual_verification_performed"] is False
    assert val["unrelated_claim_count"] == 1
    assert val["claims"][0]["unrelated_fault_leak"] is True
    assert any("Unrelated fault-table row leaked" in w for w in val["warnings"])


def test_generate_answer_strips_leaked_shaft_is_out_of_true_claim():
    context = "\n\n".join([_KSB_P54_TABLE_BLOCK, _GRUNDFOS_P23_CHUNK_1, _GRUNDFOS_P23_CHUNK_2, _KSB_P6_PREVENTION])
    context_data = {
        "context": context,
        "sources": _CAVITATION_SOURCES,
        "source_count": 3,
        "chunk_count": 4,
    }
    mocked_llm = (
        "- Pump inlet pressure is too low (cavitation); remedy: check the inlet conditions. [S2]\n"
        "- Cavitation (rattling noise) is listed with remedies: Correct suction conditions. Check operating mode. Increase suction head. Install pump at a lower level. [S1]\n"
        "- Shaft is out of true: Replace the shaft seal. [S1]"
    )
    with patch.object(ag, "_call_ollama", return_value=mocked_llm), \
         patch.object(ag.settings, "llm_provider", "ollama"):
        result = ag.generate_answer(
            "What are the possible causes of cavitation in a centrifugal pump?",
            context_data,
            deterministic_row_synthesis=False,
        )

    assert "Shaft is out of true" not in result["answer"]
    assert "Replace the shaft seal" not in result["answer"]
    assert "inlet pressure is too low" in result["answer"]
    assert "Correct suction conditions." in result["answer"]
    assert result["citation_validation"]["unrelated_claim_count"] == 0
    assert result["citation_validation"]["factual_verification_performed"] is False


def test_generate_answer_abstains_when_only_excluded_fault_row_leaked():
    context_data = {
        "context": _KSB_P54_TABLE_BLOCK,
        "sources": [_CAVITATION_SOURCES[0]],
        "source_count": 1,
        "chunk_count": 1,
    }
    with patch.object(ag, "_call_ollama", return_value="- Shaft is out of true: Replace the shaft seal. [S1]"), \
         patch.object(ag.settings, "llm_provider", "ollama"):
        result = ag.generate_answer(
            "What are the possible causes of cavitation in a centrifugal pump?",
            context_data,
            deterministic_row_synthesis=False,
        )

    assert result["answer"] == ag.ABSTENTION_TEXT
    assert result["sources"] == []
    assert result["source_count"] == 0
    assert result["cited_source_ids"] == []
    assert result["generation_mode"] == "abstained_ungrounded_output"
    assert result["citation_validation"]["status"] == "abstained_no_citations"


def test_cavitation_row_filter_preserves_deterministic_vibration_mode():
    context_data = {
        "context": _KSB_P54_TABLE_BLOCK,
        "sources": [{"source_id": "S1", "document_id": "synthetic_ksb", "document_name": "KSB Manual", "page_number": 54}],
        "source_count": 1,
        "chunk_count": 1,
    }
    with patch.object(ag, "_call_ollama", side_effect=AssertionError("LLM must not be called")):
        result = ag.generate_answer(
            "What are the causes of excessive vibration in an industrial pump?",
            context_data,
        )
    assert result["generation_mode"] == "deterministic_fault_table"
    assert result["provider"] == "deterministic_table_filter"
    # Both cavitation and shaft-out-of-true are legitimately marked in column H (vibrations/noise).
    assert "Cavitation (rattling noise)" in result["answer"]
    assert "Shaft is out of true." in result["answer"]
    assert result["citation_validation"]["status"] == "valid_ids_only"


def test_cavitation_answer_completeness_structure_dedup_and_citations():
    ksb_p6_with_noise = (
        "[S3]\n"
        "Document: KSB GAMMA Pump Operation Installation Manual\n"
        "Page: 6\n"
        "Content:\n"
        "c).\n\n"
        "▪ Observe the minimum flow rate and maximum flow rate indicated in the data sheet\n"
        "or product literature (to prevent overheating, mechanical seal damage, cavitation\n"
        "damage, bearing damage, etc).\n\n"
        "▪ Do not throttle the flow rate on the suction side of the pump (to prevent cavitation\n"
        "damage).\n\n"
        "▪ Consult the manufacturer about any use or mode of operation not described in the\n"
        "data sheet or product literature.\n"
        "2.4\n"
        "Personnel qualification and training\n"
        "All personnel involved must be fully qualified."
    )
    doe_p24 = (
        "[S4]\n"
        "Document: DOE Motor and Drive System Sourcebook\n"
        "Page: 24\n"
        "Content:\n"
        "Centrifugal pumps are the type most commonly used, primarily because they are low in cost."
    )
    sources = list(_CAVITATION_SOURCES) + [
        {"source_id": "S4", "document_id": "doe", "document_name": "DOE Motor and Drive System Sourcebook", "page_number": 24}
    ]
    context_data = {
        "context": "\n\n".join([_KSB_P54_TABLE_BLOCK, _GRUNDFOS_P23_CHUNK_1, _GRUNDFOS_P23_CHUNK_2, ksb_p6_with_noise, doe_p24]),
        "sources": sources,
        "source_count": 4,
        "chunk_count": 5,
    }

    with patch.object(ag, "_call_ollama", side_effect=AssertionError("LLM must not be called")), \
         patch.object(ag, "_call_groq", side_effect=AssertionError("LLM must not be called")):
        result = ag.generate_answer(
            "What are the possible causes of cavitation in a centrifugal pump?",
            context_data,
        )

    assert result["generation_mode"] == "deterministic_row_filtered_fault"
    assert result["provider"] == "deterministic_row_filter"
    answer = result["answer"]

    # Section separation
    assert "Causes / Associated Conditions:" in answer
    assert "Remedies:" in answer
    assert "Prevention Guidance:" in answer
    assert answer.index("Causes / Associated Conditions:") < answer.index("Remedies:") < answer.index("Prevention Guidance:")

    # Grundfos p23 low inlet pressure associated with cavitation [S2]
    assert "The pump inlet pressure is too low (cavitation)" in answer
    assert "not as a cause of cavitation itself" in answer
    assert "[S2]" in answer

    # All four KSB p54 remedies accurately cited to [S1]
    for remedy in (
        "Correct suction conditions. [S1]",
        "Check operating mode. [S1]",
        "Increase suction head. [S1]",
        "Install pump at a lower level. [S1]",
    ):
        assert remedy in answer

    # Footnote 14 deterministically cites [S1]
    assert "Footnote 14):" in answer and "[S1]" in answer.split("Footnote 14):")[1].splitlines()[0]

    # KSB p6 suction-side throttling prevention clearly labeled and cited [S3]
    prevention_section = answer.split("Prevention Guidance:")[1]
    assert "Do not throttle the flow rate on the suction side of the pump (to prevent cavitation damage). [S3]" in prevention_section
    assert "Observe the minimum flow rate and maximum flow rate" in prevention_section
    assert "[S3]" in prevention_section

    # Deduplication: "Check the inlet conditions." must appear once
    assert answer.count("Check the inlet conditions.") == 1

    # No unrelated leakage or generic manufacturer advice
    assert "Shaft is out of true" not in answer
    assert "Replace the shaft seal" not in answer
    assert "shaft seal" not in answer.lower()
    assert "Consult the manufacturer" not in answer
    assert "Personnel qualification" not in answer
    assert "low in cost" not in answer

    # Citations validated honestly
    assert set(result["cited_source_ids"]) == {"S1", "S2", "S3"}
    assert "S4" not in result["cited_source_ids"]
    assert result["invalid_citations"] == []
    assert result["citation_validation"]["unrelated_claim_count"] == 0
    assert result["citation_validation"]["status"] == "valid_ids_only"
    assert result["citation_validation"]["factual_verification_performed"] is False


def test_extract_relevant_prose_items_drops_unrelated_bullets_and_deduplicates():
    context = (
        "[S3]\nDocument: KSB Manual\nPage: 6\nContent:\n"
        "▪ Do not throttle the flow rate on the suction side of the pump (to prevent cavitation damage).\n\n"
        "▪ Do not throttle the flow rate on the suction side of the pump (to prevent cavitation damage).\n\n"
        "▪ Consult the manufacturer about any use or mode of operation.\n"
        "2.4\nPersonnel qualification and training."
    )
    prevention, other = ag._extract_relevant_prose_items(context, ["cavitation"], skip_source_ids={"S1", "S2"})
    assert len(prevention) == 1
    assert prevention[0][0] == "S3"
    assert "Do not throttle the flow rate on the suction side" in prevention[0][1]
    assert other == []
