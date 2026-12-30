"""Tests for RAG grounding, evidence-sufficiency gating, BM25 filtering, and API abstention."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.app.api import main as api_main
from backend.app.generation import answer_generator as ag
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
         patch.object(api_main, "hybrid_search", return_value=[]) as mock_hybrid, \
         patch.object(api_main, "rerank_results", return_value=[]):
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
         patch.object(api_main, "hybrid_search", return_value=[fake_chunk]), \
         patch.object(api_main, "rerank_results", return_value=[fake_chunk]), \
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
