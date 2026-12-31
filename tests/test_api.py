
"""Tests for the hardened FastAPI API core (schemas, health, errors, CORS, request ID)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api import main as api_main
from backend.app.config import Settings
from backend.app.generation import answer_generator as ag
from backend.app.workflows import industrial_graph as ig


def _mock_ready_collection(count: int = 10) -> MagicMock:
    collection = MagicMock()
    collection.count.return_value = count
    return collection


def _sample_chunk(
    distance: float = 0.32,
    reranker_score: float = 0.45,
) -> dict:
    return {
        "chunk_id": "ksb_p53_c1",
        "content": "Pump distortion causes vibration. Re-align pump and drive.",
        "metadata": {
            "document_id": "ksb_gamma",
            "document_name": "KSB GAMMA Manual",
            "page_number": 53,
            "source_file": "ksb_gamma.pdf",
        },
        "semantic_distance": distance,
        "reranker_score": reranker_score,
        "rrf_score": 0.032,
    }


def _patch_startup(collection=None, chunks=None):
    if collection is None:
        collection = _mock_ready_collection()

    if chunks is None:
        chunks = [_sample_chunk()]

    return (
        patch.object(
            api_main,
            "get_chroma_client",
            return_value=MagicMock(),
        ),
        patch.object(
            api_main,
            "get_collection",
            return_value=collection,
        ),
        patch.object(
            api_main,
            "load_chunks",
            return_value=chunks,
        ),
        patch.object(
            api_main,
            "build_bm25_index",
            return_value=(MagicMock(), []),
        ),
    )


# ---------------------------------------------------------------------------
# Root endpoint & request ID / latency middleware
# ---------------------------------------------------------------------------


def test_root_endpoint_schema_and_request_headers():
    p1, p2, p3, p4 = _patch_startup()

    with p1, p2, p3, p4:
        with TestClient(api_main.app) as client:
            resp = client.get(
                "/",
                headers={"X-Request-ID": "req-abc_123"},
            )

    assert resp.status_code == 200
    assert resp.json() == {
        "message": "Welcome to IndusMind AI",
        "docs": "/docs",
    }
    assert resp.headers["X-Request-ID"] == "req-abc_123"
    assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0


def test_invalid_inbound_request_id_is_replaced():
    p1, p2, p3, p4 = _patch_startup()

    with p1, p2, p3, p4:
        with TestClient(api_main.app) as client:
            resp = client.get(
                "/",
                headers={"X-Request-ID": "bad header!\nwith-crlf"},
            )

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] != "bad header!\nwith-crlf"
    assert api_main._REQUEST_ID_RE.match(
        resp.headers["X-Request-ID"]
    )


# ---------------------------------------------------------------------------
# Liveness & readiness health checks
# ---------------------------------------------------------------------------


def test_liveness_returns_200_even_when_dependencies_uninitialized():
    client = TestClient(api_main.app)

    api_main.app.state.collection = None
    api_main.app.state.chunks = None
    api_main.app.state.bm25_index = None

    resp = client.get("/health/live")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "alive",
        "message": "IndusMind AI backend is running",
    }


def test_health_and_readiness_return_200_when_all_dependencies_ready():
    p1, p2, p3, p4 = _patch_startup()

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            api_main,
            "_check_ollama_availability",
            return_value=True,
        ),
    ):
        with TestClient(api_main.app) as client:
            api_main.app.state.settings = (
                api_main.app.state.settings.model_copy(
                    update={"llm_provider": "ollama"}
                )
            )

            for path in ("/health", "/health/ready"):
                resp = client.get(path)

                assert resp.status_code == 200

                body = resp.json()

                assert body["status"] == "healthy"
                assert body["liveness"] == "alive"
                assert body["readiness"] == "ready"
                assert body["checks"]["chroma_db"]["status"] == "ready"
                assert body["checks"]["chroma_db"]["count"] == 10
                assert body["checks"]["chunks"]["status"] == "ready"
                assert body["checks"]["chunks"]["count"] == 1
                assert body["checks"]["bm25_index"]["status"] == "ready"
                assert body["checks"]["industrial_graph"]["status"] == "ready"
                assert body["checks"]["llm"]["status"] == "available"


def test_health_degrades_gracefully_when_ollama_unreachable():
    p1, p2, p3, p4 = _patch_startup()

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            api_main,
            "_check_ollama_availability",
            return_value=False,
        ),
    ):
        with TestClient(api_main.app) as client:
            api_main.app.state.settings = (
                api_main.app.state.settings.model_copy(
                    update={"llm_provider": "ollama"}
                )
            )

            resp = client.get("/health")

            assert resp.status_code == 200

            body = resp.json()

            assert body["status"] == "degraded"
            assert body["readiness"] == "ready"
            assert body["checks"]["llm"]["status"] == "unavailable"


def test_health_does_not_probe_ollama_when_groq_is_configured():
    p1, p2, p3, p4 = _patch_startup()

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            api_main,
            "_check_ollama_availability",
            side_effect=AssertionError(
                "Must not probe Ollama"
            ),
        ),
    ):
        with TestClient(api_main.app) as client:
            api_main.app.state.settings = (
                api_main.app.state.settings.model_copy(
                    update={
                        "llm_provider": "groq",
                        "groq_api_key": "test-key",
                        "groq_model": "llama-3.1-8b-instant",
                    }
                )
            )

            resp = client.get("/health/ready")

            assert resp.status_code == 200

            body = resp.json()

            assert body["status"] == "healthy"
            assert body["readiness"] == "ready"
            assert body["llm_provider"] == "groq"
            assert body["checks"]["llm"]["status"] == "configured"


def test_health_returns_503_when_critical_dependencies_unavailable():
    client = TestClient(api_main.app)

    # Case 1: uninitialized state
    api_main.app.state.collection = None
    api_main.app.state.chunks = []
    api_main.app.state.bm25_index = None

    with patch.object(
        api_main,
        "_check_ollama_availability",
        return_value=True,
    ):
        resp = client.get("/health/ready")

    assert resp.status_code == 503

    body = resp.json()

    assert body["status"] == "unhealthy"
    assert body["readiness"] == "not_ready"
    assert body["checks"]["chroma_db"]["status"] == "unavailable"
    assert body["checks"]["chunks"]["status"] == "unavailable"
    assert body["checks"]["bm25_index"]["status"] == "unavailable"

    # Case 2: ChromaDB count() raises error
    broken_collection = MagicMock()
    broken_collection.count.side_effect = RuntimeError(
        "disk io failure"
    )

    api_main.app.state.collection = broken_collection
    api_main.app.state.chunks = [_sample_chunk()]
    api_main.app.state.bm25_index = MagicMock()

    with patch.object(
        api_main,
        "_check_ollama_availability",
        return_value=True,
    ):
        resp2 = client.get("/health")

    assert resp2.status_code == 503

    body2 = resp2.json()

    assert body2["checks"]["chroma_db"]["status"] == "unavailable"

    # Does not leak internal error text
    assert "disk io failure" not in resp2.text


def test_health_returns_503_when_industrial_graph_unavailable():
    client = TestClient(api_main.app)

    api_main.app.state.collection = _mock_ready_collection()
    api_main.app.state.chunks = [_sample_chunk()]
    api_main.app.state.bm25_index = MagicMock()
    api_main.app.state.industrial_graph = None

    with patch.object(
        api_main,
        "_check_ollama_availability",
        return_value=True,
    ):
        for path in ("/health", "/health/ready"):
            resp = client.get(path)

            assert resp.status_code == 503

            body = resp.json()

            assert body["status"] == "unhealthy"
            assert body["readiness"] == "not_ready"
            assert body["checks"]["chroma_db"]["status"] == "ready"
            assert body["checks"]["chunks"]["status"] == "ready"
            assert body["checks"]["bm25_index"]["status"] == "ready"
            assert body["checks"]["industrial_graph"]["status"] == "unavailable"


# ---------------------------------------------------------------------------
# /ask endpoint: happy path, abstention, validation, error mapping
# ---------------------------------------------------------------------------


def test_ask_returns_grounded_response_with_expected_schema():
    chunk = _sample_chunk()
    p1, p2, p3, p4 = _patch_startup(chunks=[chunk])

    mocked_answer = (
        "Pump distortion causes vibration; "
        "re-align pump and drive. [S1]"
    )

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            return_value=[chunk],
        ),
        patch.object(
            ig,
            "rerank_results",
            return_value=[chunk],
        ),
        patch.object(
            ag,
            "_call_ollama",
            return_value=mocked_answer,
        ),
        patch.object(
            ag.settings,
            "llm_provider",
            "ollama",
        ),
    ):
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json={
                    "question": (
                        "What causes pump vibration "
                        "according to the manual?"
                    )
                },
            )

    assert resp.status_code == 200

    body = resp.json()

    for key in (
        "question",
        "answer",
        "sources",
        "cited_source_ids",
        "invalid_citations",
        "citation_validation",
        "fault_table_filter",
        "generation_mode",
        "source_count",
        "chunk_count",
        "provider",
        "model",
    ):
        assert key in body

    assert body["answer"] == mocked_answer
    assert body["cited_source_ids"] == ["S1"]
    assert body["invalid_citations"] == []
    assert body["source_count"] == 1
    assert body["chunk_count"] == 1
    assert (
        body["citation_validation"]["factual_verification_performed"]
        is False
    )


def test_ask_preserves_http_200_abstention_for_empty_context_and_no_candidates():
    p1, p2, p3, p4 = _patch_startup()

    # Case 1: no retrieval candidates
    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            return_value=[],
        ),
        patch.object(
            ig,
            "rerank_results",
            return_value=[],
        ),
    ):
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json={"question": "Unknown question?"},
            )

    assert resp.status_code == 200

    body = resp.json()

    assert body["answer"] == ag.ABSTENTION_TEXT
    assert body["sources"] == []
    assert body["source_count"] == 0
    assert body["cited_source_ids"] == []
    assert (
        body["generation_mode"]
        == "abstained_insufficient_evidence"
    )
    assert (
        body["citation_validation"]["status"]
        == "abstained_no_citations"
    )

    # Case 2: retrieval returns a chunk, but context is empty
    empty_chunk = {
        "chunk_id": "c_empty",
        "content": "   ",
        "metadata": {},
    }

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            return_value=[empty_chunk],
        ),
        patch.object(
            ig,
            "rerank_results",
            return_value=[empty_chunk],
        ),
        patch.object(
            ig,
            "build_context",
            return_value={
                "context": "   ",
                "sources": [],
            },
        ),
    ):
        with TestClient(api_main.app) as client:
            resp2 = client.post(
                "/ask",
                json={"question": "Unknown question?"},
            )

    assert resp2.status_code == 200
    assert resp2.json()["answer"] == ag.ABSTENTION_TEXT
    assert resp2.json()["sources"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   \t\n  "},
        {"question": "x" * 2001},
    ],
)
def test_ask_rejects_invalid_requests_with_422(payload):
    p1, p2, p3, p4 = _patch_startup()

    with p1, p2, p3, p4:
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json=payload,
            )

    assert resp.status_code == 422


def test_ask_maps_answer_generation_timeout_to_504_without_leaking_details():
    chunk = _sample_chunk()

    timeout_err = ag.AnswerGenerationError(
        "Ollama request timed out."
    )
    timeout_err.__cause__ = httpx.ReadTimeout(
        "internal socket details"
    )

    p1, p2, p3, p4 = _patch_startup(chunks=[chunk])

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            return_value=[chunk],
        ),
        patch.object(
            ig,
            "rerank_results",
            return_value=[chunk],
        ),
        patch.object(
            ig,
            "generate_answer",
            side_effect=timeout_err,
        ),
    ):
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json={
                    "question": "What causes pump vibration?"
                },
            )

    assert resp.status_code == 504
    assert "internal socket details" not in resp.text
    assert "timed out" in resp.json()["detail"].lower()


def test_ask_maps_answer_generation_unavailable_to_503_without_leaking_details():
    chunk = _sample_chunk()

    conn_err = ag.AnswerGenerationError(
        "Could not connect to Ollama at secret-host:11434."
    )
    conn_err.__cause__ = httpx.ConnectError(
        "secret-host unreachable"
    )

    p1, p2, p3, p4 = _patch_startup(chunks=[chunk])

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            return_value=[chunk],
        ),
        patch.object(
            ig,
            "rerank_results",
            return_value=[chunk],
        ),
        patch.object(
            ig,
            "generate_answer",
            side_effect=conn_err,
        ),
    ):
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json={
                    "question": "What causes pump vibration?"
                },
            )

    assert resp.status_code == 503
    assert "secret-host" not in resp.text
    assert "unavailable" in resp.json()["detail"].lower()


def test_ask_returns_safe_500_for_unexpected_errors():
    chunk = _sample_chunk()
    p1, p2, p3, p4 = _patch_startup(chunks=[chunk])

    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(
            ig,
            "hybrid_search",
            side_effect=RuntimeError("internal db path"),
        ),
    ):
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/ask",
                json={
                    "question": "What causes pump vibration?"
                },
            )

    assert resp.status_code == 500
    assert "internal db path" not in resp.text
    assert resp.json()["detail"] == (
        "An error occurred while processing your question."
    )


def test_ask_returns_503_when_retrieval_state_uninitialized():
    client = TestClient(api_main.app)

    api_main.app.state.collection = None
    api_main.app.state.chunks = None
    api_main.app.state.bm25_index = None

    resp = client.post(
        "/ask",
        json={
            "question": "What causes pump vibration?"
        },
    )

    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Startup failure handling & CORS security validation
# ---------------------------------------------------------------------------


def test_lifespan_raises_when_chunks_empty():
    with (
        patch.object(
            api_main,
            "get_chroma_client",
            return_value=MagicMock(),
        ),
        patch.object(
            api_main,
            "get_collection",
            return_value=_mock_ready_collection(),
        ),
        patch.object(
            api_main,
            "load_chunks",
            return_value=[],
        ),
    ):
        with pytest.raises(
            RuntimeError,
            match="No document chunks found",
        ):
            with TestClient(api_main.app):
                pass


def test_lifespan_raises_when_chromadb_collection_empty():
    with (
        patch.object(
            api_main,
            "get_chroma_client",
            return_value=MagicMock(),
        ),
        patch.object(
            api_main,
            "get_collection",
            return_value=_mock_ready_collection(count=0),
        ),
        patch.object(
            api_main,
            "load_chunks",
            return_value=[_sample_chunk()],
        ),
        patch.object(
            api_main,
            "build_bm25_index",
            return_value=(MagicMock(), []),
        ),
    ):
        with pytest.raises(
            RuntimeError,
            match="ChromaDB collection is empty",
        ):
            with TestClient(api_main.app):
                pass


def test_cors_rejects_wildcard_with_credentials():
    base = Settings.from_env()

    with pytest.raises(
        ValidationError,
        match="CORS_ALLOWED_ORIGINS",
    ):
        Settings.model_validate(
            {
                **base.model_dump(),
                "cors_allowed_origins": ["*"],
                "cors_allow_credentials": True,
            }
        )


def test_cors_allows_configured_origin_and_omits_disallowed_origin():
    p1, p2, p3, p4 = _patch_startup()

    with p1, p2, p3, p4:
        with TestClient(api_main.app) as client:
            allowed = client.get(
                "/",
                headers={
                    "Origin": "http://localhost:3000"
                },
            )

            disallowed = client.get(
                "/",
                headers={
                    "Origin": "https://evil.example"
                },
            )

    assert (
        allowed.headers.get("access-control-allow-origin")
        == "http://localhost:3000"
    )
    assert (
        disallowed.headers.get("access-control-allow-origin")
        is None
    )
