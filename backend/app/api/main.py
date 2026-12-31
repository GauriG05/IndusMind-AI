
from __future__ import annotations

import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.schemas import (
    AskRequest,
    AskResponse,
    HealthCheckItem,
    HealthResponse,
    LivenessResponse,
    RootResponse,
)
from backend.app.config import get_logger, get_settings
from backend.app.generation.answer_generator import (
    ABSTENTION_TEXT,
    AnswerGenerationError,
    _validate_citations,
)
from backend.app.retrieval.bm25_search import (
    build_bm25_index,
    load_chunks,
)
from backend.app.vector_store.chroma_store import (
    get_chroma_client,
    get_collection,
)
from backend.app.workflows.industrial_graph import build_industrial_graph


settings = get_settings()
logger = get_logger(__name__, log_level=settings.log_level)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_OLLAMA_HEALTH_TIMEOUT_SECONDS = 2.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_abstention_response(question: str) -> dict[str, Any]:
    """Return the canonical HTTP 200 abstention payload with empty sources."""

    return {
        "question": question,
        "answer": ABSTENTION_TEXT,
        "sources": [],
        "cited_source_ids": [],
        "invalid_citations": [],
        "citation_validation": _validate_citations(
            answer=ABSTENTION_TEXT,
            sources=[],
            context="",
        ),
        "fault_table_filter": {"applied": False},
        "generation_mode": "abstained_insufficient_evidence",
        "source_count": 0,
        "chunk_count": 0,
        "provider": "evidence_gate",
        "model": "none",
    }


def _check_ollama_availability(base_url: str) -> bool:
    """Probe Ollama /api/tags with a short timeout; returns False on any failure."""

    url = f"{base_url.rstrip('/')}/api/tags"

    try:
        with httpx.Client(timeout=_OLLAMA_HEALTH_TIMEOUT_SECONDS) as client:
            response = client.get(url)
            return response.status_code == 200

    except Exception:
        return False


def _evaluate_readiness(fastapi_app: FastAPI) -> tuple[bool, HealthResponse]:
    """Check critical retrieval readiness and active LLM provider status."""

    active_settings = getattr(fastapi_app.state, "settings", None) or get_settings()
    checks: dict[str, HealthCheckItem] = {}

    # 1. ChromaDB collection
    collection = getattr(fastapi_app.state, "collection", None)
    chroma_ok = False

    if collection is None:
        checks["chroma_db"] = HealthCheckItem(
            status="unavailable",
            detail="Collection is not initialized.",
        )
    else:
        try:
            count = collection.count()
            chroma_ok = isinstance(count, int) and count > 0

            checks["chroma_db"] = HealthCheckItem(
                status="ready" if chroma_ok else "unavailable",
                detail="Collection ready." if chroma_ok else "Collection is empty.",
                count=count if isinstance(count, int) else None,
            )

        except Exception:
            logger.exception("Readiness check failed for ChromaDB collection.")

            checks["chroma_db"] = HealthCheckItem(
                status="unavailable",
                detail="Collection check failed.",
            )

    # 2. Document chunks
    chunks = getattr(fastapi_app.state, "chunks", None)
    chunks_ok = isinstance(chunks, list) and len(chunks) > 0

    checks["chunks"] = HealthCheckItem(
        status="ready" if chunks_ok else "unavailable",
        detail="Chunks loaded." if chunks_ok else "Chunks are not initialized.",
        count=len(chunks) if isinstance(chunks, list) else None,
    )

    # 3. BM25 index
    bm25_index = getattr(fastapi_app.state, "bm25_index", None)
    bm25_ok = bm25_index is not None

    checks["bm25_index"] = HealthCheckItem(
        status="ready" if bm25_ok else "unavailable",
        detail="BM25 index ready." if bm25_ok else "BM25 index is not initialized.",
    )

    # 4. Industrial LangGraph workflow
    industrial_graph = getattr(fastapi_app.state, "industrial_graph", None)
    graph_ok = industrial_graph is not None

    checks["industrial_graph"] = HealthCheckItem(
        status="ready" if graph_ok else "unavailable",
        detail=(
            "Industrial workflow ready."
            if graph_ok
            else "Industrial workflow is not initialized."
        ),
    )

    # 5. LLM provider
    llm_degraded = False

    if active_settings.llm_provider == "ollama":
        ollama_ok = _check_ollama_availability(
            active_settings.ollama_base_url
        )

        llm_degraded = not ollama_ok

        checks["llm"] = HealthCheckItem(
            status="available" if ollama_ok else "unavailable",
            detail=(
                "Ollama is reachable."
                if ollama_ok
                else "Ollama is unreachable (deterministic routes still work)."
            ),
        )

    else:
        groq_configured = bool(
            active_settings.groq_api_key and active_settings.groq_model
        )

        llm_degraded = not groq_configured

        checks["llm"] = HealthCheckItem(
            status="configured" if groq_configured else "unconfigured",
            detail=(
                "Groq provider configured."
                if groq_configured
                else "GROQ_API_KEY or GROQ_MODEL is missing."
            ),
        )

    is_ready = chroma_ok and chunks_ok and bm25_ok and graph_ok

    if not is_ready:
        overall_status = "unhealthy"
        readiness = "not_ready"
        message = "Critical retrieval dependencies are unavailable."

    elif llm_degraded:
        overall_status = "degraded"
        readiness = "ready"
        message = "Retrieval is ready, but the configured LLM provider is degraded."

    else:
        overall_status = "healthy"
        readiness = "ready"
        message = "IndusMind AI backend is ready."

    payload = HealthResponse(
        status=overall_status,
        message=message,
        liveness="alive",
        readiness=readiness,
        llm_provider=active_settings.llm_provider,
        checks=checks,
    )

    return is_ready, payload


def _map_answer_generation_error(exc: AnswerGenerationError) -> HTTPException:
    """Map generation failures to safe HTTP responses."""

    cause = exc.__cause__

    if (
        isinstance(cause, httpx.TimeoutException)
        or "timed out" in str(exc).lower()
    ):
        return HTTPException(
            status_code=504,
            detail="The language model provider timed out while generating an answer.",
        )

    return HTTPException(
        status_code=503,
        detail="The language model provider is currently unavailable.",
    )


# ---------------------------------------------------------------------------
# Application & Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared retrieval resources and LangGraph once at startup."""

    active_settings = get_settings()

    logger.info("Initializing IndusMind AI resources...")

    client = get_chroma_client()
    collection = get_collection(client)

    chunks = load_chunks()

    if not chunks:
        raise RuntimeError("No document chunks found.")

    bm25_index, _ = build_bm25_index(chunks)

    if collection.count() == 0:
        raise RuntimeError("ChromaDB collection is empty.")

    # Build the industrial LangGraph workflow once.
    industrial_graph = build_industrial_graph(
        collection=collection,
        chunks=chunks,
        bm25_index=bm25_index,
        abstention_builder=_build_abstention_response,
    )

    # Store shared resources in application state.
    app.state.settings = active_settings
    app.state.chroma_client = client
    app.state.collection = collection
    app.state.chunks = chunks
    app.state.bm25_index = bm25_index
    app.state.industrial_graph = industrial_graph

    logger.info(
        "Startup complete. Loaded %d chunks and %d ChromaDB records.",
        len(chunks),
        collection.count(),
    )

    try:
        yield

    finally:
        logger.info("Shutting down IndusMind AI...")

        app.state.settings = None
        app.state.chroma_client = None
        app.state.collection = None
        app.state.chunks = None
        app.state.bm25_index = None
        app.state.industrial_graph = None


app = FastAPI(
    title=settings.project_name,
    description="Industrial Document Intelligence and RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


# ---------------------------------------------------------------------------
# Request Context Middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Attach a sanitized request ID and log request latency."""

    incoming_id = request.headers.get("X-Request-ID", "").strip()

    request_id = (
        incoming_id
        if _REQUEST_ID_RE.match(incoming_id)
        else uuid.uuid4().hex[:12]
    )

    request.state.request_id = request_id
    start = time.perf_counter()

    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"

    logger.info(
        "request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )

    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_model=RootResponse)
def root():
    return RootResponse(
        message="Welcome to IndusMind AI",
        docs="/docs",
    )


@app.get("/health/live", response_model=LivenessResponse)
def liveness_check():
    return LivenessResponse(
        status="alive",
        message="IndusMind AI backend is running",
    )


@app.get(
    "/health/ready",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def readiness_check(request: Request):
    is_ready, payload = _evaluate_readiness(request.app)

    if not is_ready:
        return JSONResponse(
            status_code=503,
            content=payload.model_dump(),
        )

    return payload


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(request: Request):
    is_ready, payload = _evaluate_readiness(request.app)

    if not is_ready:
        return JSONResponse(
            status_code=503,
            content=payload.model_dump(),
        )

    return payload


# ---------------------------------------------------------------------------
# Ask Endpoint - LangGraph Orchestration
# ---------------------------------------------------------------------------

@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest, http_request: Request):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    fastapi_app = http_request.app

    collection = getattr(fastapi_app.state, "collection", None)
    chunks = getattr(fastapi_app.state, "chunks", None)
    bm25_index = getattr(fastapi_app.state, "bm25_index", None)
    industrial_graph = getattr(
        fastapi_app.state,
        "industrial_graph",
        None,
    )

    if (
        collection is None
        or not chunks
        or bm25_index is None
        or industrial_graph is None
    ):
        raise HTTPException(
            status_code=503,
            detail="Retrieval service is not ready.",
        )

    try:
        # Execute the complete industrial workflow.
        graph_result = industrial_graph.invoke(
            {"question": question}
        )

        result = graph_result.get("answer_result")

        if not isinstance(result, dict):
            raise RuntimeError(
                "Industrial workflow returned an invalid result."
            )

        return result

    except HTTPException:
        raise

    except AnswerGenerationError as exc:
        logger.warning(
            "Answer generation failed during /ask request: %s",
            exc,
        )

        raise _map_answer_generation_error(exc) from exc

    except Exception as exc:
        logger.exception(
            "Error while processing /ask request"
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        ) from exc
