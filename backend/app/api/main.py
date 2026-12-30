
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.retrieval.bm25_search import (
    load_chunks,
    build_bm25_index,
)
from backend.app.retrieval.hybrid_search import hybrid_search
from backend.app.retrieval.reranker import (
    rerank_results,
    CANDIDATE_TOP_K,
)
from backend.app.retrieval.context_builder import build_context
from backend.app.generation.answer_generator import (
    ABSTENTION_TEXT,
    _validate_citations,
    generate_answer,
)
from backend.app.vector_store.chroma_store import (
    get_chroma_client,
    get_collection,
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared retrieval resources once at startup."""

    logger.info("Initializing IndusMind AI resources...")

    client = get_chroma_client()
    collection = get_collection(client)

    chunks = load_chunks()

    if not chunks:
        raise RuntimeError("No document chunks found.")

    # build_bm25_index returns two values.
    bm25_index, tokenized_corpus = build_bm25_index(chunks)

    if collection.count() == 0:
        raise RuntimeError("ChromaDB collection is empty.")

    app.state.chroma_client = client
    app.state.collection = collection
    app.state.chunks = chunks
    app.state.bm25_index = bm25_index

    logger.info(
        "Startup complete. Loaded %d chunks and %d ChromaDB records.",
        len(chunks),
        collection.count(),
    )

    yield

    logger.info("Shutting down IndusMind AI...")

    app.state.chroma_client = None
    app.state.collection = None
    app.state.chunks = None
    app.state.bm25_index = None


app = FastAPI(
    title="IndusMind AI",
    description="Industrial Document Intelligence and RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about an industrial document",
    )


@app.get("/")
def root():
    return {
        "message": "Welcome to IndusMind AI",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "IndusMind AI backend is running",
    }


@app.post("/ask")
def ask_question(request: AskRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:
        # Step 1: Hybrid retrieval (reusing startup ChromaDB collection & BM25 index)
        candidates = hybrid_search(
            query=question,
            top_k=CANDIDATE_TOP_K,
            chunks=app.state.chunks,
            bm25=app.state.bm25_index,
            collection=app.state.collection,
        )

        # Step 2: Reranking
        reranked_chunks = rerank_results(
            query=question,
            candidates=candidates,
        )

        if not reranked_chunks:
            logger.info("Abstaining on /ask: retrieval returned no candidates.")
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

        # Step 3: Build context and source references
        context_data = build_context(reranked_chunks)

        if not context_data.get("context", "").strip():
            logger.info("Abstaining on /ask: built context was empty.")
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

        # Step 4: Generate grounded answer
        result = generate_answer(
            question=question,
            context_data=context_data,
        )

        return result

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Error while processing /ask request"
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        ) from exc
