
from unittest.mock import patch

from backend.app.workflows.industrial_graph import build_industrial_graph


def fake_abstention_builder(question: str) -> dict:
    return {
        "question": question,
        "answer": "I cannot answer this question from the available documents.",
        "sources": [],
        "cited_source_ids": [],
        "invalid_citations": [],
        "citation_validation": {
            "status": "abstained_no_citations",
            "factual_verification_performed": False,
        },
        "fault_table_filter": {"applied": False},
        "generation_mode": "abstained_insufficient_evidence",
        "source_count": 0,
        "chunk_count": 0,
        "provider": "evidence_gate",
        "model": "none",
    }


def test_industrial_graph_generates_answer():
    fake_candidates = [{"id": "chunk-1"}]
    fake_reranked = [{"id": "chunk-1"}]

    fake_context = {
        "context": "Pump vibration may be caused by misalignment.",
        "sources": [],
    }

    fake_answer = {
        "question": "Why is my pump vibrating?",
        "answer": "Check pump alignment.",
        "sources": [],
    }

    with (
        patch(
            "backend.app.workflows.industrial_graph.hybrid_search",
            return_value=fake_candidates,
        ),
        patch(
            "backend.app.workflows.industrial_graph.rerank_results",
            return_value=fake_reranked,
        ),
        patch(
            "backend.app.workflows.industrial_graph.build_context",
            return_value=fake_context,
        ),
        patch(
            "backend.app.workflows.industrial_graph.generate_answer",
            return_value=fake_answer,
        ),
    ):
        graph = build_industrial_graph(
            collection=object(),
            chunks=[{"id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

        result = graph.invoke(
            {"question": "Why is my pump vibrating?"}
        )

    assert result["answer_result"] == fake_answer


def test_industrial_graph_abstains_without_retrieval_results():
    with (
        patch(
            "backend.app.workflows.industrial_graph.hybrid_search",
            return_value=[],
        ),
        patch(
            "backend.app.workflows.industrial_graph.rerank_results",
            return_value=[],
        ),
    ):
        graph = build_industrial_graph(
            collection=object(),
            chunks=[{"id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

        result = graph.invoke(
            {"question": "Unknown industrial question?"}
        )

    assert result["answer_result"]["generation_mode"] == (
        "abstained_insufficient_evidence"
    )
    assert result["answer_result"]["sources"] == []
    assert result["answer_result"]["provider"] == "evidence_gate"


def test_industrial_graph_requires_abstention_builder():
    try:
        build_industrial_graph(
            collection=object(),
            chunks=[{"id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=None,
        )
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "Abstention builder must be callable" in str(exc)


def test_industrial_graph_abstains_on_empty_context():
    with (
        patch(
            "backend.app.workflows.industrial_graph.hybrid_search",
            return_value=[{"chunk_id": "chunk-1", "content": "   "}],
        ),
        patch(
            "backend.app.workflows.industrial_graph.rerank_results",
            return_value=[{"chunk_id": "chunk-1", "content": "   "}],
        ),
        patch(
            "backend.app.workflows.industrial_graph.build_context",
            return_value={"context": "   ", "sources": []},
        ),
        patch(
            "backend.app.workflows.industrial_graph.generate_answer",
            side_effect=AssertionError("generate_answer must not be called on empty context"),
        ),
    ):
        graph = build_industrial_graph(
            collection=object(),
            chunks=[{"chunk_id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

        result = graph.invoke(
            {"question": "Question with empty context?"}
        )

    assert result["answer_result"]["generation_mode"] == (
        "abstained_insufficient_evidence"
    )
    assert result["answer_result"]["sources"] == []
    assert result["answer_result"]["provider"] == "evidence_gate"


def test_industrial_graph_validates_required_resources():
    import pytest

    with pytest.raises(ValueError, match="ChromaDB collection is required"):
        build_industrial_graph(
            collection=None,
            chunks=[{"id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

    with pytest.raises(ValueError, match="Document chunks are required"):
        build_industrial_graph(
            collection=object(),
            chunks=[],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

    with pytest.raises(ValueError, match="BM25 index is required"):
        build_industrial_graph(
            collection=object(),
            chunks=[{"id": "chunk-1"}],
            bm25_index=None,
            abstention_builder=fake_abstention_builder,
        )


def test_industrial_graph_propagates_generation_exceptions():
    import pytest
    from backend.app.generation.answer_generator import AnswerGenerationError

    with (
        patch(
            "backend.app.workflows.industrial_graph.hybrid_search",
            return_value=[{"chunk_id": "chunk-1"}],
        ),
        patch(
            "backend.app.workflows.industrial_graph.rerank_results",
            return_value=[{"chunk_id": "chunk-1"}],
        ),
        patch(
            "backend.app.workflows.industrial_graph.build_context",
            return_value={"context": "Valid industrial context.", "sources": []},
        ),
        patch(
            "backend.app.workflows.industrial_graph.generate_answer",
            side_effect=AnswerGenerationError("Ollama request timed out."),
        ),
    ):
        graph = build_industrial_graph(
            collection=object(),
            chunks=[{"id": "chunk-1"}],
            bm25_index=object(),
            abstention_builder=fake_abstention_builder,
        )

        with pytest.raises(AnswerGenerationError, match="Ollama request timed out"):
            graph.invoke({"question": "What causes vibration?"})


def test_industrial_graph_passes_injected_resources_and_preserves_state():
    fake_collection = object()
    fake_chunks = [{"chunk_id": "chunk-1", "content": "Pump alignment notes."}]
    fake_bm25 = object()
    fake_candidates = [{"chunk_id": "chunk-1"}]
    fake_reranked = [{"chunk_id": "chunk-1"}]
    fake_context = {"context": "Pump alignment notes.", "sources": [{"source_id": "S1"}]}
    fake_answer = {"question": "Alignment?", "answer": "Check alignment. [S1]", "sources": []}

    with (
        patch(
            "backend.app.workflows.industrial_graph.hybrid_search",
            return_value=fake_candidates,
        ) as mock_hybrid,
        patch(
            "backend.app.workflows.industrial_graph.rerank_results",
            return_value=fake_reranked,
        ) as mock_rerank,
        patch(
            "backend.app.workflows.industrial_graph.build_context",
            return_value=fake_context,
        ),
        patch(
            "backend.app.workflows.industrial_graph.generate_answer",
            return_value=fake_answer,
        ),
    ):
        graph = build_industrial_graph(
            collection=fake_collection,
            chunks=fake_chunks,
            bm25_index=fake_bm25,
            abstention_builder=fake_abstention_builder,
        )

        result = graph.invoke({"question": "Alignment?"})

    assert mock_hybrid.call_args.kwargs["collection"] is fake_collection
    assert mock_hybrid.call_args.kwargs["chunks"] is fake_chunks
    assert mock_hybrid.call_args.kwargs["bm25"] is fake_bm25
    assert mock_rerank.call_args.kwargs["candidates"] == fake_candidates
    assert result["question"] == "Alignment?"
    assert result["candidates"] == fake_candidates
    assert result["reranked_chunks"] == fake_reranked
    assert result["context_data"] == fake_context
    assert result["answer_result"] == fake_answer
