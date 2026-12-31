
from typing import Any, Callable, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.generation.answer_generator import generate_answer
from backend.app.retrieval.context_builder import build_context
from backend.app.retrieval.hybrid_search import hybrid_search
from backend.app.retrieval.reranker import (
    CANDIDATE_TOP_K,
    rerank_results,
)


# ---------------------------------------------------------------------
# 1. Graph State
# ---------------------------------------------------------------------

class IndustrialState(TypedDict):
    """Shared state for the IndusMind industrial workflow."""

    question: str

    candidates: NotRequired[list[dict[str, Any]]]
    reranked_chunks: NotRequired[list[dict[str, Any]]]
    context_data: NotRequired[dict[str, Any]]
    answer_result: NotRequired[dict[str, Any]]


# ---------------------------------------------------------------------
# 2. Build Industrial Workflow
# ---------------------------------------------------------------------

def build_industrial_graph(
    collection: Any,
    chunks: list[dict[str, Any]],
    bm25_index: Any,
    abstention_builder: Callable[[str], dict[str, Any]],
):
    """
    Build and compile the IndusMind industrial RAG workflow.

    Existing application resources are injected into the graph
    so they can be reused without reinitializing them.
    """

    if collection is None:
        raise ValueError("ChromaDB collection is required.")

    if not chunks:
        raise ValueError("Document chunks are required.")

    if bm25_index is None:
        raise ValueError("BM25 index is required.")

    if not callable(abstention_builder):
        raise ValueError("Abstention builder must be callable.")

    # -----------------------------------------------------------------
    # Node 1: Hybrid Retrieval + Reranking
    # -----------------------------------------------------------------

    def retrieve_node(state: IndustrialState) -> dict:
        """Retrieve and rerank relevant industrial document chunks."""

        question = state["question"]

        candidates = hybrid_search(
            query=question,
            top_k=CANDIDATE_TOP_K,
            chunks=chunks,
            bm25=bm25_index,
            collection=collection,
        )

        reranked_chunks = rerank_results(
            query=question,
            candidates=candidates,
        )

        return {
            "candidates": candidates,
            "reranked_chunks": reranked_chunks,
        }

    # -----------------------------------------------------------------
    # Conditional Routing: Check Retrieval Results
    # -----------------------------------------------------------------

    def route_after_retrieval(state: IndustrialState) -> str:
        """Continue only when relevant chunks were retrieved."""

        if not state.get("reranked_chunks"):
            return "abstain"

        return "build_context"

    # -----------------------------------------------------------------
    # Node 2: Build Context
    # -----------------------------------------------------------------

    def build_context_node(state: IndustrialState) -> dict:
        """Build grounded context and document source references."""

        context_data = build_context(
            state["reranked_chunks"]
        )

        return {
            "context_data": context_data,
        }

    # -----------------------------------------------------------------
    # Conditional Routing: Check Context
    # -----------------------------------------------------------------

    def route_after_context(state: IndustrialState) -> str:
        """Check whether usable document context was created."""

        context_data = state.get("context_data", {})

        if not context_data.get("context", "").strip():
            return "abstain"

        return "generate"

    # -----------------------------------------------------------------
    # Node 3: Generate Answer
    # -----------------------------------------------------------------

    def generate_node(state: IndustrialState) -> dict:
        """Generate a grounded answer using the existing generator."""

        result = generate_answer(
            question=state["question"],
            context_data=state["context_data"],
        )

        return {
            "answer_result": result,
        }

    # -----------------------------------------------------------------
    # Node 4: Abstention
    # -----------------------------------------------------------------

    def abstain_node(state: IndustrialState) -> dict:
        """Return the canonical API abstention response."""

        result = abstention_builder(state["question"])

        return {
            "answer_result": result,
        }

    # -----------------------------------------------------------------
    # 3. Construct StateGraph
    # -----------------------------------------------------------------

    workflow = StateGraph(IndustrialState)

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("build_context", build_context_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("abstain", abstain_node)

    # Define entry point
    workflow.add_edge(START, "retrieve")

    # Retrieval conditional routing
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "build_context": "build_context",
            "abstain": "abstain",
        },
    )

    # Context conditional routing
    workflow.add_conditional_edges(
        "build_context",
        route_after_context,
        {
            "generate": "generate",
            "abstain": "abstain",
        },
    )

    # Define terminal nodes
    workflow.add_edge("generate", END)
    workflow.add_edge("abstain", END)

    # Compile graph
    industrial_graph = workflow.compile()

    return industrial_graph
