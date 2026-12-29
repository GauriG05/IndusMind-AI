"""
Collect retrieval candidates for IndusMind AI evaluation.

For each evaluation question, retrieves top-K candidates from:
1. Semantic search (Qwen3 + ChromaDB)
2. BM25 keyword search (index built once per collection run)
3. Hybrid search (RRF over the semantic and BM25 rankings)
4. Hybrid + BGE Reranker v2 M3

Deduplicates candidates per question by chunk_id while preserving
each method's original rank and score.

NOTE: Populate EVALUATION_QUESTIONS with your exact evaluation
questions and IDs (or pass --questions-file <path.json>).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from backend.app.embedding.embedding_model import MODEL_NAME as EMBEDDING_MODEL_NAME
from backend.app.retrieval.bm25_search import build_bm25_index, load_chunks, bm25_search
from backend.app.retrieval.hybrid_search import RRF_K, reciprocal_rank_fusion
from backend.app.retrieval.reranker import (
    MODEL_NAME as RERANKER_MODEL_NAME,
    rerank_results,
)
from backend.app.retrieval.search import semantic_search
from backend.app.vector_store.chroma_store import COLLECTION_NAME


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_FILE = ROOT / "data" / "evaluation" / "all_candidates.json"

RETRIEVAL_METHODS = ["semantic", "bm25", "hybrid", "reranker"]
DEFAULT_TOP_K = 10

EVALUATION_QUESTIONS = [
    {"question_id": "pump_vibration_001", "question": "What are the causes of excessive vibration in an industrial pump?"},
    {"question_id": "motor_bearing_001", "question": "Why does an industrial motor bearing overheat?"},
    {"question_id": "pump_cavitation_001", "question": "What are the common causes of pump cavitation?"},
    {"question_id": "motor_power_001", "question": "What causes excessive power consumption in an electric motor?"},
    {"question_id": "motor_lubrication_001", "question": "What are the recommended practices for industrial motor lubrication?"},
    {"question_id": "motor_overheating_001", "question": "What causes an industrial motor to overheat?"},
    {"question_id": "pump_seal_001", "question": "What are the common causes of mechanical seal failure in pumps?"},
    {"question_id": "bearing_failure_001", "question": "How can bearing failure be prevented in industrial motors?"},
    {"question_id": "pump_pressure_001", "question": "What causes low discharge pressure in a centrifugal pump?"},
    {"question_id": "pump_reliability_001", "question": "What maintenance practices improve industrial pump reliability?"},
]


def load_questions(questions_file: Path | None = None) -> list[dict]:
    """Load evaluation questions from a JSON file or EVALUATION_QUESTIONS."""
    if questions_file is not None:
        if not questions_file.exists():
            raise FileNotFoundError(f"Questions file not found: {questions_file}")

        with open(questions_file, "r", encoding="utf-8") as file:
            raw_data = json.load(file)

        if isinstance(raw_data, dict):
            questions = raw_data.get("queries", raw_data.get("questions", []))
        elif isinstance(raw_data, list):
            questions = raw_data
        else:
            raise ValueError(
                "Questions JSON must be a list or contain a 'queries'/'questions' list."
            )
    else:
        questions = EVALUATION_QUESTIONS

    if not questions:
        raise ValueError(
            "No evaluation questions configured. Provide the exact questions "
            "via EVALUATION_QUESTIONS in backend/app/evaluation/collect_candidates.py or "
            "pass --questions-file <path.json>."
        )

    seen_ids: set[str] = set()
    validated: list[dict] = []

    for item in questions:
        query_id = item.get("query_id") or item.get("question_id")
        question = item.get("question")

        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(f"Invalid or missing query_id in question entry: {item}")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid or missing question text for {query_id}")

        if query_id in seen_ids:
            raise ValueError(f"Duplicate query_id found: {query_id}")

        seen_ids.add(query_id)
        validated.append({
            "query_id": query_id.strip(),
            "question": question.strip(),
        })

    return validated


def _clean_metadata(raw_metadata: dict) -> dict:
    """Copy chunk metadata without duplicating the full chunk content."""
    return {
        key: value
        for key, value in raw_metadata.items()
        if key != "content"
    }


def _record_method_results(
    merged: dict[str, dict],
    method_name: str,
    results: list[dict],
    score_key: str,
    score_type: str,
) -> None:
    """Merge ranked results for one method while keeping its rank and score."""
    for rank, result in enumerate(results, start=1):
        chunk_id = result["chunk_id"]

        if chunk_id not in merged:
            merged[chunk_id] = {
                "chunk_id": chunk_id,
                "content": result["content"],
                "metadata": _clean_metadata(result.get("metadata", {})),
                "retrieved_by": {},
            }

        merged[chunk_id]["retrieved_by"][method_name] = {
            "rank": rank,
            "score": float(result[score_key]),
            "score_type": score_type,
        }


def collect_for_query(
    query_id: str,
    question: str,
    chunks: list[dict],
    bm25,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Collect and deduplicate top-K candidates across all four methods."""
    semantic_results = semantic_search(query=question, top_k=top_k)

    bm25_results = bm25_search(
        query=question,
        chunks=chunks,
        bm25=bm25,
        top_k=top_k,
    )

    # Combine the exact semantic and BM25 lists above using RRF.
    hybrid_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        bm25_results=bm25_results,
        k=RRF_K,
    )[:top_k]

    reranker_results = rerank_results(
        query=question,
        candidates=hybrid_results,
        top_k=top_k,
    )

    merged: dict[str, dict] = {}
    _record_method_results(
        merged, "semantic", semantic_results, "distance", "cosine_distance"
    )
    _record_method_results(
        merged, "bm25", bm25_results, "score", "bm25_score"
    )
    _record_method_results(
        merged, "hybrid", hybrid_results, "rrf_score", "rrf_score"
    )
    _record_method_results(
        merged, "reranker", reranker_results, "reranker_score", "reranker_score"
    )

    # Order candidates deterministically by best available rank across methods.
    candidates = sorted(
        merged.values(),
        key=lambda item: (
            min(entry["rank"] for entry in item["retrieved_by"].values()),
            -len(item["retrieved_by"]),
            item["chunk_id"],
        ),
    )

    method_counts = {
        "semantic": len(semantic_results),
        "bm25": len(bm25_results),
        "hybrid": len(hybrid_results),
        "reranker": len(reranker_results),
    }

    return {
        "query_id": query_id,
        "question": question,
        "unique_candidates": len(candidates),
        "retrieval_appearances": sum(method_counts.values()),
        "method_counts": method_counts,
        "candidates": candidates,
    }


def validate_candidate_ids(
    queries_output: list[dict],
    valid_chunk_ids: set[str],
) -> None:
    """Ensure every collected chunk_id exists in chunk_metadata.jsonl."""
    missing: list[tuple[str, str]] = []

    for query_entry in queries_output:
        query_id = query_entry["query_id"]
        for candidate in query_entry["candidates"]:
            chunk_id = candidate["chunk_id"]
            if chunk_id not in valid_chunk_ids:
                missing.append((query_id, chunk_id))

    if missing:
        preview = ", ".join(f"{q}:{c}" for q, c in missing[:5])
        raise ValueError(
            f"Found {len(missing)} candidate chunk_ids missing from metadata: {preview}"
        )


def collect_all_candidates(
    questions: list[dict],
    top_k: int = DEFAULT_TOP_K,
    output_file: Path = DEFAULT_OUTPUT_FILE,
) -> dict:
    """Build BM25 once, run all queries across four methods, and save JSON."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    print("Loading chunk metadata and building BM25 index once...")
    chunks = load_chunks()
    bm25, _ = build_bm25_index(chunks)
    valid_chunk_ids = {chunk["chunk_id"] for chunk in chunks}
    print(f"Loaded {len(chunks)} chunks and built BM25 index.")

    queries_output: list[dict] = []

    for index, item in enumerate(questions, start=1):
        query_id = item["query_id"]
        question = item["question"]

        print(f"\n[{index}/{len(questions)}] Collecting candidates for {query_id}: {question}")
        query_entry = collect_for_query(
            query_id=query_id,
            question=question,
            chunks=chunks,
            bm25=bm25,
            top_k=top_k,
        )

        print(
            f"  Counts: {query_entry['method_counts']} | "
            f"appearances={query_entry['retrieval_appearances']} | "
            f"unique={query_entry['unique_candidates']}"
        )
        queries_output.append(query_entry)

    validate_candidate_ids(queries_output, valid_chunk_ids)

    expected_appearances = len(questions) * len(RETRIEVAL_METHODS) * top_k
    actual_appearances = sum(q["retrieval_appearances"] for q in queries_output)
    total_unique_per_query = sum(q["unique_candidates"] for q in queries_output)

    output_data = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "top_k": top_k,
            "rrf_k": RRF_K,
            "total_questions": len(questions),
            "methods": RETRIEVAL_METHODS,
            "expected_retrieval_appearances": expected_appearances,
            "actual_retrieval_appearances": actual_appearances,
            "total_unique_candidates_across_queries": total_unique_per_query,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "reranker_model": RERANKER_MODEL_NAME,
            "collection_name": COLLECTION_NAME,
            "total_indexed_chunks": len(chunks),
        },
        "queries": queries_output,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"Saved candidates to: {output_file}")
    print(f"Total questions: {len(questions)}")
    print(f"Retrieval appearances: {actual_appearances} (expected {expected_appearances})")
    print(f"Total unique candidates (summed per query): {total_unique_per_query}")
    print("=" * 70)

    return output_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect top-K candidates across semantic, BM25, hybrid, and reranker."
    )
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=None,
        help="Optional JSON file containing evaluation questions (query_id, question).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_FILE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-K per method per question (default: {DEFAULT_TOP_K}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_questions(args.questions_file)
    collect_all_candidates(
        questions=questions,
        top_k=args.top_k,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
