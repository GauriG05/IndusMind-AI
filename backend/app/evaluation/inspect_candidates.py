"""
Inspect collected retrieval candidates for IndusMind AI evaluation.

Displays summary counts per question and method, overlap statistics,
and optional detailed previews for individual queries.
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CANDIDATES_FILE = ROOT / "data" / "evaluation" / "all_candidates.json"

RETRIEVAL_METHODS = ["semantic", "bm25", "hybrid", "reranker"]


def load_candidates(file_path: Path) -> dict:
    """Load the collected candidates JSON file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def print_summary(data: dict) -> None:
    """Print overall and per-question candidate counts."""
    metadata = data.get("metadata", {})
    queries = data.get("queries", [])

    print("=" * 85)
    print("RETRIEVAL CANDIDATES SUMMARY")
    print("=" * 85)
    print(f"Total questions:      {len(queries)}")
    print(f"Top-K per method:     {metadata.get('top_k', 'Unknown')}")
    print(
        f"Appearances:          {metadata.get('actual_retrieval_appearances', 'Unknown')} "
        f"(expected {metadata.get('expected_retrieval_appearances', 'Unknown')})"
    )

    total_unique = sum(len(q.get("candidates", [])) for q in queries)
    print(f"Unique (per query):   {total_unique}")
    print("-" * 85)
    print(
        f"{'Query ID':<23} {'Sem':>5} {'BM25':>5} {'Hyb':>5} {'Rer':>5} "
        f"{'Appear':>7} {'Unique':>7}  Question"
    )
    print("-" * 98)

    for query in queries:
        counts = query.get("method_counts", {})
        candidates = query.get("candidates", [])
        if not counts:
            counts = {
                method: sum(
                    method in c.get("retrieved_by", {})
                    for c in candidates
                )
                for method in RETRIEVAL_METHODS
            }

        appearances = query.get(
            "retrieval_appearances",
            sum(counts.values()),
        )
        question_preview = query.get("question", "")
        if len(question_preview) > 36:
            question_preview = question_preview[:33] + "..."

        print(
            f"{query['query_id']:<23} "
            f"{counts.get('semantic', 0):>5} "
            f"{counts.get('bm25', 0):>5} "
            f"{counts.get('hybrid', 0):>5} "
            f"{counts.get('reranker', 0):>5} "
            f"{appearances:>7} "
            f"{len(candidates):>7}  "
            f"{question_preview}"
        )

    print("-" * 98)


def print_query_details(
    query: dict,
    limit: int | None = None,
    preview_chars: int = 300,
) -> None:
    """Print detailed candidate rankings and snippets for one question."""
    candidates = query.get("candidates", [])
    shown = candidates if limit is None else candidates[:limit]

    print("\n" + "=" * 85)
    print(f"QUERY ID: {query['query_id']}")
    print(f"QUESTION: {query['question']}")
    print(f"UNIQUE CANDIDATES: {len(candidates)} (showing {len(shown)})")
    print("=" * 85)

    for index, candidate in enumerate(shown, start=1):
        meta = candidate.get("metadata", {})
        retrieved_by = candidate.get("retrieved_by", {})
        ranks_text = ", ".join(
            f"{method}=#{retrieved_by[method]['rank']} ({retrieved_by[method]['score']:.4f})"
            for method in RETRIEVAL_METHODS
            if method in retrieved_by
        )

        content = candidate.get("content", "").replace("\n", " ").strip()
        if len(content) > preview_chars:
            content = content[:preview_chars] + "..."

        print(f"\n[{index}] {candidate['chunk_id']}")
        print(
            f"    Document: {meta.get('document_name', 'Unknown')} | "
            f"Page: {meta.get('page_number', 'Unknown')} | "
            f"Type: {meta.get('content_type', 'Unknown')}"
        )
        print(f"    Retrieved by: {ranks_text}")
        print(f"    Preview: {content}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect collected retrieval candidates in all_candidates.json."
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATES_FILE,
        help=f"Path to candidates JSON file (default: {DEFAULT_CANDIDATES_FILE}).",
    )
    parser.add_argument(
        "--query-id",
        type=str,
        default=None,
        help="Show detailed candidates for a specific query_id.",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Show detailed candidates for all questions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of candidates to print per query in detail view.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_candidates(args.candidates)
    print_summary(data)

    queries = data.get("queries", [])

    if args.query_id:
        matching = [q for q in queries if q["query_id"] == args.query_id]
        if not matching:
            raise ValueError(f"Query ID not found: {args.query_id}")
        print_query_details(matching[0], limit=args.limit)
    elif args.show_all:
        for query in queries:
            print_query_details(query, limit=args.limit)


if __name__ == "__main__":
    main()
