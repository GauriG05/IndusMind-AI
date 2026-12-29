import json
import math
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[3]

CANDIDATES_FILE = ROOT / "data" / "evaluation" / "all_candidates.json"
GROUND_TRUTH_FILE = ROOT / "data" / "evaluation" / "retrieval_ground_truth.json"

RETRIEVAL_METHODS = ["semantic", "bm25", "hybrid", "reranker"]
TOP_K = 5


def load_json(file_path: Path) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_ranked_results(candidates: list[dict], method: str) -> list[dict]:
    results = []

    for candidate in candidates:
        retrieval_data = candidate.get("retrieved_by", {}).get(method)

        if retrieval_data is None:
            continue

        results.append({
            "chunk_id": candidate["chunk_id"],
            "rank": retrieval_data["rank"],
        })

    return sorted(results, key=lambda item: item["rank"])


def calculate_precision(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    top_results = ranked_results[:top_k]

    judged_results = [
        result for result in top_results
        if result["chunk_id"] in relevance
    ]

    if not judged_results:
        return 0.0

    relevant_count = sum(
        relevance[result["chunk_id"]] > 0
        for result in judged_results
    )

    return relevant_count / len(judged_results)


def calculate_recall(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    total_relevant = sum(
        grade > 0 for grade in relevance.values()
    )

    if total_relevant == 0:
        return 0.0

    retrieved_relevant = sum(
        relevance[result["chunk_id"]] > 0
        for result in ranked_results[:top_k]
        if result["chunk_id"] in relevance
    )

    return retrieved_relevant / total_relevant


def calculate_mrr(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    for result in ranked_results:
        if result["rank"] > top_k:
            continue

        chunk_id = result["chunk_id"]

        if chunk_id in relevance and relevance[chunk_id] > 0:
            return 1.0 / result["rank"]

    return 0.0


def calculate_dcg(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    dcg = 0.0

    for result in ranked_results:
        rank = result["rank"]

        if rank > top_k:
            continue

        grade = relevance.get(result["chunk_id"], 0)
        gain = (2 ** grade) - 1

        dcg += gain / math.log2(rank + 1)

    return dcg


def calculate_ndcg(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    dcg = calculate_dcg(ranked_results, relevance, top_k)

    ideal_grades = sorted(
        relevance.values(),
        reverse=True
    )[:top_k]

    idcg = sum(
        ((2 ** grade) - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def calculate_judged_coverage(
    ranked_results: list[dict],
    relevance: dict,
    top_k: int,
) -> float:
    top_results = ranked_results[:top_k]

    if not top_results:
        return 0.0

    judged_count = sum(
        result["chunk_id"] in relevance
        for result in top_results
    )

    return judged_count / top_k


def evaluate_method(
    candidates: list[dict],
    judgments: list[dict],
    method: str,
    top_k: int = TOP_K,
) -> dict:
    relevance = {
        judgment["chunk_id"]: judgment["relevance"]
        for judgment in judgments
    }

    ranked_results = get_ranked_results(candidates, method)

    return {
        "precision": calculate_precision(
            ranked_results, relevance, top_k
        ),
        "recall": calculate_recall(
            ranked_results, relevance, top_k
        ),
        "mrr": calculate_mrr(
            ranked_results, relevance, top_k
        ),
        "ndcg": calculate_ndcg(
            ranked_results, relevance, top_k
        ),
        "coverage": calculate_judged_coverage(
            ranked_results, relevance, top_k
        ),
    }


def evaluate_all(
    candidates_data: dict,
    ground_truth: dict,
    top_k: int = TOP_K,
) -> dict:
    candidate_queries = {
        query["query_id"]: query
        for query in candidates_data["queries"]
    }

    results = defaultdict(dict)

    for ground_truth_query in ground_truth["queries"]:
        query_id = ground_truth_query["query_id"]

        if query_id not in candidate_queries:
            print(f"Warning: Candidates not found for {query_id}")
            continue

        candidates = candidate_queries[query_id]["candidates"]
        judgments = ground_truth_query["judgments"]

        print(f"\nQuestion: {ground_truth_query['question']}")
        print(f"Query ID: {query_id}")
        print(f"Judged chunks: {len(judgments)}")

        for method in RETRIEVAL_METHODS:
            metrics = evaluate_method(
                candidates,
                judgments,
                method,
                top_k,
            )

            results[query_id][method] = metrics

            print(f"\n{method.upper()}")
            print(f"Precision@{top_k}: {metrics['precision']:.4f}")
            print(f"Recall@{top_k}:    {metrics['recall']:.4f}")
            print(f"MRR@{top_k}:       {metrics['mrr']:.4f}")
            print(f"nDCG@{top_k}:      {metrics['ndcg']:.4f}")
            print(f"Coverage@{top_k}:  {metrics['coverage']:.4f}")

    return dict(results)


def calculate_macro_averages(results: dict) -> dict:
    averages = {}

    for method in RETRIEVAL_METHODS:
        method_metrics = [
            query_results[method]
            for query_results in results.values()
            if method in query_results
        ]

        if not method_metrics:
            continue

        averages[method] = {}

        for metric in [
            "precision",
            "recall",
            "mrr",
            "ndcg",
            "coverage",
        ]:
            values = [
                item[metric]
                for item in method_metrics
            ]

            averages[method][metric] = (
                sum(values) / len(values)
            )

    return averages


def print_comparison(averages: dict, top_k: int = TOP_K) -> None:
    print("\n" + "=" * 75)
    print("OVERALL RETRIEVAL COMPARISON")
    print("=" * 75)

    print(
        f"\n{'Method':<18}"
        f"{'Precision':>11}"
        f"{'Recall':>10}"
        f"{'MRR':>10}"
        f"{'nDCG':>10}"
        f"{'Coverage':>12}"
    )

    print("-" * 75)

    for method, metrics in averages.items():
        print(
            f"{method.upper():<18}"
            f"{metrics['precision']:>11.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['mrr']:>10.4f}"
            f"{metrics['ndcg']:>10.4f}"
            f"{metrics['coverage']:>12.4f}"
        )

    print("-" * 75)
    print(f"\nMetrics calculated at K={top_k}.")


def main():
    print("Loading retrieval candidates and ground truth...")

    candidates_data = load_json(CANDIDATES_FILE)
    ground_truth = load_json(GROUND_TRUTH_FILE)

    print(
        f"Candidate questions: "
        f"{len(candidates_data['queries'])}"
    )
    print(
        f"Judged questions: "
        f"{len(ground_truth['queries'])}"
    )

    results = evaluate_all(
        candidates_data,
        ground_truth,
        TOP_K,
    )

    averages = calculate_macro_averages(results)

    print_comparison(averages, TOP_K)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
