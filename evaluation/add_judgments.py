"""
Interactive manual relevance judgment tool for IndusMind AI.

Grades:
- 3: Highly relevant
- 2: Relevant
- 1: Partially relevant
- 0: Not relevant

Supports skipping, resuming, and atomic saving after every judgment.
Never generates judgments automatically and never overwrites an existing
judgment without explicit user confirmation.
"""

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES_FILE = ROOT / "data" / "evaluation" / "all_candidates.json"
DEFAULT_OUTPUT_FILE = ROOT / "data" / "evaluation" / "retrieval_ground_truth.json"

GRADING_SCALE = {
    "3": "Highly relevant",
    "2": "Relevant",
    "1": "Partially relevant",
    "0": "Not relevant",
}

DEFAULT_PREVIEW_CHARS = 1500
RETRIEVAL_METHODS = ["semantic", "bm25", "hybrid", "reranker"]


def load_candidates(file_path: Path) -> dict:
    """Load collected retrieval candidates."""
    if not file_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_or_init_ground_truth(
    output_file: Path,
    candidates_file: Path,
) -> dict:
    """Load existing ground-truth file to resume, or initialize an empty one."""
    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as file:
            data = json.load(file)
        if "queries" not in data or not isinstance(data["queries"], list):
            raise ValueError(
                f"Existing ground-truth file has invalid format: {output_file}"
            )
        return data

    return {
        "metadata": {
            "source_candidates_file": str(candidates_file),
            "grading_scale": GRADING_SCALE,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        "queries": [],
    }


def save_ground_truth(output_file: Path, ground_truth: dict) -> None:
    """Atomically save ground-truth judgments to JSON."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    ground_truth.setdefault("metadata", {})
    ground_truth["metadata"]["updated_at"] = datetime.now(timezone.utc).isoformat()

    fd, temp_path = tempfile.mkstemp(
        dir=str(output_file.parent),
        prefix=f".{output_file.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            json.dump(ground_truth, temp_file, indent=2, ensure_ascii=False)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, output_file)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def _get_or_create_query_entry(
    ground_truth: dict,
    query_id: str,
    question: str,
) -> dict:
    """Find an existing query entry in ground_truth or create a new one."""
    for entry in ground_truth["queries"]:
        if entry["query_id"] == query_id:
            return entry

    new_entry = {
        "query_id": query_id,
        "question": question,
        "judgments": [],
    }
    ground_truth["queries"].append(new_entry)
    return new_entry


def _find_judgment(query_entry: dict, chunk_id: str) -> dict | None:
    """Return existing judgment dict for chunk_id, or None."""
    for judgment in query_entry["judgments"]:
        if judgment["chunk_id"] == chunk_id:
            return judgment
    return None


def record_judgment(
    query_entry: dict,
    chunk_id: str,
    relevance: int,
) -> None:
    """Store or update a validated relevance grade (0, 1, 2, or 3)."""
    if not isinstance(relevance, int) or isinstance(relevance, bool) or relevance not in (0, 1, 2, 3):
        raise ValueError("Relevance grade must be an integer in {0, 1, 2, 3}.")

    existing = _find_judgment(query_entry, chunk_id)
    if existing is not None:
        existing["relevance"] = relevance
    else:
        query_entry["judgments"].append({
            "chunk_id": chunk_id,
            "relevance": relevance,
        })


def _format_candidate_header(
    query_idx: int,
    total_queries: int,
    query_id: str,
    question: str,
    cand_idx: int,
    total_cands: int,
    candidate: dict,
    existing_grade: int | None,
) -> str:
    """Format candidate metadata and retrieval ranks for display."""
    meta = candidate.get("metadata", {})
    retrieved_by = candidate.get("retrieved_by", {})
    ranks_line = ", ".join(
        f"{method}=#{retrieved_by[method]['rank']} ({retrieved_by[method]['score']:.4f})"
        for method in RETRIEVAL_METHODS
        if method in retrieved_by
    )

    lines = [
        "",
        "=" * 80,
        f"Query [{query_idx}/{total_queries}] {query_id}: {question}",
        f"Candidate [{cand_idx}/{total_cands}] Chunk ID: {candidate['chunk_id']}",
        (
            f"Document: {meta.get('document_name', 'Unknown')} | "
            f"Page: {meta.get('page_number', 'Unknown')} | "
            f"Section: {meta.get('section_heading') or 'N/A'}"
        ),
        f"Retrieved by: {ranks_line}",
    ]
    if existing_grade is not None:
        lines.append(f"Existing judgment: {existing_grade} ({GRADING_SCALE[str(existing_grade)]})")
    lines.append("-" * 80)
    return "\n".join(lines)


def run_judgment_session(
    candidates_file: Path = DEFAULT_CANDIDATES_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    query_id_filter: str | None = None,
    rejudge: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict:
    """Run an interactive manual judgment session with resume support."""
    candidates_data = load_candidates(candidates_file)
    ground_truth = load_or_init_ground_truth(output_file, candidates_file)

    queries = candidates_data.get("queries", [])
    if query_id_filter:
        queries = [q for q in queries if q["query_id"] == query_id_filter]
        if not queries:
            raise ValueError(f"Query ID not found: {query_id_filter}")

    output_fn("\nIndusMind AI — Manual Relevance Judgment Tool")
    output_fn("Grades: 3=Highly relevant | 2=Relevant | 1=Partially relevant | 0=Not relevant")
    output_fn("Commands: s=Skip | f=Toggle full text | q=Save and quit\n")

    quit_requested = False
    added_count = 0
    updated_count = 0
    skipped_count = 0

    for q_idx, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        candidates = query.get("candidates", [])
        query_entry = _get_or_create_query_entry(ground_truth, query_id, question)

        for c_idx, candidate in enumerate(candidates, start=1):
            chunk_id = candidate["chunk_id"]
            existing = _find_judgment(query_entry, chunk_id)

            # Resume automatically by skipping already-judged candidates
            if existing is not None and not rejudge:
                continue

            show_full = False
            content = candidate.get("content", "")

            while True:
                existing_grade = existing["relevance"] if existing is not None else None
                output_fn(
                    _format_candidate_header(
                        q_idx, len(queries), query_id, question,
                        c_idx, len(candidates), candidate, existing_grade,
                    )
                )

                if show_full or len(content) <= DEFAULT_PREVIEW_CHARS:
                    output_fn(content)
                else:
                    output_fn(content[:DEFAULT_PREVIEW_CHARS])
                    output_fn(
                        f"\n... [truncated {len(content) - DEFAULT_PREVIEW_CHARS} chars; enter 'f' for full text]"
                    )

                prompt = "\nGrade [3/2/1/0], [s]kip, [f]ull, [q]uit: "
                choice = input_fn(prompt).strip().lower()

                if choice == "f":
                    show_full = not show_full
                    continue

                if choice == "s":
                    skipped_count += 1
                    output_fn("Skipped.")
                    break

                if choice == "q":
                    quit_requested = True
                    output_fn("Saving progress and exiting...")
                    break

                if choice in GRADING_SCALE:
                    grade = int(choice)

                    # Never overwrite an existing judgment without explicit confirmation
                    if existing is not None:
                        confirm = input_fn(
                            f"Overwrite existing grade {existing['relevance']} with {grade}? [y/N]: "
                        ).strip().lower()
                        if confirm != "y":
                            output_fn("Kept existing judgment.")
                            break
                        record_judgment(query_entry, chunk_id, grade)
                        updated_count += 1
                    else:
                        record_judgment(query_entry, chunk_id, grade)
                        added_count += 1

                    save_ground_truth(output_file, ground_truth)
                    output_fn(f"Saved grade {grade} ({GRADING_SCALE[choice]}).")
                    break

                output_fn("Invalid input. Enter 3, 2, 1, 0, s, f, or q.")

            if quit_requested:
                break

        if quit_requested:
            break

    save_ground_truth(output_file, ground_truth)
    total_judgments = sum(len(q["judgments"]) for q in ground_truth["queries"])

    output_fn("\n" + "=" * 80)
    output_fn(
        f"Session finished | Added: {added_count} | Updated: {updated_count} | "
        f"Skipped: {skipped_count} | Total saved judgments: {total_judgments}"
    )
    output_fn(f"Ground truth file: {output_file}")
    output_fn("=" * 80)

    return {
        "added": added_count,
        "updated": updated_count,
        "skipped": skipped_count,
        "total_judgments": total_judgments,
        "output_file": str(output_file),
    }



def run_batch_judgment_session(
    candidates_file: Path = DEFAULT_CANDIDATES_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    query_id_filter: str | None = None,
    batch_size: int = 5,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict:
    """Display several candidates together and accept comma-separated manual grades.

    Use 3/2/1/0 for grades, s to skip an individual candidate, and q to quit.
    Every accepted grade is saved immediately, preserving resume support.
    """
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for batch mode.")

    candidates_data = load_candidates(candidates_file)
    ground_truth = load_or_init_ground_truth(output_file, candidates_file)
    queries = candidates_data.get("queries", [])

    if query_id_filter:
        queries = [q for q in queries if q["query_id"] == query_id_filter]
        if not queries:
            raise ValueError(f"Query ID not found: {query_id_filter}")

    output_fn("\nIndusMind AI — Batch Manual Relevance Judgment Tool")
    output_fn("Grades: 3=Highly relevant | 2=Relevant | 1=Partially relevant | 0=Not relevant")
    output_fn(f"Batch size: {batch_size} | Enter grades like: 3,0,2,1,s")
    output_fn("Use s to skip one candidate; q to save and quit. Existing judgments are left untouched.\n")

    added_count = 0
    skipped_count = 0
    quit_requested = False

    for q_idx, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        candidates = query.get("candidates", [])
        query_entry = _get_or_create_query_entry(ground_truth, query_id, question)

        pending = []
        for c_idx, candidate in enumerate(candidates, start=1):
            if _find_judgment(query_entry, candidate["chunk_id"]) is None:
                pending.append((c_idx, candidate))

        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            output_fn("\n" + "#" * 88)
            output_fn(f"Query [{q_idx}/{len(queries)}] {query_id}: {question}")
            output_fn(f"Batch candidates {offset + 1}-{offset + len(batch)} of {len(pending)} remaining")
            output_fn("#" * 88)

            for c_idx, candidate in batch:
                output_fn(_format_candidate_header(
                    q_idx, len(queries), query_id, question,
                    c_idx, len(candidates), candidate, None,
                ))
                content = candidate.get("content", "")
                output_fn(content)  # Show full passage so no grading evidence is hidden.

            while True:
                raw = input_fn("\nEnter one grade per candidate, comma-separated (3,0,2,s,...), or q: ").strip().lower()
                if raw == "q":
                    quit_requested = True
                    break
                parts = [part.strip() for part in raw.split(",")]
                if len(parts) != len(batch):
                    output_fn(f"Please enter exactly {len(batch)} values, one for each candidate in order.")
                    continue
                invalid = [part for part in parts if part not in GRADING_SCALE and part != "s"]
                if invalid:
                    output_fn("Invalid value(s). Use only 3, 2, 1, 0, or s.")
                    continue

                for (c_idx, candidate), choice in zip(batch, parts):
                    if choice == "s":
                        skipped_count += 1
                        output_fn(f"Skipped candidate {c_idx}.")
                        continue
                    record_judgment(query_entry, candidate["chunk_id"], int(choice))
                    added_count += 1
                    save_ground_truth(output_file, ground_truth)
                    output_fn(f"Saved candidate {c_idx}: grade {choice} ({GRADING_SCALE[choice]}).")
                break

            if quit_requested:
                break
        if quit_requested:
            break

    save_ground_truth(output_file, ground_truth)
    total_judgments = sum(len(q["judgments"]) for q in ground_truth["queries"])
    output_fn("\n" + "=" * 80)
    output_fn(f"Batch session finished | Added: {added_count} | Skipped: {skipped_count} | Total saved judgments: {total_judgments}")
    output_fn(f"Ground truth file: {output_file}")
    output_fn("=" * 80)
    return {
        "added": added_count,
        "skipped": skipped_count,
        "total_judgments": total_judgments,
        "output_file": str(output_file),
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively assign manual relevance judgments (0-3)."
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATES_FILE,
        help=f"Input candidates JSON path (default: {DEFAULT_CANDIDATES_FILE}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output ground-truth JSON path (default: {DEFAULT_OUTPUT_FILE}).",
    )
    parser.add_argument(
        "--query-id",
        type=str,
        default=None,
        help="Judge candidates for a single query_id only.",
    )
    parser.add_argument(
        "--rejudge",
        action="store_true",
        help="Review already-judged candidates (still asks confirmation before overwriting).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Display this many unjudged candidates together (default: 1; use 5 for batch mode).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")

    if args.batch_size == 1:
        run_judgment_session(
            candidates_file=args.candidates,
            output_file=args.output,
            query_id_filter=args.query_id,
            rejudge=args.rejudge,
        )
    else:
        if args.rejudge:
            raise SystemExit("Batch mode does not support --rejudge. Use the original single-candidate mode for rejudging.")
        run_batch_judgment_session(
            candidates_file=args.candidates,
            output_file=args.output,
            query_id_filter=args.query_id,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
