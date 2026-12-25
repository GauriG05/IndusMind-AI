"""Generate embedding_ready_chunks.jsonl from indexing_chunks.jsonl without altering source."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import get_settings
from backend.app.embedding_prep import prepare_chunk_for_embedding


def main() -> int:
    settings = get_settings()
    input_path = settings.processed_dir / "chunks" / "indexing_chunks.jsonl"
    output_path = settings.processed_dir / "chunks" / "embedding_ready_chunks.jsonl"
    report_path = settings.reports_dir / "embedding_prep_summary.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Source indexing dataset not found: {input_path}")

    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    prepared_records: list[dict] = []
    lang_counts: Counter[str] = Counter()
    lang_conf_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    heading_cleaned_out = 0
    heading_kept = 0
    seen_ids: set[str] = set()

    for rec in records:
        prepared = prepare_chunk_for_embedding(rec)
        cid = prepared["chunk_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected: {cid}")
        seen_ids.add(cid)

        # Guarantee original fields were never mutated.
        assert prepared["content"] == rec["content"]
        assert prepared["section_heading"] == rec.get("section_heading")

        if rec.get("section_heading"):
            if prepared["clean_section_heading"] is None:
                heading_cleaned_out += 1
            else:
                heading_kept += 1

        lang_counts[prepared["language"]] += 1
        lang_conf_counts[prepared["language_confidence"]] += 1
        role_counts[prepared["content_role"]] += 1
        prepared_records.append(prepared)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for item in prepared_records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    emb_lengths = [len(item["embedding_text"]) for item in prepared_records]
    summary = {
        "input_file": str(input_path.relative_to(ROOT)).replace("\\", "/"),
        "output_file": str(output_path.relative_to(ROOT)).replace("\\", "/"),
        "total_input_records": len(records),
        "total_prepared_records": len(prepared_records),
        "records_excluded": len(records) - len(prepared_records),
        "unique_chunk_ids_verified": len(seen_ids),
        "language_distribution": dict(sorted(lang_counts.items(), key=lambda x: (-x[1], x[0]))),
        "language_confidence_distribution": dict(sorted(lang_conf_counts.items())),
        "content_role_distribution": dict(sorted(role_counts.items(), key=lambda x: (-x[1], x[0]))),
        "original_headings_kept_in_embedding_text": heading_kept,
        "noisy_headings_omitted_from_embedding_text": heading_cleaned_out,
        "embedding_text_char_stats": {
            "min": min(emb_lengths, default=0),
            "max": max(emb_lengths, default=0),
            "avg": round(sum(emb_lengths) / len(emb_lengths), 2) if emb_lengths else 0,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Prepared {len(prepared_records)}/{len(records)} records (0 excluded).")
    print("Languages:", summary["language_distribution"])
    print("Confidence:", summary["language_confidence_distribution"])
    print("Roles:", summary["content_role_distribution"])
    print(f"Headings kept: {heading_kept} | noisy omitted in embedding_text: {heading_cleaned_out}")
    print(f"Output: {output_path}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
