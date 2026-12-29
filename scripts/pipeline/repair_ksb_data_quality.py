"""Targeted, allowlisted 25-record data-quality repair for the KSB GAMMA manual.

Synchronizes:
- data/processed/chunks/recursive_text_chunks.jsonl
- data/processed/chunks/table_chunks.jsonl
- data/processed/chunks/indexing_chunks.jsonl
- data/processed/chunks/embedding_ready_chunks.jsonl
- data/processed/embeddings/chunk_metadata.jsonl
- data/processed/embeddings/document_embeddings.npy
- data/chroma_db/ (collection: industrial_documents)

Re-embeds ONLY the 17 modified chunks using the existing Qwen3-Embedding-0.6B
model, removes the 8 confirmed duplicate flattened table text chunks from
active indexing, and preserves all 2,973 unrelated vectors byte-for-byte.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.embedding_prep import prepare_chunk_for_embedding
from backend.app.embedding.embedding_model import EMBEDDING_DIMENSION, generate_document_embeddings
from backend.app.vector_store.chroma_store import get_chroma_client, get_collection
from backend.app.vector_store.index_documents import prepare_chroma_metadata

CHUNKS_DIR = ROOT / "data" / "processed" / "chunks"
EMB_DIR = ROOT / "data" / "processed" / "embeddings"

RECURSIVE_TEXT_FILE = CHUNKS_DIR / "recursive_text_chunks.jsonl"
TABLE_CHUNKS_FILE = CHUNKS_DIR / "table_chunks.jsonl"
INDEXING_FILE = CHUNKS_DIR / "indexing_chunks.jsonl"
EMBEDDING_READY_FILE = CHUNKS_DIR / "embedding_ready_chunks.jsonl"
CHUNK_META_FILE = EMB_DIR / "chunk_metadata.jsonl"
EMBEDDINGS_FILE = EMB_DIR / "document_embeddings.npy"

DOC_ID = "pumps__ksb_gamma_pump_operation_installation_manual__494ef1b4"

SUPPRESSED_DUPLICATE_IDS = (
    f"{DOC_ID}_page_51_chunk_002",
    f"{DOC_ID}_page_52_chunk_001",
    f"{DOC_ID}_page_52_chunk_002",
    f"{DOC_ID}_page_52_chunk_003",
    f"{DOC_ID}_page_53_chunk_001",
    f"{DOC_ID}_page_53_chunk_002",
    f"{DOC_ID}_page_53_chunk_003",
    f"{DOC_ID}_page_54_chunk_001",
)

TROUBLESHOOTING_TABLE_IDS = (
    f"{DOC_ID}__p51_t1_chunk_001",
    f"{DOC_ID}__p51_t1_chunk_002",
    f"{DOC_ID}__p52_t1_chunk_001",
    f"{DOC_ID}__p52_t1_chunk_002",
    f"{DOC_ID}__p52_t1_chunk_003",
    f"{DOC_ID}__p52_t1_chunk_004",
    f"{DOC_ID}__p53_t1_chunk_001",
    f"{DOC_ID}__p53_t1_chunk_002",
    f"{DOC_ID}__p53_t1_chunk_003",
    f"{DOC_ID}__p53_t1_chunk_004",
    f"{DOC_ID}__p54_t1_chunk_001",
    f"{DOC_ID}__p54_t1_chunk_002",
)

FIG21_TABLE_ID = f"{DOC_ID}__p54_t2_chunk_001"
PAGE_51_KEPT_ID = f"{DOC_ID}_page_51_chunk_001"
PAGE_54_KEPT_ID = f"{DOC_ID}_page_54_chunk_002"
PAGE_37_TABLE_ID = f"{DOC_ID}__p37_t1_chunk_001"
PAGE_37_TEXT_ID = f"{DOC_ID}_page_37_chunk_002"

MODIFIED_IDS = (
    *TROUBLESHOOTING_TABLE_IDS,
    FIG21_TABLE_ID,
    PAGE_51_KEPT_ID,
    PAGE_54_KEPT_ID,
    PAGE_37_TABLE_ID,
    PAGE_37_TEXT_ID,
)

ALLOWLIST_IDS = set(SUPPRESSED_DUPLICATE_IDS) | set(MODIFIED_IDS)

# Verbatim fault-code legend and footnotes from KSB GAMMA pages 51 and 53.
KSB_TROUBLESHOOTING_LEGEND = (
    "Legend: "
    "A=Pump discharge pressure is too low; "
    "B=Excessive discharge pressure; "
    "C=Excessive flow rate; "
    "D=Insufficient flow rate; "
    "E=Excessive power consumption; "
    "F=Pump is running, but does not deliver; "
    "G=Pump stops during operation; "
    "H=Vibrations and noise during pump operation; "
    "I=Impermissible temperature increase in the pump; "
    "J=Excessive bearing temperature; "
    "K=Excessive leakage at the shaft seal; "
    "L=Motor is overloaded; "
    "M=Leakage at the pump."
)
KSB_FOOTNOTE_14 = (
    "Footnote 14): Pump pressure must be released before attempting to "
    "remedy faults on parts which are subjected to pressure."
)
KSB_FOOTNOTE_15 = "Footnote 15): If any"

SECTION_8_HEADING = "8 Trouble-shooting"
SECTION_8_1_HEADING = "8.1 Explanation of faults"
HEADING_SOURCE_TAG = "manual_repair_two_line_heading"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _write_npy_atomic(path: Path, array: np.ndarray) -> None:
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}_",
        suffix=".tmp.npy",
    )
    os.close(fd)
    try:
        with open(tmp_path, "wb") as handle:
            np.save(handle, array)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _patch_indexing_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Apply the verified targeted fix to one allowlisted indexing record."""
    cid = rec["chunk_id"]
    if cid not in MODIFIED_IDS:
        raise AssertionError(f"Attempted to patch non-allowlisted chunk: {cid}")

    updated = dict(rec)

    if cid in TROUBLESHOOTING_TABLE_IDS:
        old_sec = updated.get("section_heading")
        expected_old = (
            "NPSHA"
            if cid.startswith(f"{DOC_ID}__p54_t1_")
            else "7.5.2.4 Final installation of the rotor"
        )
        if old_sec != expected_old:
            raise AssertionError(
                f"Unexpected section_heading for {cid}: {old_sec!r} (expected {expected_old!r})"
            )

        content = updated["content"]
        if KSB_TROUBLESHOOTING_LEGEND in content:
            raise AssertionError(f"Legend already present in {cid}")

        parts = content.split("\n\n", 1)
        if len(parts) != 2 or not parts[0].startswith("Document: "):
            raise AssertionError(f"Unexpected table content format in {cid}")

        header_line = parts[0].replace(
            f"Section: {expected_old}",
            f"Section: {SECTION_8_HEADING}",
        )
        annotation_lines = [KSB_TROUBLESHOOTING_LEGEND, KSB_FOOTNOTE_14]
        if cid.startswith(f"{DOC_ID}__p53_t1_"):
            annotation_lines.append(KSB_FOOTNOTE_15)

        new_content = header_line + "\n\n" + "\n".join(annotation_lines) + "\n\n" + parts[1]
        updated["content"] = new_content
        updated["char_count"] = len(new_content)
        updated["section_heading"] = SECTION_8_HEADING
        updated["section_heading_source"] = HEADING_SOURCE_TAG
        updated["table_legend"] = KSB_TROUBLESHOOTING_LEGEND
        return updated

    if cid == FIG21_TABLE_ID:
        if updated.get("section_heading") != "NPSHA":
            raise AssertionError(f"Unexpected section_heading for {cid}: {updated.get('section_heading')!r}")
        updated["content"] = updated["content"].replace(
            "Section: NPSHA",
            f"Section: {SECTION_8_1_HEADING}",
        )
        updated["char_count"] = len(updated["content"])
        updated["section_heading"] = SECTION_8_1_HEADING
        updated["section_heading_source"] = HEADING_SOURCE_TAG
        return updated

    if cid == PAGE_51_KEPT_ID:
        if updated.get("section_heading") != "7.5.2.4 Final installation of the rotor":
            raise AssertionError(f"Unexpected section_heading for {cid}")
        marker = "\nTable 17: Trouble-shooting\n"
        if marker not in updated["content"]:
            raise AssertionError(f"Expected marker {marker!r} missing in {cid}")
        trimmed = updated["content"].split(marker, 1)[0].rstrip() + "\n\n" + KSB_FOOTNOTE_14
        updated["content"] = trimmed
        updated["char_count"] = len(trimmed)
        updated["char_end"] = updated["char_start"] + len(updated["content"].split("\n\n" + KSB_FOOTNOTE_14)[0])
        updated["section_heading"] = SECTION_8_HEADING
        updated["section_heading_source"] = HEADING_SOURCE_TAG
        return updated

    if cid == PAGE_54_KEPT_ID:
        if updated.get("section_heading") != "NPSHA":
            raise AssertionError(f"Unexpected section_heading for {cid}")
        marker = "8.1\nExplanation of faults"
        if marker in updated["content"]:
            trimmed = updated["content"].split(marker, 1)[1]
            trimmed = marker + trimmed
        else:
            # Page 54 chunk 002 starts mid-table before Fig. 21 legend.
            fig_marker = "The example illustrated in the diagram"
            if fig_marker not in updated["content"]:
                raise AssertionError(f"Expected prose marker missing in {cid}")
            trimmed = "8.1 Explanation of faults\n" + updated["content"][updated["content"].index(fig_marker):]
        updated["content"] = trimmed
        updated["char_count"] = len(trimmed)
        updated["section_heading"] = SECTION_8_1_HEADING
        updated["section_heading_source"] = HEADING_SOURCE_TAG
        return updated

    if cid in (PAGE_37_TABLE_ID, PAGE_37_TEXT_ID):
        content = updated["content"]
        if content.count("6.39)") != 1 or content.count("7.611)") != 1:
            raise AssertionError(
                f"Expected exact single occurrences of 6.39) and 7.611) in {cid}, "
                f"got {content.count('6.39)')} and {content.count('7.611)')}"
            )
        new_content = content.replace("6.39)", "6.3 [fn 9)]").replace("7.611)", "7.6 [fn 11)]")
        updated["content"] = new_content
        updated["char_count"] = len(new_content)
        return updated

    raise AssertionError(f"Unhandled allowlisted ID: {cid}")


def main() -> None:
    assert len(SUPPRESSED_DUPLICATE_IDS) == 8
    assert len(MODIFIED_IDS) == 17
    assert len(ALLOWLIST_IDS) == 25
    assert set(SUPPRESSED_DUPLICATE_IDS).isdisjoint(MODIFIED_IDS)

    print("Loading active datasets...")
    rec_text = _load_jsonl(RECURSIVE_TEXT_FILE)
    tbl_chunks = _load_jsonl(TABLE_CHUNKS_FILE)
    idx_chunks = _load_jsonl(INDEXING_FILE)
    emb_ready = _load_jsonl(EMBEDDING_READY_FILE)
    meta_records = _load_jsonl(CHUNK_META_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)

    # Pre-flight parity & safety assertions
    assert len(idx_chunks) == len(emb_ready) == len(meta_records) == embeddings.shape[0] == 2998
    assert embeddings.shape[1] == EMBEDDING_DIMENSION
    assert [r["chunk_id"] for r in idx_chunks] == [r["chunk_id"] for r in emb_ready] == [r["chunk_id"] for r in meta_records]

    all_ids = {r["chunk_id"] for r in idx_chunks}
    missing = ALLOWLIST_IDS - all_ids
    if missing:
        raise AssertionError(f"Allowlisted chunk IDs missing from indexing dataset: {sorted(missing)}")

    # Verify Nidec false-positive reference is untouched and present
    nidec_hits = [
        r["chunk_id"] for r in idx_chunks
        if "nidec" in r["document_id"] and "(see section 2.3)" in r["content"]
    ]
    assert nidec_hits, "Expected Nidec '(see section 2.3)' reference not found"

    # Build updated active records (preserving exact ordering of remaining 2,990 rows)
    suppressed_set = set(SUPPRESSED_DUPLICATE_IDS)
    new_idx_chunks: list[dict[str, Any]] = []
    new_emb_ready: list[dict[str, Any]] = []
    new_meta_records: list[dict[str, Any]] = []
    kept_vector_indices: list[int] = []
    modified_positions: list[int] = []
    modified_emb_texts: list[str] = []
    modified_records_for_chroma: list[dict[str, Any]] = []
    old_untouched_vectors: list[np.ndarray] = []

    patched_by_id: dict[str, dict[str, Any]] = {}

    for old_pos, rec in enumerate(idx_chunks):
        cid = rec["chunk_id"]
        if cid in suppressed_set:
            continue

        new_pos = len(new_idx_chunks)
        kept_vector_indices.append(old_pos)

        if cid in MODIFIED_IDS:
            patched = _patch_indexing_record(rec)
            prepared = prepare_chunk_for_embedding(patched)
            patched_by_id[cid] = patched
            new_idx_chunks.append(patched)
            new_emb_ready.append(prepared)
            new_meta_records.append(prepared)
            modified_positions.append(new_pos)
            modified_emb_texts.append(prepared["embedding_text"])
            modified_records_for_chroma.append(prepared)
        else:
            new_idx_chunks.append(rec)
            new_emb_ready.append(emb_ready[old_pos])
            new_meta_records.append(meta_records[old_pos])
            old_untouched_vectors.append(embeddings[old_pos])

    assert len(new_idx_chunks) == 2990
    assert len(modified_positions) == 17

    # Also synchronize recursive_text_chunks.jsonl and table_chunks.jsonl
    new_rec_text: list[dict[str, Any]] = []
    for rec in rec_text:
        cid = rec["chunk_id"]
        if cid in suppressed_set:
            flagged = dict(rec)
            flagged["index_eligible"] = False
            flagged["skip_reason"] = "duplicate_flattened_table"
            new_rec_text.append(flagged)
        elif cid in patched_by_id:
            new_rec_text.append(patched_by_id[cid])
        else:
            new_rec_text.append(rec)

    new_tbl_chunks: list[dict[str, Any]] = [
        patched_by_id.get(rec["chunk_id"], rec)
        for rec in tbl_chunks
    ]
    assert sum(1 for r in new_rec_text if r["index_eligible"]) + len(new_tbl_chunks) == 2990

    # Re-embed ONLY the 17 modified chunks using the existing Qwen3 model.
    print("Re-embedding ONLY the 17 modified chunks using Qwen3-Embedding-0.6B...")
    new_vectors = generate_document_embeddings(modified_emb_texts, batch_size=4)
    assert new_vectors.shape == (17, EMBEDDING_DIMENSION)
    assert np.isfinite(new_vectors).all()
    norms = np.linalg.norm(new_vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Assemble updated embedding matrix copying all 2,973 untouched vectors verbatim.
    new_embeddings = embeddings[kept_vector_indices].copy()
    for local_i, new_pos in enumerate(modified_positions):
        new_embeddings[new_pos] = new_vectors[local_i]

    # Verify all 2,973 untouched vectors are byte-for-byte identical.
    untouched_mask = np.ones(len(new_embeddings), dtype=bool)
    untouched_mask[modified_positions] = False
    untouched_after = new_embeddings[untouched_mask]
    untouched_before = np.stack(old_untouched_vectors, axis=0)
    assert np.array_equal(untouched_before, untouched_after), "Untouched embedding vector changed!"
    assert new_embeddings.shape == (2990, EMBEDDING_DIMENSION)
    print(f"Verified {untouched_after.shape[0]} untouched vectors are byte-for-byte identical.")

    # Update ChromaDB in place (upsert 17 modified + delete 8 suppressed)
    print("Updating ChromaDB in place...")
    client = get_chroma_client()
    collection = get_collection(client)
    assert collection.count() == 2998, f"Expected 2998 in ChromaDB, got {collection.count()}"

    upsert_ids = [r["chunk_id"] for r in modified_records_for_chroma]
    upsert_docs = [r["content"] for r in modified_records_for_chroma]
    upsert_metas = [prepare_chroma_metadata(r) for r in modified_records_for_chroma]

    collection.upsert(
        ids=upsert_ids,
        embeddings=new_vectors.tolist(),
        documents=upsert_docs,
        metadatas=upsert_metas,
    )
    collection.delete(ids=list(SUPPRESSED_DUPLICATE_IDS))
    assert collection.count() == 2990, f"Expected 2990 in ChromaDB after update, got {collection.count()}"

    # Atomically write all synchronized JSONL & NPY files
    print("Writing synchronized dataset files atomically...")
    _write_jsonl_atomic(RECURSIVE_TEXT_FILE, new_rec_text)
    _write_jsonl_atomic(TABLE_CHUNKS_FILE, new_tbl_chunks)
    _write_jsonl_atomic(INDEXING_FILE, new_idx_chunks)
    _write_jsonl_atomic(EMBEDDING_READY_FILE, new_emb_ready)
    _write_jsonl_atomic(CHUNK_META_FILE, new_meta_records)
    _write_npy_atomic(EMBEDDINGS_FILE, new_embeddings)

    print("\nREPAIR COMPLETE!")
    print("Active records (all 5 stores): 2990")
    print("Updated & re-embedded chunks:  17")
    print("Suppressed duplicate chunks:   8")
    print("Untouched vectors preserved:   2973 (byte-for-byte identical)")


if __name__ == "__main__":
    main()
