
import pytest

from backend.app.chunking.text_chunker import (
    SEPARATORS,
    recursive_split,
    recursive_split_with_offsets,
    add_overlap,
    add_overlap_with_offsets,
    split_text,
    split_text_with_offsets,
    create_chunks
)


# TEST 1: Small text should remain one chunk.
def test_small_text():
    text = "Motor maintenance instructions."

    chunks = split_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text


# TEST 2: Empty text should return no chunks.
def test_empty_text():
    assert split_text("") == []


# TEST 3: Whitespace-only text should return no chunks.
def test_whitespace_text():
    assert split_text("   \n\n   ") == []


# TEST 4: Invalid chunk size should raise an error.
def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("Motor maintenance", chunk_size=0)


# TEST 5: Negative overlap should raise an error.
def test_negative_overlap():
    with pytest.raises(ValueError):
        split_text(
            "Motor maintenance",
            chunk_size=100,
            overlap=-1
        )


# TEST 6: Overlap must be smaller than chunk size.
def test_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        split_text(
            "Motor maintenance",
            chunk_size=100,
            overlap=100
        )


# TEST 7: Recursive splitting respects its chunk size.
def test_recursive_split_chunk_size():
    text = "Motor maintenance procedure. " * 100

    chunks = recursive_split(
        text,
        chunk_size=120,
        separators=SEPARATORS
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


# TEST 8: String-only overlap carries previous context.
def test_add_overlap():
    chunks = [
        "ABCDEFGHIJ",
        "KLMNOPQRST"
    ]

    result = add_overlap(chunks, overlap=3)

    assert result[0] == "ABCDEFGHIJ"
    assert result[1] == "HIJKLMNOPQRST"


# TEST 9: Zero overlap preserves chunks.
def test_zero_overlap():
    chunks = [
        "First chunk",
        "Second chunk"
    ]

    result = add_overlap(chunks, overlap=0)

    assert result == chunks


# TEST 10: Paragraph boundaries are preserved.
def test_paragraph_boundary():
    text = "First paragraph.\n\nSecond paragraph."

    chunks = recursive_split(
        text,
        chunk_size=25,
        separators=SEPARATORS
    )

    assert len(chunks) == 2
    assert chunks[0] == "First paragraph.\n\n"
    assert chunks[1] == "Second paragraph."


# TEST 11: Recursive splitting preserves original text.
def test_text_preservation():
    text = (
        "Motor maintenance. Check bearing temperature. "
        "Replace damaged parts."
    )

    chunks = recursive_split(
        text,
        chunk_size=25,
        separators=SEPARATORS
    )

    reconstructed = "".join(chunks)

    assert reconstructed == text


# TEST 12: Recursive splitting tracks exact source offsets.
def test_recursive_split_tracks_offsets():
    text = "First paragraph.\n\nSecond paragraph."

    chunks = recursive_split_with_offsets(
        text,
        chunk_size=25,
        separators=SEPARATORS
    )

    reconstructed = "".join(
        chunk_text for chunk_text, _, _ in chunks
    )

    assert reconstructed == text

    for chunk_text, start, end in chunks:
        assert text[start:end] == chunk_text
        assert end - start == len(chunk_text)


# TEST 13: Non-zero starting offsets are preserved.
def test_recursive_split_custom_start_offset():
    text = "Motor maintenance instructions."

    chunks = recursive_split_with_offsets(
        text,
        chunk_size=120,
        separators=SEPARATORS,
        start_offset=500
    )

    assert chunks == [
        (text, 500, 500 + len(text))
    ]


# TEST 14: Offset-aware overlap preserves source positions.
def test_overlap_preserves_source_offsets():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4

    chunks = recursive_split_with_offsets(
        text,
        chunk_size=25,
        separators=SEPARATORS
    )

    result = add_overlap_with_offsets(
        text,
        chunks,
        overlap=5,
        chunk_size=30
    )

    for chunk_text, start, end in result:
        assert text[start:end] == chunk_text
        assert len(chunk_text) <= 30

    assert result[0][1] == 0
    assert result[1][1] == 20


# TEST 15: Final chunks respect the configured maximum size.
def test_maximum_chunk_size():
    text = "Motor maintenance procedure. " * 100

    chunks = split_text(
        text,
        chunk_size=120,
        overlap=20
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


# TEST 16: Offset-aware chunks cover the original source.
def test_offset_chunks_cover_complete_source():
    text = "Motor maintenance. " * 100

    chunks = split_text_with_offsets(
        text,
        chunk_size=120,
        overlap=20
    )

    assert chunks[0][1] == 0
    assert chunks[-1][2] == len(text)

    for index, (chunk_text, start, end) in enumerate(chunks):

        assert text[start:end] == chunk_text

        if index > 0:
            previous_end = chunks[index - 1][2]

            # The next chunk includes previous context.
            assert start <= previous_end


# TEST 17: Chunk metadata is preserved.
def test_create_chunks_preserves_metadata():
    record = {
        "document_id": "motor_manual_001",
        "document_name": "Motor Maintenance Manual",
        "category": "motors",
        "page_number": 5,
        "content": "Motor maintenance instructions. " * 50,
        "source_file": "data/raw/motor_manual.pdf",
        "extraction_method": "pymupdf_text",
        "content_type": "text",
        "cleaning_status": "validated"
    }

    chunks = create_chunks(
        record,
        chunk_size=120,
        overlap=20
    )

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks, start=1):
        assert chunk["document_id"] == "motor_manual_001"
        assert chunk["document_name"] == "Motor Maintenance Manual"
        assert chunk["category"] == "motors"
        assert chunk["page_number"] == 5
        assert chunk["source_file"] == "data/raw/motor_manual.pdf"
        assert chunk["extraction_method"] == "pymupdf_text"
        assert chunk["chunk_id"].endswith(
            f"chunk_{index:03d}"
        )


# TEST 18: Chunk metadata offsets match original page text.
def test_create_chunks_offsets_match_source():
    record = {
        "document_id": "motor_manual_001",
        "document_name": "Motor Maintenance Manual",
        "category": "motors",
        "page_number": 5,
        "content": "Motor maintenance. " * 100
    }

    chunks = create_chunks(
        record,
        chunk_size=120,
        overlap=20
    )

    original_text = record["content"]

    for chunk in chunks:
        start = chunk["char_start"]
        end = chunk["char_end"]

        assert original_text[start:end] == chunk["content"]
        assert end - start == len(chunk["content"])

from backend.app.chunking.text_chunker import merge_small_chunks


def test_merge_small_chunk_with_previous():
    text = "A" * 400 + "B" * 50 + "C" * 400

    chunks = [
        ("A" * 400, 0, 400),
        ("B" * 50, 400, 450),
        ("C" * 400, 450, 850),
    ]

    result = merge_small_chunks(
        text,
        chunks,
        max_size=500,
        min_size=100
    )

    assert len(result) == 2
    assert result[0] == (text[:450], 0, 450)


def test_merge_small_chunk_with_next():
    text = "A" * 50 + "B" * 400

    chunks = [
        ("A" * 50, 0, 50),
        ("B" * 400, 50, 450),
    ]

    result = merge_small_chunks(
        text,
        chunks,
        max_size=500,
        min_size=100
    )

    assert len(result) == 1
    assert result[0] == (text, 0, 450)


def test_merge_small_chunk_preserves_source_text():
    text = "A" * 400 + "B" * 50 + "C" * 400

    chunks = [
        ("A" * 400, 0, 400),
        ("B" * 50, 400, 450),
        ("C" * 400, 450, 850),
    ]

    result = merge_small_chunks(
        text,
        chunks,
        max_size=500,
        min_size=100
    )

    reconstructed = "".join(chunk[0] for chunk in result)

    assert reconstructed == text
    assert all(text[start:end] == content for content, start, end in result)
    assert all(len(content) <= 500 for content, _, _ in result)
