
SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    " ",
    ""
]


def recursive_split_with_offsets(
    text: str,
    chunk_size: int,
    separators: list[str],
    start_offset: int = 0
) -> list[tuple[str, int, int]]:
    """
    Recursively split text while preserving exact source positions.

    Returns:
        List of (chunk_text, char_start, char_end).
        char_end is exclusive.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if not text:
        return []

    if len(text) <= chunk_size:
        return [(text, start_offset, start_offset + len(text))]

    separator_index = next(
        (
            i for i, sep in enumerate(separators)
            if sep and sep in text
        ),
        None
    )

    # Character-level fallback.
    if separator_index is None:
        return [
            (
                text[i:i + chunk_size],
                start_offset + i,
                start_offset + min(i + chunk_size, len(text))
            )
            for i in range(0, len(text), chunk_size)
        ]

    separator = separators[separator_index]
    remaining_separators = separators[separator_index + 1:]

    parts = text.split(separator)

    segments = []
    cursor = 0

    for index, part in enumerate(parts):
        if index < len(parts) - 1:
            segment = part + separator
        else:
            segment = part

        if segment:
            segments.append((segment, cursor, cursor + len(segment)))

        cursor += len(segment)

    chunks = []
    current_text = ""
    current_start = None
    current_end = None

    for segment, local_start, local_end in segments:

        if len(segment) > chunk_size:

            if current_text:
                chunks.append((
                    current_text,
                    start_offset + current_start,
                    start_offset + current_end
                ))

                current_text = ""
                current_start = None
                current_end = None

            smaller_chunks = recursive_split_with_offsets(
                segment,
                chunk_size,
                remaining_separators,
                start_offset + local_start
            )

            chunks.extend(smaller_chunks)
            continue

        candidate = current_text + segment

        if len(candidate) <= chunk_size:
            if current_start is None:
                current_start = local_start

            current_text = candidate
            current_end = local_end

        else:
            if current_text:
                chunks.append((
                    current_text,
                    start_offset + current_start,
                    start_offset + current_end
                ))

            current_text = segment
            current_start = local_start
            current_end = local_end

    if current_text:
        chunks.append((
            current_text,
            start_offset + current_start,
            start_offset + current_end
        ))

    return chunks


def merge_small_chunks(
    text: str,
    chunks: list[tuple[str, int, int]],
    max_size: int,
    min_size: int = 200
) -> list[tuple[str, int, int]]:
    """
    Merge small raw chunks with adjacent chunks when possible.
    Preserve exact source offsets and source text.
    """

    chunks = chunks.copy()
    index = 0

    while index < len(chunks):

        chunk_text, start, end = chunks[index]

        if len(chunk_text) >= min_size or len(chunks) == 1:
            index += 1
            continue

        # Try merging with previous chunk.
        if index > 0:
            prev_text, prev_start, prev_end = chunks[index - 1]

            if prev_end == start and end - prev_start <= max_size:
                chunks[index - 1] = (
                    text[prev_start:end],
                    prev_start,
                    end
                )

                chunks.pop(index)
                index = max(0, index - 1)
                continue

        # Try merging with next chunk.
        if index + 1 < len(chunks):
            next_text, next_start, next_end = chunks[index + 1]

            if end == next_start and next_end - start <= max_size:
                chunks[index] = (
                    text[start:next_end],
                    start,
                    next_end
                )

                chunks.pop(index + 1)
                continue

        index += 1

    return chunks


def add_overlap_with_offsets(
    text: str,
    chunks: list[tuple[str, int, int]],
    overlap: int,
    chunk_size: int
) -> list[tuple[str, int, int]]:
    """
    Add overlap by extending source ranges backwards.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    result = []
    previous_end = None

    for index, (chunk_text, start, end) in enumerate(chunks):

        if start < 0 or end > len(text) or start >= end:
            raise ValueError("Invalid source offsets")

        if text[start:end] != chunk_text:
            raise ValueError("Chunk does not match source text")

        if previous_end is not None and start != previous_end:
            raise ValueError("Source chunks are not contiguous")

        previous_end = end

        if index == 0 or overlap == 0:
            new_start = start
        else:
            new_start = max(0, start - overlap)

        new_text = text[new_start:end]

        if len(new_text) > chunk_size:
            raise ValueError("Final chunk exceeds configured chunk size")

        result.append((new_text, new_start, end))

    return result


def split_text_with_offsets(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[tuple[str, int, int]]:
    """
    Split text and return chunks with original source offsets.

    Maximum final chunk size includes overlap.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text or not text.strip():
        return []

    source_chunk_size = chunk_size - overlap

    raw_chunks = recursive_split_with_offsets(
        text,
        source_chunk_size,
        SEPARATORS
    )

    # Merge unnecessarily small raw chunks where possible.
    raw_chunks = merge_small_chunks(
        text,
        raw_chunks,
        max_size=source_chunk_size,
        min_size=200
    )

    return add_overlap_with_offsets(
        text,
        raw_chunks,
        overlap,
        chunk_size
    )


def split_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[str]:
    """
    Backward-compatible function returning only chunk text.
    """

    chunks = split_text_with_offsets(text, chunk_size, overlap)

    return [chunk_text for chunk_text, _, _ in chunks]


def recursive_split(
    text: str,
    chunk_size: int,
    separators: list[str]
) -> list[str]:
    """
    Backward-compatible function without overlap.
    """

    chunks = recursive_split_with_offsets(
        text,
        chunk_size,
        separators
    )

    return [chunk_text for chunk_text, _, _ in chunks]


def add_overlap(
    chunks: list[str],
    overlap: int,
    chunk_size: int = 1200
) -> list[str]:
    """
    Backward-compatible string-only overlap function.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    if not chunks:
        return []

    if overlap == 0:
        return chunks.copy()

    result = [chunks[0]]

    for chunk in chunks[1:]:

        available_space = chunk_size - len(chunk)
        overlap_length = min(overlap, available_space)

        overlap_text = (
            result[-1][-overlap_length:]
            if overlap_length > 0
            else ""
        )

        result.append(overlap_text + chunk)

    return result


def create_chunks(
    record: dict,
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[dict]:
    """
    Create metadata-rich chunks from one validated page record.
    """

    required_fields = [
        "document_id",
        "document_name",
        "category",
        "page_number",
        "content"
    ]

    for field in required_fields:
        if field not in record:
            raise ValueError(f"Missing required field: {field}")

    content = record["content"]

    text_chunks = split_text_with_offsets(
        content,
        chunk_size,
        overlap
    )

    result = []

    for index, (chunk_text, start, end) in enumerate(
        text_chunks,
        start=1
    ):

        chunk = {
            "chunk_id": (
                f"{record['document_id']}"
                f"_page_{record['page_number']}"
                f"_chunk_{index:03d}"
            ),
            "document_id": record["document_id"],
            "document_name": record["document_name"],
            "category": record["category"],
            "page_number": record["page_number"],
            "content": chunk_text,
            "char_start": start,
            "char_end": end
        }

        for field in [
            "source_file",
            "extraction_method",
            "content_type",
            "cleaning_status"
        ]:
            if field in record:
                chunk[field] = record[field]

        result.append(chunk)

    return result
