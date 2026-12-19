"""Metadata normalization and validation helpers for IndusMind AI."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field


CATEGORY_ALIASES: dict[str, str] = {
    "motor": "motors",
    "motors": "motors",
    "pump": "pumps",
    "pumps": "pumps",
    "transformer": "transformers",
    "transformers": "transformers",
    "switchgear": "switchgear",
    "automation": "automation",
}


class CleanedMetadata(BaseModel):
    """Normalized provenance metadata preserved across text and table records."""

    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    file_name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    source_collection: str = "raw"


def normalize_category(raw_category: str | None) -> str:
    """Normalize equipment category names to canonical lowercase identifiers."""
    cleaned = re.sub(r"\s+", "_", (raw_category or "").strip().lower())
    if not cleaned:
        return "uncategorized"
    return CATEGORY_ALIASES.get(cleaned, cleaned)


def normalize_source_file(source_file: str) -> str:
    """Normalize path separators to POSIX forward slashes."""
    return source_file.replace("\\", "/").strip()


def clean_document_name(file_name: str) -> str:
    """Produce a clean display document name while keeping the source filename."""
    stem = Path(file_name).stem
    normalized = re.sub(r"[_\s]+", " ", stem).strip()
    return normalized or file_name


def clean_metadata(
    document_id: str,
    file_name: str,
    category: str,
    source_file: str,
    source_collection: str = "raw",
) -> CleanedMetadata:
    """Normalize and validate document-level metadata fields."""
    return CleanedMetadata(
        document_id=document_id.strip(),
        document_name=clean_document_name(file_name),
        file_name=file_name.strip(),
        category=normalize_category(category),
        source_file=normalize_source_file(source_file),
        source_collection=(source_collection or "raw").strip().lower(),
    )
