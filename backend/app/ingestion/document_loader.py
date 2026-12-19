"""Document discovery and inventory utilities for IndusMind AI."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import pymupdf
from pydantic import BaseModel, Field

from backend.app.core.config import Settings
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_INVENTORY_EXTENSIONS: dict[str, str] = {
    ".pdf": "PDF",
    ".csv": "CSV",
    ".json": "JSON",
    ".jsonl": "JSONL",
    ".xlsx": "Excel",
    ".xls": "Excel",
    ".txt": "Text",
    ".parquet": "Parquet",
}


class DiscoveredDocument(BaseModel):
    """Metadata record describing a discovered file or PDF manual."""

    document_id: str
    file_name: str
    file_format: str
    file_size_bytes: int = Field(ge=0)
    category: str
    page_count: int | None = None
    source_folder: str
    source_file: str
    source_collection: str
    absolute_path: Path


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "document"


def build_document_id(category: str, file_path: Path, project_root: Path) -> str:
    """Create a deterministic, collision-resistant document ID."""
    try:
        rel = file_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        rel = file_path.resolve().as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
    return f"{_slugify(category)}__{_slugify(file_path.stem)}__{digest}"


def infer_category(file_path: Path, base_dir: Path) -> str:
    """Infer equipment or dataset category from relative directory structure."""
    try:
        rel = file_path.resolve().relative_to(base_dir.resolve())
        if len(rel.parts) > 1:
            return rel.parts[0].lower()
    except ValueError:
        pass
    name = file_path.stem.lower()
    for keyword, cat in (
        ("motor", "motors"),
        ("pump", "pumps"),
        ("transformer", "transformers"),
        ("switchgear", "switchgear"),
        ("automation", "automation"),
    ):
        if keyword in name:
            return cat
    return "uncategorized"


def get_pdf_page_count(pdf_path: Path) -> int | None:
    """Return the page count of a PDF without crashing on unreadable files."""
    try:
        with pymupdf.open(pdf_path) as doc:
            return doc.page_count
    except Exception as exc:
        logger.warning("Unable to read PDF page count for %s: %s", pdf_path, exc)
        return None


def discover_files_in_roots(
    roots: Iterable[tuple[str, Path]],
    project_root: Path,
    extensions: set[str] | None = None,
    include_pdf_page_count: bool = True,
) -> list[DiscoveredDocument]:
    """Recursively discover files under the given labeled root directories."""
    records: list[DiscoveredDocument] = []
    seen_paths: set[Path] = set()

    for collection_name, root_dir in roots:
        if not root_dir.exists():
            continue
        for file_path in sorted(root_dir.rglob("*")):
            if not file_path.is_file():
                continue
            resolved = file_path.resolve()
            if resolved in seen_paths:
                continue
            ext = file_path.suffix.lower()
            if extensions is not None and ext not in extensions:
                continue
            seen_paths.add(resolved)

            file_format = SUPPORTED_INVENTORY_EXTENSIONS.get(
                ext, ext.lstrip(".").upper() or "UNKNOWN"
            )
            category = infer_category(file_path, root_dir)
            page_count = (
                get_pdf_page_count(file_path)
                if ext == ".pdf" and include_pdf_page_count
                else None
            )
            try:
                rel_file = resolved.relative_to(project_root.resolve()).as_posix()
                rel_folder = resolved.parent.relative_to(project_root.resolve()).as_posix()
            except ValueError:
                rel_file = resolved.as_posix()
                rel_folder = resolved.parent.as_posix()

            records.append(
                DiscoveredDocument(
                    document_id=build_document_id(category, file_path, project_root),
                    file_name=file_path.name,
                    file_format=file_format,
                    file_size_bytes=file_path.stat().st_size,
                    category=category,
                    page_count=page_count,
                    source_folder=rel_folder,
                    source_file=rel_file,
                    source_collection=collection_name,
                    absolute_path=resolved,
                )
            )
    return records


def discover_pdfs(
    settings: Settings,
    include_external_manuals: bool = True,
) -> list[DiscoveredDocument]:
    """Discover all PDF manuals in data/raw and optionally data/external/manuals."""
    roots: list[tuple[str, Path]] = [("raw", settings.raw_data_dir)]
    if include_external_manuals:
        roots.append(("external_manuals", settings.external_manuals_dir))
    return discover_files_in_roots(
        roots=roots,
        project_root=settings.project_root,
        extensions={".pdf"},
        include_pdf_page_count=True,
    )


def generate_full_inventory(settings: Settings) -> list[DiscoveredDocument]:
    """Recursively inventory raw, external manuals, and external datasets."""
    roots: list[tuple[str, Path]] = [
        ("raw", settings.raw_data_dir),
        ("external_manuals", settings.external_manuals_dir),
        ("external_datasets", settings.external_datasets_dir),
    ]
    return discover_files_in_roots(
        roots=roots,
        project_root=settings.project_root,
        extensions=None,
        include_pdf_page_count=True,
    )
