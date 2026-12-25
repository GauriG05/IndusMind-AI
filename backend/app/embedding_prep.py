"""Lightweight pre-embedding preparation for IndusMind AI chunks.

Adds derived metadata (`language`, `language_confidence`, `content_role`,
`clean_section_heading`, and `embedding_text`) to a separate prepared dataset
without modifying original chunk content, IDs, or metadata.
"""

from __future__ import annotations

import re
from typing import Any

from backend.app.chunking import NON_SECTION_HEADINGS

# Lightweight stopword sets for European languages present in industrial manuals.
_LANGUAGE_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the", "and", "for", "with", "must", "that", "from", "are", "not",
            "will", "this", "have", "should", "when", "before", "after", "which",
            "into", "can", "all", "may", "only", "been", "does", "check", "motor",
        }
    ),
    "de": frozenset(
        {
            "und", "der", "die", "das", "nicht", "bei", "für", "mit", "werden",
            "ist", "ein", "eine", "sind", "oder", "wenn", "nach", "vor", "muss",
            "durch", "zum", "zur", "auch", "noch", "wird", "über", "von",
        }
    ),
    "fr": frozenset(
        {
            "les", "des", "une", "pour", "dans", "sur", "est", "sont", "pas",
            "avec", "par", "que", "qui", "être", "aux", "cette", "ces", "doit",
            "avant", "après", "peut", "mais", "sous", "sans", "moteur",
        }
    ),
    "es": frozenset(
        {
            "los", "las", "una", "para", "por", "con", "del", "que", "está",
            "son", "como", "debe", "antes", "después", "pero", "sobre", "entre",
            "esta", "este", "puede", "todos", "sin", "motores", "instalación",
        }
    ),
    "it": frozenset(
        {
            "gli", "delle", "nella", "che", "non", "per", "con", "sono", "alla",
            "degli", "nel", "dei", "deve", "essere", "prima", "dopo", "questo",
            "questa", "anche", "come", "motore", "motori", "sul", "tra",
        }
    ),
    "pt": frozenset(
        {
            "não", "para", "com", "dos", "das", "uma", "por", "está", "que",
            "como", "deve", "antes", "após", "esta", "este", "pode", "todos",
            "sem", "pela", "pelo", "mais", "ser", "motores", "instalação",
        }
    ),
    "sv": frozenset(
        {
            "och", "att", "för", "med", "inte", "är", "som", "till", "eller",
            "vid", "det", "den", "ska", "måste", "före", "efter", "kan", "alla",
            "från", "ett", "har", "om", "på", "av",
        }
    ),
    "fi": frozenset(
        {
            "ja", "on", "ei", "tai", "kun", "jos", "että", "sekä", "myös",
            "kuin", "voi", "tulee", "ennen", "jälkeen", "joka", "ole", "vain",
            "yli", "alle", "ovat", "sen", "moottorin",
        }
    ),
    "tr": frozenset(
        {
            "ve", "ile", "için", "bir", "bu", "olan", "olarak", "gibi", "veya",
            "ise", "daha", "sonra", "önce", "kadar", "her", "değil", "tüm",
            "motor", "bakım", "emniyet",
        }
    ),
}

# Match Unicode letters only (excludes digits and underscores) for stopword scoring.
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Headings that add noise rather than topical section context in embedding_text.
# Extends the shared English NON_SECTION_HEADINGS set with foreign warning banners
# and generic table column labels found in multilingual manuals.
_NOISY_HEADING_EXACT = NON_SECTION_HEADINGS | frozenset(
    {
        "ENGLISH",
        # Foreign safety banner equivalents (FR, ES/PT, IT, DE, FI, ES, TR, DA, NL, PL, SV)
        "AVERTISSEMENT",
        "AVISO",
        "AVVERTENZA",
        "WARNUNG",
        "VAROITUS",
        "ADVERTENCIA",
        "UYARI",
        "ADVARSEL",
        "WAARSCHUWING",
        "UWAGA",
        "OSTRZEŻENIE",
        "ATTENTION",
        "GEFAHR",
        "PERIGO",
        "PERICOLO",
        "PELIGRO",
        "FARA",
        "CAUSE",
        "TROUBLE",
        "PROBLEM",
        "ODER",
        "IDIDI",
    }
)

# Grundfos technical drawing references (e.g., "TM01 9988 3600").
_TM_DRAWING_ID_RE = re.compile(r"^TM0\d(?:\s+\d{3,4}){1,3}$", re.IGNORECASE)
# Siemens manual document code stamped on page headers (e.g., "L1D30272269A").
_MANUAL_DOC_CODE_RE = re.compile(r"^L\d[A-Z0-9]{7,}$", re.IGNORECASE)
# Three or more dot leaders used in table-of-contents lines (e.g., ". . . .").
_TOC_DOT_LEADER_RE = re.compile(r"(?:\.\s*){3,}")
_TOC_HEADER_RE = re.compile(
    r"^\s*(?:table of contents|general contents|contents)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_COPYRIGHT_RE = re.compile(
    r"\b(?:copyright|all rights reserved|trademarks?|registered trademark|"
    r"disclaimer|liability|reproduction|no part of this|printed in|"
    r"subject to change without notice|legal information|telif hakkı)\b",
    re.IGNORECASE,
)
_TECHNICAL_PROTECT_RE = re.compile(
    r"(?:\b(?:kW|MW|kVA|Hz|rpm|r/min|bar|MPa|kPa|mm|cm|kg|Nm|N·m|m³/h|l/min|mA|VDC|VAC|kV)\b"
    r"|°C|°F|\d+\s*(?:V|A|W|N)\b|\b(?:DANGER|WARNING|CAUTION|HAZARD)\b"
    r"|\b[A-Z]{2,5}[0-9][A-Z0-9\-\.\*/]{2,}\b)",
    re.IGNORECASE,
)
_SAFETY_PROCEDURE_RE = re.compile(
    r"\b(?:DANGER|WARNING|CAUTION|disconnect power|before servicing|turn off|switch off)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> tuple[str, str]:
    """Detect language conservatively using stopwords.

    Returns ``(language_code, confidence)`` where ``confidence`` is
    ``"high"``, ``"medium"``, or ``"low"``. Ambiguous or short/numeric text
    returns ``("unknown", "low")`` rather than guessing.
    """
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    if len(words) < 12:
        return "unknown", "low"

    scores: list[tuple[int, str]] = []
    for lang, stopwords in _LANGUAGE_STOPWORDS.items():
        hits = sum(1 for w in words if w in stopwords)
        scores.append((hits, lang))
    scores.sort(reverse=True)

    top_hits, top_lang = scores[0]
    second_hits = scores[1][0] if len(scores) > 1 else 0
    density = top_hits / len(words)

    if top_hits < 3 or density < 0.04:
        return "unknown", "low"
    if top_hits >= 6 and (top_hits - second_hits) >= 3 and density >= 0.08:
        return top_lang, "high"
    if (top_hits - second_hits) >= 2:
        return top_lang, "medium"
    return "unknown", "low"


def _strip_table_context_line(content: str) -> str:
    """Extract only the Markdown table body (without the Document|Page header line)."""
    lines = content.splitlines()
    if lines and lines[0].startswith("Document: "):
        body_start = 1
        while body_start < len(lines) and not lines[body_start].strip():
            body_start += 1
        return "\n".join(lines[body_start:])
    return content


def clean_section_heading_for_embedding(heading: str | None) -> str | None:
    """Return a cleaned heading for ``embedding_text``, or ``None`` if noisy.

    Never modifies the original ``section_heading`` metadata field.
    """
    if not heading:
        return None
    cleaned = " ".join(heading.split()).strip()
    if len(cleaned) < 3:
        return None
    upper = cleaned.upper().rstrip(":!")
    if upper in _NOISY_HEADING_EXACT or upper.startswith("HAZARD OF "):
        return None
    if _TM_DRAWING_ID_RE.match(cleaned):
        return None
    if _MANUAL_DOC_CODE_RE.match(cleaned):
        return None
    if _TOC_DOT_LEADER_RE.search(cleaned):
        return None
    return cleaned


def classify_content_role(record: dict[str, Any]) -> str:
    """Classify a chunk into a retrieval role without dropping short technical specs.

    Roles:
        table, toc, front_matter, back_matter, legal, divider, technical_content
    """
    if record.get("content_type") == "table":
        return "table"

    content = record.get("content") or ""
    page_number = int(record.get("page_number") or 0)
    page_cls = record.get("page_classification") or ""
    has_tech_signal = bool(_TECHNICAL_PROTECT_RE.search(content))
    has_safety_proc = bool(_SAFETY_PROCEDURE_RE.search(content))

    # 1. Explicit table of contents pages / chunks
    dot_leaders = len(_TOC_DOT_LEADER_RE.findall(content))
    if dot_leaders >= 4:
        return "toc"
    if _TOC_HEADER_RE.search(content) and dot_leaders >= 2:
        return "toc"

    # 2. Explicit front/back rasterized covers
    if page_cls == "rasterized_front_cover":
        return "front_matter"
    if page_cls == "rasterized_back_cover":
        return "back_matter"

    # 3. Photo section dividers (never override if real technical specs/warnings exist)
    if page_cls == "section_divider_with_photo" and not has_tech_signal:
        return "divider"

    # 4. Copyright / trademark / legal disclaimer pages (unless they carry safety procedures)
    if len(_COPYRIGHT_RE.findall(content)) >= 2 and not has_safety_proc:
        return "legal"

    # 5. Page 1 cover/title material when lacking concrete technical instructions/specs
    if page_number == 1 and not has_safety_proc and len(content.strip()) < 400 and not re.search(
        r"\b\d+(?:[.,]\d+)?\s*(?:kW|MW|kVA|Hz|rpm|bar|MPa|mm|Nm|°C|°F|V|A)\b",
        content,
        re.IGNORECASE,
    ):
        return "front_matter"

    # 6. Short pure marketing/URL/note divider lines with zero technical signal
    stripped = content.strip()
    if (
        not has_tech_signal
        and len(stripped) < 120
        and (
            "www." in stripped.lower()
            or "product highlights" in stripped.lower()
            or "distributor close to you" in stripped.lower()
            or stripped.lower().startswith("notes ")
        )
    ):
        return "divider"

    return "technical_content"


def build_embedding_text(
    record: dict[str, Any],
    clean_heading: str | None,
) -> str:
    """Format model-ready embedding text separately for text vs table chunks.

    - Preserves original ``content`` unchanged.
    - Avoids duplicating document/category/page headers on table chunks.
    - Omits opaque ``Table ID`` hashes from table ``embedding_text``.
    - Omits noisy/empty section headings.
    """
    doc_name = record["document_name"]
    category = record["category"]
    page_number = record["page_number"]
    content = record["content"]

    header_parts = [
        f"Document: {doc_name}",
        f"Category: {category}",
        f"Page: {page_number}",
    ]
    if clean_heading:
        header_parts.append(f"Section: {clean_heading}")
    header_line = " | ".join(header_parts)

    if record.get("content_type") == "table":
        table_body = _strip_table_context_line(content)
        return f"{header_line}\n\n{table_body}"

    return f"{header_line}\n\n{content}"


def prepare_chunk_for_embedding(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``record`` enriched with pre-embedding metadata & text."""
    prepared = dict(record)

    lang_input = (
        _strip_table_context_line(record["content"])
        if record.get("content_type") == "table"
        else (record.get("content") or "")
    )
    language, confidence = detect_language(lang_input)
    clean_heading = clean_section_heading_for_embedding(record.get("section_heading"))
    content_role = classify_content_role(record)
    embedding_text = build_embedding_text(record, clean_heading)

    prepared["language"] = language
    prepared["language_confidence"] = confidence
    prepared["content_role"] = content_role
    prepared["clean_section_heading"] = clean_heading
    prepared["embedding_text"] = embedding_text
    return prepared
