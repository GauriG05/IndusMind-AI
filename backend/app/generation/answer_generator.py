
"""Generate grounded answers using local or hosted LLM providers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from backend.app.config import get_settings
from backend.app.config import get_logger


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_METADATA_FILE = (
    ROOT / "data" / "processed" / "embeddings" / "chunk_metadata.jsonl"
)

_FOOTNOTE_DEF_RE = re.compile(r"^footnote\s+(\d+\))\s*:", re.IGNORECASE)
_BROKEN_PDF_WORD_MAP: dict[str, str] = {
    "C heck": "Check",
    "C lean": "Clean",
    "A lter": "Alter",
    "F ix": "Fix",
    "F ully": "Fully",
    "V erify": "Verify",
    "R eplace": "Replace",
    "R emove": "Remove",
    "R educe": "Reduce",
    "R e-align": "Re-align",
    "R e-adjust": "Re-adjust",
    "R e-tighten": "Re-tighten",
    "R e-balance": "Re-balance",
    "R e-calculate": "Re-calculate",
    "anti- vibration": "anti-vibration",
}


settings = get_settings()
logger = get_logger(__name__)


SYSTEM_PROMPT = """
You are IndusMind AI, an industrial technical documentation assistant.

Your job is to answer questions strictly using the supplied industrial manual context.

STRICT GROUNDING, TABLE, AND CITATION RULES:

1. Use ONLY information explicitly stated in the supplied retrieved context.
2. Never invent technical facts, values, specifications, procedures, contact details, document names, page numbers, or source IDs.
3. Cite every factual claim using the exact source ID (such as [S1], [S2], [S3]) that directly supports that specific claim.
4. When multiple sources support the same claim, cite all supporting source IDs beside that claim (for example, [S1][S3]).
5. Never use [S1] as a generic or catch-all citation for the entire answer.
6. Never cite a source for a claim that the source does not actually support. Check the content under each [Sx] block before citing it.
7. Clearly distinguish causes, symptoms, warning/cut-out values, recommendations, and remedies. Never confuse possible causes with confirmed causes, never present warning thresholds or remedies as causes, and never list a fault or phenomenon as a cause of itself. If a manual only lists the asked phenomenon as a cause of another symptom (for example, noise or vibration), state that explicitly and preserve all listed remedies across every relevant retrieved source.
8. TABLE COLUMN ALIGNMENT: When reading a multi-column matrix or fault table, treat a row as applying to a column ONLY when that exact column cell is marked (for example, ✘ or ✓) and NOT when it is unmarked (- or blank). If an EXPLICIT ROW-TO-COLUMN MAPPING is provided below a table, follow it strictly. Never assume every row applies to every fault category. If single-letter column codes (like A–M) appear without a legend defining them in the context, state explicitly that the column legend is missing rather than guessing.
9. SPECIFIC-VALUE AND CONTACT GROUNDING: Never treat a nearby phone number, email, address, price, specification, model number, or maintenance interval as the answer unless the retrieved context explicitly associates that exact value with the exact requested purpose (for example, a regional sales or branch office phone number is NOT a warranty claim phone number unless explicitly labeled as one).
10. ABSTENTION WITHOUT CITATIONS: If the supplied context does not contain the requested information, state clearly that the information is not available in the retrieved manuals. Do NOT attach any source citations (such as [S1], [S2], [S3]) to statements saying information is missing or unavailable.
11. Do not add unsupported explanations, examples, or technical background from general knowledge.
12. Preserve the exact technical terminology, units, and numeric values used in the industrial manuals.

Return a clear, well-structured answer with claim-level citations directly beside each supported factual statement (and NO citations on statements of absence).
"""


_CITATION_GROUP_RE = re.compile(
    r"\[(S\d+(?:\s*(?:,|;|/|and)\s*S\d+)*)\]"
)
_SOURCE_BLOCK_RE = re.compile(
    r"^\[(S\d+)\]\s*\nDocument:.*?\nPage:.*?\nContent:\n(.*?)(?=\n\n\[S\d+\]\s*\n|\Z)",
    re.MULTILINE | re.DOTALL,
)
_ABSTENTION_RE = re.compile(
    r"\b(?:"
    r"not\s+(?:available|provided|specified|stated|mentioned|found|included)\s+in\s+(?:the\s+)?(?:retrieved|supplied|provided|given|available)"
    r"|does\s+not\s+(?:contain|specify|provide|mention|state|include)"
    r"|do\s+not\s+(?:contain|specify|provide|mention|state|include)"
    r"|context\s+is\s+insufficient"
    r"|insufficient\s+(?:context|information)"
    r"|no\s+(?:information|details?|data)\s+(?:is\s+)?(?:available|provided|specified|found)\s+in"
    r"|missing\s+from\s+(?:the\s+)?(?:retrieved|supplied|provided|given)\s+(?:context|manuals?)"
    r")\b",
    re.IGNORECASE,
)
_LEGEND_LINE_RE = re.compile(r"^Legend:\s*(.+)$", re.IGNORECASE)
_LEGEND_PAIR_RE = re.compile(r"^([A-Za-z0-9]{1,4})\s*=\s*(.+)$")
_MARK_SYMBOLS = frozenset({"✘", "✗", "×", "✓", "✔"})
_BLANK_MARK_SYMBOLS = frozenset({"-", "—", "–", ""})
_MD_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "for", "from", "has", "have", "in", "into", "is", "it", "its",
    "may", "might", "not", "of", "on", "or", "other", "such", "than",
    "that", "the", "their", "then", "these", "this", "to", "too",
    "under", "was", "were", "when", "where", "which", "while", "with",
}
_FAULT_MATCH_STOPWORDS = _STOPWORDS | {
    "cause", "causes", "common", "does", "during", "what", "why", "how",
    "industrial", "manual", "list", "explain", "problem", "problems",
    "issue", "issues", "fault", "faults", "pump", "motor", "equipment",
    "recommended", "value", "values",
}
_FAULT_ROW_GENERIC_TERMS = _FAULT_MATCH_STOPWORDS | {
    "possible", "prevent", "preventing", "prevention", "remedy", "remedies",
    "symptom", "symptoms", "centrifugal", "operation", "operating", "check",
    "high", "low", "excessive", "insufficient", "normal", "incorrect", "wrong",
    "unit", "system", "increase", "decrease", "reduce", "damage", "risk",
    "related", "associated", "affected",
}
_EXCLUDED_ROW_LEAK_OVERLAP = 0.60
_EXCLUDED_ROW_MIN_SHARED_TERMS = 2
_NUMBERED_FAULT_HEADER_RE = re.compile(r"^\d+\.$")
_SUB_ENTRY_MARKER_RE = re.compile(r"^[a-z]\)$")
_CAUSE_COL_HINT_RE = re.compile(r"\b(?:cause|causes|fault|symptom|description)\b", re.IGNORECASE)
_MISATTRIBUTION_MIN_BEST_OVERLAP = 0.40
_MISATTRIBUTION_MAX_CITED_OVERLAP = 0.30
_MISATTRIBUTION_GAP = 0.35

# Canonical abstention text and calibrated evidence-sufficiency defaults.
ABSTENTION_TEXT = "Not available in the retrieved manuals."
# Calibrated against all 10 retrieval_ground_truth.json queries (0.2967-0.3902),
# 14 industrial paraphrases (0.1742-0.3917), and 7 out-of-domain queries
# (0.4805-0.7770) using Qwen3-Embedding-0.6B cosine distance (lower = closer).
MAX_SEMANTIC_DISTANCE_THRESHOLD = 0.46
# Lexical heuristic ceiling below which a cited/uncited claim is treated as
# unsupported by the retrieved context (NOT factual entailment verification).
UNSUPPORTED_CLAIM_MAX_OVERLAP = 0.10
_CONTACT_QUERY_RE = re.compile(
    r"\b(?:phone|telephone|tel|fax|telefax|email|e-mail|address|office|"
    r"branch|branches|contact|headquarters|hq|website|location|dealer|distributor)\b",
    re.IGNORECASE,
)
_CONTACT_LINE_RE = re.compile(
    r"^\s*(?:tel(?:ephone|efax)?|phone|fax|e-?mail)\s*\.?\s*:",
    re.IGNORECASE | re.MULTILINE,
)
_EVIDENCE_QUESTION_STOPWORDS = _STOPWORDS | {
    "what", "why", "how", "when", "where", "who", "whom", "whose", "which",
    "cause", "causes", "possible", "common", "recommended", "recommendation",
    "recommendations", "explain", "describe", "list", "tell", "give", "show",
    "manual", "manuals", "industrial", "equipment", "problem", "problems",
    "issue", "issues", "fault", "faults", "practice", "practices", "value",
    "values", "interval", "help", "make", "get", "does", "do", "did", "would",
    "should", "will", "much", "many", "often", "usually", "generally", "mean",
    "meaning", "definition", "difference", "between", "about", "during",
    "before", "after", "over", "above", "below",
}


class AnswerGenerationError(Exception):
    """Raised when answer generation fails."""


def _split_markdown_row(line: str) -> list[str]:
    """Split a Markdown table row into trimmed cells, preserving escaped pipes."""
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[1:-1]
    else:
        stripped = stripped[1:]

    cells = re.split(r"(?<!\\)\|", stripped)
    return [cell.replace("\\|", "|").strip() for cell in cells]


def _is_markdown_separator(line: str) -> bool:
    """Return True if line is a Markdown table separator row like | --- | --- |."""
    cells = _split_markdown_row(line)
    return bool(cells) and all(_MD_SEPARATOR_CELL_RE.match(c) for c in cells)


def _format_matrix_table_rows(
    headers: list[str],
    rows: list[list[str]],
) -> list[str]:
    """Expand mark-matrix Markdown tables into explicit column-to-row lines.

    Only applies when a table has >= 4 columns, at least 2 mark columns
    (cells containing ✘/✓/✗/× or -/blank), and at least one marked cell.
    This prevents small LLMs from miscounting pipe-delimited columns.
    """
    col_count = len(headers)
    if col_count < 4 or not rows:
        return []

    mark_col_indices: list[int] = []
    has_any_mark = False

    for col_idx in range(col_count):
        col_values = [
            row[col_idx] if col_idx < len(row) else ""
            for row in rows
        ]
        if all(val in (_MARK_SYMBOLS | _BLANK_MARK_SYMBOLS) for val in col_values):
            mark_col_indices.append(col_idx)
            if any(val in _MARK_SYMBOLS for val in col_values):
                has_any_mark = True

    if len(mark_col_indices) < 2 or not has_any_mark:
        return []

    mark_col_set = set(mark_col_indices)
    lines: list[str] = []

    for row_num, row in enumerate(rows, start=1):
        marked: list[str] = []
        unmarked: list[str] = []
        details: list[str] = []

        for col_idx, header in enumerate(headers):
            value = row[col_idx] if col_idx < len(row) else ""
            if col_idx in mark_col_set:
                if value in _MARK_SYMBOLS:
                    marked.append(header)
                else:
                    unmarked.append(header)
            elif value:
                details.append(f"{header}: {value}")

        parts = [
            f"Marked columns: {', '.join(marked) if marked else 'none'}",
            f"Unmarked columns: {', '.join(unmarked) if unmarked else 'none'}",
        ]
        parts.extend(details)
        lines.append(f"- Row {row_num}: " + " | ".join(parts))

    return lines


def annotate_table_columns(context: str) -> str:
    """Append explicit row-to-column mappings beneath matrix Markdown tables.

    Preserves the original context text verbatim and never mutates stored data.
    """
    if not context or "|" not in context:
        return context

    lines = context.splitlines()
    output: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]

        if (
            index + 1 < len(lines)
            and line.strip().startswith("|")
            and _is_markdown_separator(lines[index + 1])
        ):
            headers = _split_markdown_row(line)
            output.append(line)
            output.append(lines[index + 1])
            index += 2

            data_rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                output.append(lines[index])
                row_cells = _split_markdown_row(lines[index])
                if len(row_cells) < len(headers):
                    row_cells.extend([""] * (len(headers) - len(row_cells)))
                data_rows.append(row_cells[:len(headers)])
                index += 1

            mapped_lines = _format_matrix_table_rows(headers, data_rows)
            if mapped_lines:
                output.append("")
                output.append(
                    "EXPLICIT ROW-TO-COLUMN MAPPING (exact column alignment; "
                    "only listed Marked columns apply to each row):"
                )
                output.extend(mapped_lines)
            continue

        output.append(line)
        index += 1

    result = "\n".join(output)
    if context.endswith("\n"):
        result += "\n"
    return result


def _normalize_match_token(token: str) -> str:
    """Lightly normalize simple English plural suffixes for legend matching."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and token[-3] in ("s", "x", "z"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _legend_tokens(text: str) -> set[str]:
    """Tokenize text for fault-code legend matching."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return {
        _normalize_match_token(tok)
        for tok in raw
        if len(tok) > 2 and tok not in _FAULT_MATCH_STOPWORDS
    }


def _parse_legend_line(block_text: str) -> dict[str, str]:
    """Parse 'Legend: A=Desc; B=Desc; ...' into {code: description}."""
    for raw_line in block_text.splitlines():
        match = _LEGEND_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        legend: dict[str, str] = {}
        for entry in match.group(1).split(";"):
            entry = entry.strip().rstrip(".")
            pair = _LEGEND_PAIR_RE.match(entry)
            if pair:
                legend[pair.group(1).strip()] = pair.group(2).strip()
        if len(legend) >= 2:
            return legend
    return {}


def _detect_mark_columns(
    headers: list[str],
    rows: list[list[str]],
) -> list[int]:
    """Return indices of columns whose cells are strictly mark/blank symbols."""
    col_count = len(headers)
    if col_count < 3 or not rows:
        return []

    mark_indices: list[int] = []
    has_any_mark = False
    for col_idx in range(col_count):
        values = [row[col_idx] for row in rows]
        if all(val in (_MARK_SYMBOLS | _BLANK_MARK_SYMBOLS) for val in values):
            mark_indices.append(col_idx)
            if any(val in _MARK_SYMBOLS for val in values):
                has_any_mark = True

    if len(mark_indices) < 2 or not has_any_mark:
        return []
    return mark_indices


def _match_question_to_legend_columns(
    question: str,
    legend: dict[str, str],
    candidate_codes: list[str],
) -> list[str]:
    """Resolve requested fault column code(s) from question and table legend.

    Uses inverse-frequency token weighting across legend descriptions so generic
    shared terms never trigger false matches. Returns [] when ambiguous.
    """
    q_tokens = _legend_tokens(question)
    if not q_tokens:
        return []

    code_tokens: dict[str, set[str]] = {}
    doc_freq: dict[str, int] = {}

    for code in candidate_codes:
        desc = legend.get(code)
        if not desc:
            continue
        toks = _legend_tokens(desc)
        if not toks:
            continue
        code_tokens[code] = toks
        for tok in toks:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    if not code_tokens:
        return []

    scored: list[tuple[float, str, set[str]]] = []
    for code, toks in code_tokens.items():
        matched = q_tokens & toks
        if not matched:
            continue
        score = sum(1.0 / doc_freq[tok] for tok in matched)
        unique_hits = {tok for tok in matched if doc_freq[tok] == 1}
        scored.append((score, code, unique_hits))

    if not scored:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_code, top_unique = scored[0]

    # Require strong evidence (at least one unique term or equivalent IDF weight).
    if top_score < 1.0:
        return []

    # Reject ambiguous ties unless distinct unique terms justify multi-column filtering.
    selected: list[str] = [top_code]
    for score, code, unique_hits in scored[1:]:
        if score >= 1.0 and unique_hits and not (unique_hits <= top_unique):
            selected.append(code)
        elif abs(score - top_score) < 1e-6 and not unique_hits:
            return []

    # Preserve table header order for deterministic output.
    selected_set = set(selected)
    return [code for code in candidate_codes if code in selected_set]


def _row_filter_tokens(text: str) -> set[str]:
    """Extract normalized discriminating tokens for row-level fault filtering."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return {
        _normalize_match_token(tok)
        for tok in raw
        if len(tok) > 2 and tok not in _FAULT_ROW_GENERIC_TERMS
    }


def _filter_fault_matrix_rows_by_query(
    question: str,
    source_id: str,
    block_lines: list[str],
    table_start: int,
    table_end: int,
    headers: list[str],
    parsed_rows: list[list[str]],
    mark_indices: list[int],
    legend: dict[str, str],
) -> tuple[list[str], dict[str, Any]] | None:
    """Filter a fault-matrix block to rows matching a specific query term.

    Only invoked when legend-column matching found no confident column match.
    Preserves the LLM path (sets applied=False, row_filtered=True) so other
    retrieved sources remain eligible for synthesis while unrelated rows and
    unrelated legend entries are removed from the prompt view.
    """
    q_terms = _row_filter_tokens(question)
    if not q_terms or len(parsed_rows) < 2:
        return None

    mark_index_set = set(mark_indices)
    non_mark_indices = [i for i in range(len(headers)) if i not in mark_index_set]
    cause_indices = [i for i in non_mark_indices if _CAUSE_COL_HINT_RE.search(headers[i])]
    search_indices = cause_indices if cause_indices else non_mark_indices
    if not search_indices:
        return None

    row_term_sets: list[set[str]] = []
    term_row_freq: dict[str, int] = {}
    for row in parsed_rows:
        row_text = " ".join(row[i] for i in search_indices if row[i])
        terms = _row_filter_tokens(row_text)
        row_term_sets.append(terms)
        for tok in terms:
            term_row_freq[tok] = term_row_freq.get(tok, 0) + 1

    discriminating_terms = {
        tok
        for tok in q_terms
        if 0 < term_row_freq.get(tok, 0) < len(parsed_rows)
    }
    if not discriminating_terms:
        return None

    matched_indices = [
        idx
        for idx, terms in enumerate(row_term_sets)
        if terms & discriminating_terms
    ]
    if not matched_indices or len(matched_indices) == len(parsed_rows):
        return None

    matched_index_set = set(matched_indices)
    included_lines: list[str] = []
    excluded_rows: list[dict[str, Any]] = []
    row_filtered_entries: list[dict[str, Any]] = []
    used_marked_codes: list[str] = []
    selected_text_parts: list[str] = []

    for row_idx, row in enumerate(parsed_rows):
        row_num = row_idx + 1
        cause_text = " ".join(row[i] for i in search_indices if row[i]).strip()
        if row_idx in matched_index_set:
            marked_cols = [headers[i] for i in mark_indices if row[i] in _MARK_SYMBOLS]
            for code in marked_cols:
                if code not in used_marked_codes:
                    used_marked_codes.append(code)
            marked_labels = [
                f"{code} ({legend[code]})" if code in legend else code
                for code in marked_cols
            ]
            fields = {
                headers[i]: row[i]
                for i in non_mark_indices
                if row[i]
            }
            detail_parts = [f"{header}: {value}" for header, value in fields.items()]
            selected_text_parts.extend(f"{h} {v}" for h, v in fields.items())
            col_note = (
                f"Listed under column(s): {', '.join(marked_labels)}"
                if marked_labels
                else "No marked columns"
            )
            included_lines.append(
                f"- [{source_id}] Row {row_num} ({col_note}) | " + " | ".join(detail_parts)
            )
            remedy_list: list[str] = []
            for header, value in fields.items():
                if "remedy" in header.lower():
                    cleaned_val = _clean_display_text(value)
                    parts = [p.strip() for p in re.split(r"[▪•]\s*", cleaned_val) if p.strip()]
                    remedy_list.extend(parts)
            row_filtered_entries.append({
                "kind": "matrix",
                "source_id": source_id,
                "row_number": row_num,
                "marked_labels": marked_labels,
                "cause_text": _clean_display_text(cause_text),
                "remedies": remedy_list,
            })
        else:
            row_overlap_terms = _tokenize_for_overlap(cause_text)
            excluded_rows.append({
                "source_id": source_id,
                "row_number": row_num,
                "cause_text": cause_text,
                "terms": sorted(row_overlap_terms),
            })

    selected_text = " ".join(selected_text_parts)
    matched_footnotes = [
        ln.strip()
        for ln in block_lines
        if _FOOTNOTE_DEF_RE.match(ln.strip())
        and _FOOTNOTE_DEF_RE.match(ln.strip()).group(1) in selected_text
    ]
    # Remove full unrelated Legend line(s) so excluded fault labels (e.g. shaft seal)
    # do not leak into the prompt context alongside the filtered row(s).
    prefix_lines = [
        ln for ln in block_lines[:table_start]
        if not _LEGEND_LINE_RE.match(ln.strip())
        and (
            not _FOOTNOTE_DEF_RE.match(ln.strip())
            or _FOOTNOTE_DEF_RE.match(ln.strip()).group(1) in selected_text
        )
    ]
    suffix_lines = [
        ln for ln in block_lines[table_end:]
        if not _FOOTNOTE_DEF_RE.match(ln.strip())
        or _FOOTNOTE_DEF_RE.match(ln.strip()).group(1) in selected_text
    ]

    matched_term_list = sorted(discriminating_terms)
    header_line = (
        f"QUERY-FILTERED FAULT-TABLE ROWS (matching term(s): {', '.join(matched_term_list)}; "
        f"excluded {len(excluded_rows)} unrelated row(s)):"
    )
    updated_block = (
        prefix_lines
        + [header_line]
        + included_lines
        + suffix_lines
    )
    info: dict[str, Any] = {
        "source_id": source_id,
        "applied": False,
        "row_filtered": True,
        "matched_columns": [],
        "matched_legend": {c: legend[c] for c in used_marked_codes if c in legend},
        "rows_included": len(included_lines),
        "rows_excluded": len(excluded_rows),
        "selected_rows": [],
        "row_filtered_entries": row_filtered_entries,
        "excluded_row_entries": excluded_rows,
        "matched_row_terms": matched_term_list,
        "footnotes": matched_footnotes,
        "footnote_sources": {fn: source_id for fn in matched_footnotes},
        "reason": "row_filtered",
    }
    return updated_block, info


def _filter_numbered_fault_block(
    question: str,
    source_id: str,
    block_lines: list[str],
) -> tuple[list[str], dict[str, Any]] | None:
    """Filter plain-text numbered troubleshooting lists (e.g., Fault / a) / b)) by query term.

    Returns None whenever the block does not cleanly match a numbered
    troubleshooting structure or when query terms do not select a strict subset.
    """
    q_terms = _row_filter_tokens(question)
    if not q_terms:
        return None

    # Locate the content section inside an [Sx] block.
    content_idx = 0
    for idx, ln in enumerate(block_lines):
        if ln.strip().lower() == "content:":
            content_idx = idx + 1
            break

    body_lines = block_lines[content_idx:]
    sub_marker_count = sum(1 for ln in body_lines if _SUB_ENTRY_MARKER_RE.match(ln.strip()))
    fault_marker_count = sum(1 for ln in body_lines if _NUMBERED_FAULT_HEADER_RE.match(ln.strip()))
    has_fcr_header = (
        any(ln.strip().lower() == "fault" for ln in body_lines)
        and any(ln.strip().lower() == "cause" for ln in body_lines)
        and any(ln.strip().lower() == "remedy" for ln in body_lines)
    )
    if sub_marker_count < 2 or (fault_marker_count < 2 and not has_fcr_header):
        return None

    # Parse numbered fault headers and lettered sub-entries.
    entries: list[dict[str, Any]] = []
    current_fault_num: str | None = None
    current_fault_title_lines: list[str] = []
    current_entry: dict[str, Any] | None = None
    in_fault_title = False

    def _flush_entry() -> None:
        nonlocal current_entry
        if current_entry is not None:
            entries.append(current_entry)
            current_entry = None

    for raw_ln in body_lines:
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if stripped.lower() in {"fault", "cause", "remedy"}:
            _flush_entry()
            in_fault_title = False
            continue
        if _NUMBERED_FAULT_HEADER_RE.match(stripped):
            _flush_entry()
            current_fault_num = stripped
            current_fault_title_lines = []
            in_fault_title = True
            continue
        if _SUB_ENTRY_MARKER_RE.match(stripped):
            _flush_entry()
            in_fault_title = False
            current_entry = {
                "fault_num": current_fault_num,
                "fault_title": " ".join(current_fault_title_lines).strip(),
                "marker": stripped,
                "lines": [],
            }
            continue
        if in_fault_title:
            current_fault_title_lines.append(stripped)
        elif current_entry is not None:
            current_entry["lines"].append(stripped)

    _flush_entry()

    if len(entries) < 2:
        return None

    entry_term_sets: list[set[str]] = []
    term_freq: dict[str, int] = {}
    for entry in entries:
        text = " ".join(entry["lines"])
        terms = _row_filter_tokens(text)
        entry_term_sets.append(terms)
        for tok in terms:
            term_freq[tok] = term_freq.get(tok, 0) + 1

    discriminating_terms = {
        tok for tok in q_terms if 0 < term_freq.get(tok, 0) < len(entries)
    }
    if not discriminating_terms:
        return None

    matched_indices = [
        idx for idx, terms in enumerate(entry_term_sets) if terms & discriminating_terms
    ]
    if not matched_indices or len(matched_indices) == len(entries):
        return None

    matched_set = set(matched_indices)
    included_lines: list[str] = []
    excluded_rows: list[dict[str, Any]] = []
    row_filtered_entries: list[dict[str, Any]] = []
    remedy_lead_re = re.compile(
        r"^(?:check|clean|repair|replace|adjust|change|increase|decrease|reduce|"
        r"correct|install|verify|remove|re-align|re-adjust|see)\b",
        re.IGNORECASE,
    )

    for idx, entry in enumerate(entries):
        entry_text = " ".join(entry["lines"]).strip()
        if idx in matched_set:
            if entry["fault_num"] and entry["fault_title"]:
                label = f"Fault {entry['fault_num']} {entry['fault_title']} {entry['marker']}"
            elif entry["fault_num"]:
                label = f"Fault {entry['fault_num']} {entry['marker']}"
            else:
                label = entry["marker"]
            included_lines.append(f"- [{source_id}] {label} {entry_text}")

            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", entry_text) if s.strip()]
            cause_parts: list[str] = []
            remedy_parts: list[str] = []
            for sent in sentences:
                if cause_parts and remedy_lead_re.match(sent):
                    remedy_parts.append(sent)
                elif remedy_parts:
                    remedy_parts.append(sent)
                else:
                    cause_parts.append(sent)
            row_filtered_entries.append({
                "kind": "numbered",
                "source_id": source_id,
                "fault_num": entry["fault_num"],
                "fault_title": entry["fault_title"].rstrip("."),
                "marker": entry["marker"],
                "cause_text": _clean_display_text(" ".join(cause_parts).strip()),
                "remedies": [_clean_display_text(r) for r in remedy_parts],
            })
        else:
            leak_text = f"{entry['fault_title']} {entry_text}".strip()
            excluded_rows.append({
                "source_id": source_id,
                "row_number": idx + 1,
                "cause_text": leak_text,
                "terms": sorted(_tokenize_for_overlap(leak_text)),
            })

    matched_term_list = sorted(discriminating_terms)
    header_line = (
        f"QUERY-FILTERED TROUBLESHOOTING ENTRIES (matching term(s): {', '.join(matched_term_list)}; "
        f"excluded {len(excluded_rows)} unrelated entry/entries):"
    )
    updated_block = block_lines[:content_idx] + [header_line] + included_lines
    info: dict[str, Any] = {
        "source_id": source_id,
        "applied": False,
        "row_filtered": True,
        "matched_columns": [],
        "matched_legend": {},
        "rows_included": len(included_lines),
        "rows_excluded": len(excluded_rows),
        "selected_rows": [],
        "row_filtered_entries": row_filtered_entries,
        "excluded_row_entries": excluded_rows,
        "matched_row_terms": matched_term_list,
        "footnotes": [],
        "reason": "numbered_list_row_filtered",
    }
    return updated_block, info


def _filter_fault_matrix_block(
    question: str,
    source_id: str,
    block_lines: list[str],
) -> tuple[list[str], dict[str, Any]]:
    """Deterministically filter one [Sx] block if it holds a confident fault matrix.

    Falls back cleanly to unmodified block lines if legend is missing, table
    rows are malformed, or the question does not confidently map to a column
    or discriminating row term.
    """
    info: dict[str, Any] = {
        "source_id": source_id,
        "applied": False,
        "row_filtered": False,
        "matched_columns": [],
        "matched_legend": {},
        "rows_included": 0,
        "rows_excluded": 0,
        "selected_rows": [],
        "excluded_row_entries": [],
        "matched_row_terms": [],
        "footnotes": [],
        "reason": None,
    }

    block_text = "\n".join(block_lines)
    legend = _parse_legend_line(block_text)
    if not legend:
        numbered_result = _filter_numbered_fault_block(question, source_id, block_lines)
        if numbered_result is not None:
            return numbered_result
        info["reason"] = "no_legend"
        return block_lines, info

    # Locate the first Markdown table inside this block.
    table_start = None
    for idx in range(len(block_lines) - 1):
        if (
            block_lines[idx].strip().startswith("|")
            and _is_markdown_separator(block_lines[idx + 1])
        ):
            table_start = idx
            break

    if table_start is None:
        info["reason"] = "no_markdown_table"
        return block_lines, info

    headers = _split_markdown_row(block_lines[table_start])
    col_count = len(headers)
    if col_count < 3:
        info["reason"] = "too_few_columns"
        return block_lines, info

    table_end = table_start + 2
    parsed_rows: list[list[str]] = []
    while table_end < len(block_lines) and block_lines[table_end].strip().startswith("|"):
        cells = _split_markdown_row(block_lines[table_end])
        # Refuse partial/malformed rows rather than risking wrong column alignment.
        if len(cells) != col_count:
            info["reason"] = "malformed_row_width"
            return block_lines, info
        parsed_rows.append(cells)
        table_end += 1

    if not parsed_rows:
        info["reason"] = "empty_table"
        return block_lines, info

    mark_indices = _detect_mark_columns(headers, parsed_rows)
    if not mark_indices:
        info["reason"] = "not_a_mark_matrix"
        return block_lines, info

    mark_index_set = set(mark_indices)
    candidate_codes = [headers[i] for i in mark_indices]
    matched_codes = _match_question_to_legend_columns(
        question=question,
        legend=legend,
        candidate_codes=candidate_codes,
    )
    if not matched_codes:
        row_result = _filter_fault_matrix_rows_by_query(
            question=question,
            source_id=source_id,
            block_lines=block_lines,
            table_start=table_start,
            table_end=table_end,
            headers=headers,
            parsed_rows=parsed_rows,
            mark_indices=mark_indices,
            legend=legend,
        )
        if row_result is not None:
            return row_result
        info["reason"] = "no_confident_column_match"
        return block_lines, info

    target_indices = [i for i, h in enumerate(headers) if h in matched_codes]
    included_lines: list[str] = []
    selected_rows: list[dict[str, Any]] = []
    excluded_count = 0

    for row_num, row in enumerate(parsed_rows, start=1):
        marked_targets = [headers[i] for i in target_indices if row[i] in _MARK_SYMBOLS]
        if not marked_targets:
            excluded_count += 1
            continue

        other_marked = [
            headers[i]
            for i in mark_indices
            if i not in target_indices and row[i] in _MARK_SYMBOLS
        ]
        fields = {
            headers[i]: row[i]
            for i in range(col_count)
            if i not in mark_index_set and row[i]
        }
        detail_parts = [f"{header}: {value}" for header, value in fields.items()]
        also_text = (
            f"; also marked in: {', '.join(other_marked)}"
            if other_marked
            else ""
        )
        included_lines.append(
            f"- [{source_id}] Row {row_num} "
            f"(Marked in requested column(s): {', '.join(marked_targets)}{also_text}) | "
            + " | ".join(detail_parts)
        )
        selected_rows.append({
            "source_id": source_id,
            "row_number": row_num,
            "marked_columns": marked_targets,
            "other_marked_columns": other_marked,
            "fields": fields,
        })

    selected_text = " ".join(
        f"{header} {value}"
        for row in selected_rows
        for header, value in row["fields"].items()
    )
    # Keep only footnotes whose marker (e.g., "14)") is referenced by a selected row.
    footnotes: list[str] = []
    for ln in block_lines:
        stripped = ln.strip()
        fn_match = _FOOTNOTE_DEF_RE.match(stripped)
        if fn_match and fn_match.group(1) in selected_text:
            footnotes.append(stripped)

    matched_legend = {code: legend[code] for code in matched_codes}
    matched_desc = "; ".join(f"{code}={legend[code]}" for code in matched_codes)
    replacement_lines = [
        f"DETERMINISTICALLY FILTERED FAULT-TABLE ROWS ({matched_desc}):"
    ]
    if included_lines:
        replacement_lines.extend(included_lines)
    else:
        replacement_lines.append(
            f"- No rows in this table chunk are marked in requested column(s): {', '.join(matched_codes)}."
        )
    replacement_lines.append(
        f"(Excluded {excluded_count} row(s) not marked in requested column(s): {', '.join(matched_codes)}.)"
    )

    updated_block = (
        block_lines[:table_start]
        + replacement_lines
        + block_lines[table_end:]
    )
    info.update({
        "applied": True,
        "matched_columns": matched_codes,
        "matched_legend": matched_legend,
        "rows_included": len(included_lines),
        "rows_excluded": excluded_count,
        "selected_rows": selected_rows,
        "footnotes": footnotes,
        "reason": "filtered",
    })
    return updated_block, info


def filter_fault_tables_for_query(
    question: str,
    context: str,
) -> tuple[str, dict[str, Any]]:
    """Apply deterministic fault-matrix filtering to each eligible [Sx] block.

    Never mutates original stored data. Falls back to the original block (with
    standard matrix annotation) whenever a block cannot be filtered confidently.
    """
    summary: dict[str, Any] = {
        "applied": False,
        "row_filtered": False,
        "matched_columns": [],
        "matched_legend": {},
        "rows_included": 0,
        "rows_excluded": 0,
        "selected_rows": [],
        "row_filtered_entries": [],
        "excluded_row_entries": [],
        "matched_row_terms": [],
        "footnotes": [],
        "footnote_sources": {},
        "source_ids_filtered": [],
        "source_ids_row_filtered": [],
        "fallback_blocks": [],
        "blocks": [],
    }
    if not context:
        return context, summary

    # Split context into [Sx] blocks while keeping exact separators.
    parts = re.split(r"(?m)(?=^\[S\d+\]\s*$)", context)
    rebuilt_parts: list[str] = []
    seen_footnotes: set[str] = set()

    for part in parts:
        if not part:
            continue
        header_match = re.match(r"^\[(S\d+)\]\s*$", part.splitlines()[0].strip())
        if not header_match:
            rebuilt_parts.append(part)
            continue

        source_id = header_match.group(1)
        trailing_newlines = len(part) - len(part.rstrip("\n"))
        lines = part.rstrip("\n").splitlines()
        new_lines, block_info = _filter_fault_matrix_block(question, source_id, lines)
        summary["blocks"].append(block_info)

        if block_info["applied"]:
            summary["applied"] = True
            summary["source_ids_filtered"].append(source_id)
            summary["rows_included"] += block_info["rows_included"]
            summary["rows_excluded"] += block_info["rows_excluded"]
            summary["selected_rows"].extend(block_info["selected_rows"])
            for code in block_info["matched_columns"]:
                if code not in summary["matched_columns"]:
                    summary["matched_columns"].append(code)
            summary["matched_legend"].update(block_info["matched_legend"])
            for fn_line in block_info["footnotes"]:
                if fn_line not in seen_footnotes:
                    seen_footnotes.add(fn_line)
                    summary["footnotes"].append(fn_line)
            rebuilt_parts.append("\n".join(new_lines) + ("\n" * trailing_newlines))
        elif block_info.get("row_filtered"):
            summary["row_filtered"] = True
            summary["source_ids_row_filtered"].append(source_id)
            summary["row_filtered_entries"].extend(block_info.get("row_filtered_entries", []))
            summary["excluded_row_entries"].extend(block_info.get("excluded_row_entries", []))
            for fn_line in block_info.get("footnotes", []):
                if fn_line not in seen_footnotes:
                    seen_footnotes.add(fn_line)
                    summary["footnotes"].append(fn_line)
            summary["footnote_sources"].update(block_info.get("footnote_sources", {}))
            for tok in block_info.get("matched_row_terms", []):
                if tok not in summary["matched_row_terms"]:
                    summary["matched_row_terms"].append(tok)
            rebuilt_parts.append("\n".join(new_lines) + ("\n" * trailing_newlines))
        else:
            summary["fallback_blocks"].append(source_id)
            rebuilt_parts.append(
                annotate_table_columns(part.rstrip("\n")) + ("\n" * trailing_newlines)
            )

    return "".join(rebuilt_parts), summary


def _clean_display_text(text: str) -> str:
    """Repair known PDF drop-cap spacing artifacts for display only.

    Uses an explicit allowlist so normal phrases like 'A pump' are never joined.
    """
    cleaned = text
    for broken, fixed in _BROKEN_PDF_WORD_MAP.items():
        if broken in cleaned:
            cleaned = cleaned.replace(broken, fixed)
    return cleaned


def _collect_matched_table_legends(
    context: str,
    filtered_source_ids: set[str],
    sources: list[dict[str, Any]],
) -> set[tuple[str, str]]:
    """Return {(document_id, raw_legend_line)} pairs for filtered fault-table blocks."""
    source_lookup = {
        s["source_id"]: s
        for s in sources
        if isinstance(s, dict) and isinstance(s.get("source_id"), str)
    }
    pairs: set[tuple[str, str]] = set()
    parts = re.split(r"(?m)(?=^\[S\d+\]\s*$)", context)
    for part in parts:
        if not part.strip():
            continue
        lines = part.splitlines()
        m = re.match(r"^\[(S\d+)\]\s*$", lines[0].strip())
        if not m or m.group(1) not in filtered_source_ids:
            continue
        doc_id = source_lookup.get(m.group(1), {}).get("document_id")
        if not doc_id:
            continue
        for ln in lines:
            if ln.strip().lower().startswith("legend:"):
                pairs.add((doc_id, ln.strip()))
                break
    return pairs


def expand_fault_table_siblings(
    question: str,
    context: str,
    sources: list[dict[str, Any]],
    initial_filter: dict[str, Any],
    metadata_file: Path = DEFAULT_METADATA_FILE,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Include sibling table chunks sharing the same document and exact legend.

    Performs a read-only lookup against chunk_metadata.jsonl without modifying
    stored datasets or mutating the caller's source dicts.
    """
    if (
        not initial_filter.get("applied")
        or not metadata_file.exists()
    ):
        return context, sources, initial_filter

    matched_pairs = _collect_matched_table_legends(
        context=context,
        filtered_source_ids=set(initial_filter.get("source_ids_filtered", [])),
        sources=sources,
    )
    if not matched_pairs:
        return context, sources, initial_filter

    # Copy sources defensively so caller objects are never mutated.
    expanded_sources = [
        {
            **src,
            "chunk_ids": list(src.get("chunk_ids") or []),
        }
        for src in sources
    ]
    source_by_doc_page = {
        (src.get("document_id"), src.get("page_number")): src
        for src in expanded_sources
    }
    existing_chunk_ids = {
        cid
        for src in expanded_sources
        for cid in src.get("chunk_ids", [])
    }

    siblings: list[dict[str, Any]] = []
    with open(metadata_file, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("content_type") != "table":
                continue
            cid = record.get("chunk_id")
            if not cid or cid in existing_chunk_ids:
                continue
            legend_val = (record.get("table_legend") or "").strip()
            if (record.get("document_id"), legend_val) in matched_pairs:
                siblings.append(record)

    if not siblings:
        return context, sources, initial_filter

    siblings.sort(key=lambda r: (int(r.get("page_number", 0)), r["chunk_id"]))
    context_parts = [context.rstrip("\n")]
    sibling_chunk_ids_added: list[str] = []

    for rec in siblings:
        doc_id = rec["document_id"]
        page_num = rec["page_number"]
        doc_name = rec.get("document_name", "Unknown document")
        key = (doc_id, page_num)

        if key in source_by_doc_page:
            src = source_by_doc_page[key]
            source_id = src["source_id"]
        else:
            source_id = f"S{len(expanded_sources) + 1}"
            src = {
                "source_id": source_id,
                "document_id": doc_id,
                "document_name": doc_name,
                "page_number": page_num,
                "source_file": rec.get("source_file"),
                "chunk_ids": [],
            }
            expanded_sources.append(src)
            source_by_doc_page[key] = src

        src["chunk_ids"].append(rec["chunk_id"])
        existing_chunk_ids.add(rec["chunk_id"])
        sibling_chunk_ids_added.append(rec["chunk_id"])

        context_parts.append(
            f"[{source_id}]\n"
            f"Document: {doc_name}\n"
            f"Page: {page_num}\n"
            f"Content:\n{rec['content'].strip()}"
        )

    expanded_context = "\n\n".join(context_parts)
    _, expanded_filter = filter_fault_tables_for_query(question, expanded_context)
    expanded_filter["siblings_added_count"] = len(sibling_chunk_ids_added)
    expanded_filter["sibling_chunk_ids"] = sibling_chunk_ids_added
    return expanded_context, expanded_sources, expanded_filter


_PREVENTION_TEXT_RE = re.compile(
    r"\b(?:to prevent|prevent\w*|do not|avoid|observe)\b",
    re.IGNORECASE,
)
_SECTION_NUM_LINE_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")


def _extract_relevant_prose_items(
    context: str,
    matched_row_terms: list[str],
    skip_source_ids: set[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Extract deduplicated bullets/sentences matching row terms from prose blocks.

    Returns (prevention_items, other_context_items) as lists of (source_id, text).
    Drops unrelated bullets (e.g., generic manufacturer advice) and unrelated blocks.
    """
    term_set = {_normalize_match_token(t) for t in matched_row_terms if t}
    if not term_set or not context:
        return [], []

    prevention: list[tuple[str, str]] = []
    other_context: list[tuple[str, str]] = []
    seen_norm: set[str] = set()

    for source_id, content in _SOURCE_BLOCK_RE.findall(context):
        if source_id in skip_source_ids or "|" in content:
            continue
        cleaned = _clean_display_text(content)
        # Split on bullet markers; stop trailing bullet text at numbered headings.
        candidates: list[str] = []
        if "▪" in cleaned or "•" in cleaned:
            raw_parts = re.split(r"(?:^|\n)\s*[▪•]\s+", cleaned)
            for part in raw_parts[1:]:
                kept: list[str] = []
                for ln in part.splitlines():
                    s = ln.strip()
                    if not s:
                        if kept:
                            break
                        continue
                    if _SECTION_NUM_LINE_RE.match(s):
                        break
                    kept.append(s)
                if kept:
                    candidates.append(" ".join(kept))
        else:
            collapsed = " ".join(ln.strip() for ln in cleaned.splitlines() if ln.strip())
            candidates.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", collapsed) if s.strip())

        for item in candidates:
            item_terms = _tokenize_for_overlap(item)
            if not (item_terms & term_set):
                continue
            norm_key = re.sub(r"\s+", " ", item.lower()).strip().rstrip(".")
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            if _PREVENTION_TEXT_RE.search(item):
                prevention.append((source_id, item))
            else:
                other_context.append((source_id, item))

    return prevention, other_context


def _format_deterministic_row_filtered_answer(
    fault_table_filter: dict[str, Any],
    context: str,
) -> str:
    """Build a structured, deduplicated, citation-exact answer from row-filtered evidence."""
    matched_terms = fault_table_filter.get("matched_row_terms", [])
    entries = fault_table_filter.get("row_filtered_entries", [])
    skip_ids = set(fault_table_filter.get("source_ids_row_filtered", []))
    footnotes = fault_table_filter.get("footnotes", [])
    term_label = ", ".join(matched_terms) if matched_terms else "the requested fault"

    cause_items: list[tuple[bool, str, str]] = []  # (is_bare_self_entry, dedup_key, formatted_line)
    remedy_items: list[tuple[str, str]] = []
    seen_causes: set[str] = set()
    seen_remedies: set[str] = set()
    footnote_source_by_marker: dict[str, str] = {}

    for entry in entries:
        sid = entry["source_id"]
        cause_text = entry.get("cause_text", "").strip()
        cause_clean = cause_text.rstrip(".")

        if entry["kind"] == "numbered":
            fault_num = entry.get("fault_num") or ""
            fault_title = entry.get("fault_title") or ""
            context_ref = f"Fault {fault_num} ({fault_title})" if fault_title else f"Fault {fault_num}".strip()
            bare_terms = _row_filter_tokens(cause_clean)
            is_bare = bool(bare_terms) and bare_terms <= set(matched_terms)
            if is_bare:
                line = (
                    f"- {cause_clean} is listed as a cause under {context_ref} "
                    f"(not as a cause of {term_label} itself) [{sid}]"
                )
            else:
                line = f"- {cause_clean} — associated under {context_ref} [{sid}]"
        else:
            marked_labels = entry.get("marked_labels", [])
            col_desc = ", ".join(marked_labels) if marked_labels else "the fault table"
            is_bare = True
            line = (
                f"- {cause_clean} is listed as a cause under {col_desc} "
                f"(not as a cause of {term_label} itself) [{sid}]"
            )
            for fn_marker in re.findall(r"\d+\)", " ".join(entry.get("remedies", []))):
                footnote_source_by_marker.setdefault(fn_marker, sid)

        cause_key = re.sub(r"\s+", " ", f"{sid}:{cause_clean}".lower())
        if cause_key not in seen_causes:
            seen_causes.add(cause_key)
            cause_items.append((is_bare, cause_key, line))

        for rem in entry.get("remedies", []):
            rem_clean = rem.strip()
            if not rem_clean:
                continue
            if not rem_clean.endswith((".", "!", "?")):
                rem_clean += "."
            rem_key = re.sub(r"\s+", " ", rem_clean.lower()).rstrip(".")
            if rem_key not in seen_remedies:
                seen_remedies.add(rem_key)
                remedy_items.append((rem_key, f"- {rem_clean} [{sid}]"))

    prevention_items, other_prose_items = _extract_relevant_prose_items(
        context=context,
        matched_row_terms=matched_terms,
        skip_source_ids=skip_ids,
    )

    lines = [
        f"Matching evidence for {term_label} from the retrieved manuals:",
        "",
    ]

    if cause_items:
        lines.append("Causes / Associated Conditions:")
        # Present specific associated conditions before bare term-as-cause entries.
        cause_items.sort(key=lambda item: (item[0], item[1]))
        lines.extend(line for _, _, line in cause_items)
        lines.append("")

    if remedy_items:
        lines.append("Remedies:")
        lines.extend(line for _, line in remedy_items)
        lines.append("")

    if prevention_items:
        lines.append("Prevention Guidance:")
        for sid, text in prevention_items:
            lines.append(f"- {text} [{sid}]")
        lines.append("")

    if other_prose_items:
        lines.append("Additional Related Notes:")
        for sid, text in other_prose_items:
            lines.append(f"- {text} [{sid}]")
        lines.append("")

    if footnotes:
        fn_source_map = fault_table_filter.get("footnote_sources", {})
        ordered_skip_ids = fault_table_filter.get("source_ids_row_filtered", [])
        for fn_line in footnotes:
            fn_sid = fn_source_map.get(fn_line)
            if not fn_sid:
                fn_match = _FOOTNOTE_DEF_RE.match(fn_line)
                fn_sid = (
                    footnote_source_by_marker.get(fn_match.group(1))
                    if fn_match
                    else None
                )
            if not fn_sid and ordered_skip_ids:
                fn_sid = ordered_skip_ids[0]
            lines.append(f"{fn_line} [{fn_sid}]" if fn_sid else fn_line)

    return "\n".join(lines).strip()


def _format_deterministic_fault_answer(
    fault_table_filter: dict[str, Any],
    sources: list[dict[str, Any]],
) -> str:
    """Build a citation-exact answer directly from filtered fault-matrix rows."""
    source_lookup = {
        source["source_id"]: source
        for source in sources
        if isinstance(source, dict) and isinstance(source.get("source_id"), str)
    }

    matched_cols = fault_table_filter.get("matched_columns", [])
    matched_legend = fault_table_filter.get("matched_legend", {})
    selected_rows = fault_table_filter.get("selected_rows", [])
    excluded_count = fault_table_filter.get("rows_excluded", 0)
    footnotes = fault_table_filter.get("footnotes", [])
    filtered_ids = set(fault_table_filter.get("source_ids_filtered", []))
    fallback_unique = list(
        dict.fromkeys(
            sid
            for sid in fault_table_filter.get("fallback_blocks", [])
            if sid not in filtered_ids
        )
    )

    category_labels = [
        f"{code} ({matched_legend[code]})" if code in matched_legend else code
        for code in matched_cols
    ]

    lines = [
        "Based on the retrieved fault-matrix table(s), the matching entries for "
        + ", ".join(category_labels)
        + " are:",
        "",
    ]

    for row in selected_rows:
        source_id = row["source_id"]
        src = source_lookup.get(source_id, {})
        doc_name = src.get("document_name", "Unknown document")
        page_number = src.get("page_number", "Unknown")

        field_parts = [
            f"{header}: {_clean_display_text(value)}"
            for header, value in row.get("fields", {}).items()
        ]
        row_text = " | ".join(field_parts)
        other_cols = row.get("other_marked_columns", [])
        also_text = (
            f" (also marked in: {', '.join(other_cols)})"
            if other_cols
            else ""
        )

        lines.append(
            f"- {row_text}{also_text} — {doc_name}, p. {page_number} [{source_id}]"
        )

    if excluded_count:
        lines.append("")
        lines.append(
            f"Note: {excluded_count} row(s) not marked in column(s) "
            f"{', '.join(matched_cols)} were excluded deterministically."
        )

    if fallback_unique:
        lines.append("")
        lines.append(
            "Additional retrieved sources (not part of the filtered fault matrix):"
        )
        for sid in fallback_unique:
            src = source_lookup.get(sid, {})
            doc_name = src.get("document_name", "Unknown document")
            page_number = src.get("page_number", "Unknown")
            lines.append(f"- {doc_name}, p. {page_number} [{sid}]")

    if footnotes:
        lines.append("")
        for fn_line in footnotes:
            lines.append(fn_line)

    return "\n".join(lines)


def _is_abstention_claim(text: str) -> bool:
    """Return True if a claim states that information is absent from the context."""
    cleaned = _CITATION_GROUP_RE.sub("", text).strip()
    return bool(_ABSTENTION_RE.search(cleaned))


def _build_user_prompt(
    question: str,
    context: str,
    sources: list[dict[str, Any]] | None = None,
    filtered_context: str | None = None,
) -> str:
    """Build the user prompt using retrieved manual context."""

    source_lines: list[str] = []

    if sources:
        for source in sources:
            if not isinstance(source, dict):
                continue
            source_id = source.get("source_id")
            if not isinstance(source_id, str) or not source_id:
                continue
            document_name = source.get("document_name", "Unknown document")
            page_number = source.get("page_number", "Unknown")
            source_lines.append(
                f"- [{source_id}]: {document_name}, Page {page_number}"
            )

    sources_section = ""
    if source_lines:
        sources_section = (
            "AVAILABLE SOURCES (each ID maps to one specific document and page):\n"
            + "\n".join(source_lines)
            + "\n\n"
        )

    if filtered_context is None:
        filtered_context, _ = filter_fault_tables_for_query(question, context)
    annotated_context = _clean_display_text(filtered_context)

    return f"""
Answer the question using ONLY the retrieved context below.

QUESTION:
{question}

{sources_section}RETRIEVED CONTEXT:
{annotated_context}

RULES:
1. Cite the exact source ID (e.g. [S1], [S2]) beside each factual statement that appears in that source. Never reuse one source ID for facts from a different source.
2. If a block shows DETERMINISTICALLY FILTERED FAULT-TABLE ROWS, QUERY-FILTERED FAULT-TABLE ROWS, or QUERY-FILTERED TROUBLESHOOTING ENTRIES, use ONLY those included entries (preserve remedies). Never add unrelated fault rows, causes, or remedies. Otherwise, for multi-column mark tables, follow the EXPLICIT ROW-TO-COLUMN MAPPING and include a row only when its target column is Marked. If column codes lack a legend, state that the legend is missing.
3. Only report a phone number, price, value, spec, model number, or interval when the context explicitly connects it to what was asked.
4. Preserve exact units, technical wording, and all relevant remedy actions from the retrieved manuals. Distinguish symptoms, causes, and remedies—never list the asked phenomenon as a cause of itself. Do not add outside knowledge.
5. If the requested information is missing from the context, reply that it is not available in the retrieved manuals, with NO source citations attached.
"""


def _call_ollama(prompt: str) -> str:
    """Generate an answer using the local Ollama API."""

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"

    payload = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
        },
    }

    try:
        with httpx.Client(timeout=180.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()

        data = response.json()
        answer = data.get("message", {}).get("content", "")

        if not isinstance(answer, str) or not answer.strip():
            raise AnswerGenerationError(
                "Ollama returned an empty answer."
            )

        return answer.strip()

    except httpx.TimeoutException as exc:
        raise AnswerGenerationError(
            "Ollama request timed out."
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise AnswerGenerationError(
            f"Ollama returned HTTP {exc.response.status_code}."
        ) from exc

    except httpx.RequestError as exc:
        raise AnswerGenerationError(
            "Could not connect to Ollama. Check whether Ollama is running."
        ) from exc


def _call_groq(prompt: str) -> str:
    """Generate an answer using the Groq cloud API."""

    if not settings.groq_api_key:
        raise AnswerGenerationError(
            "GROQ_API_KEY is not configured."
        )

    if not settings.groq_model:
        raise AnswerGenerationError(
            "GROQ_MODEL is not configured."
        )

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {settings.groq_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": settings.groq_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "stream": False,
    }

    try:
        with httpx.Client(timeout=90.0) as client:
            response = client.post(
                url,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()

        data = response.json()
        answer = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )

        if not isinstance(answer, str) or not answer.strip():
            raise AnswerGenerationError(
                "Groq returned an empty answer."
            )

        return answer.strip()

    except httpx.TimeoutException as exc:
        raise AnswerGenerationError(
            "Groq request timed out."
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise AnswerGenerationError(
            f"Groq returned HTTP {exc.response.status_code}."
        ) from exc

    except httpx.RequestError as exc:
        raise AnswerGenerationError(
            "Could not connect to the Groq API."
        ) from exc


def _extract_source_ids(text: str) -> list[str]:
    """Extract unique source IDs from citations like [S1], [S1][S3], or [S1, S3]."""

    extracted: list[str] = []

    for group in _CITATION_GROUP_RE.findall(text):
        extracted.extend(re.findall(r"S\d+", group))

    return list(dict.fromkeys(extracted))


def _tokenize_for_overlap(text: str) -> set[str]:
    """Tokenize text into lightly normalized content terms for overlap heuristics."""

    cleaned = _CITATION_GROUP_RE.sub(" ", text)
    tokens = re.findall(r"[a-z0-9]+", cleaned.lower())

    return {
        _normalize_match_token(token)
        for token in tokens
        if len(token) > 2 and token not in _STOPWORDS
    }


def _is_contact_directory_block(text: str) -> bool:
    """Return True if a context block appears to be a multi-office contact directory."""
    return len(_CONTACT_LINE_RE.findall(text)) >= 4


def _question_evidence_terms(question: str) -> set[str]:
    """Extract normalized content terms from a question for coverage checks."""
    tokens = re.findall(r"[a-z0-9]+", question.lower())
    return {
        _normalize_match_token(token)
        for token in tokens
        if len(token) > 2 and token not in _EVIDENCE_QUESTION_STOPWORDS
    }


def assess_evidence_sufficiency(
    question: str,
    context: str,
    retrieval_signals: dict[str, Any] | None = None,
    max_semantic_distance: float = MAX_SEMANTIC_DISTANCE_THRESHOLD,
) -> dict[str, Any]:
    """Assess whether retrieved context plausibly contains evidence for the question.

    Combines semantic embedding distance (when provided), contact-directory
    boilerplate filtering, and normalized query-term coverage. Intentionally
    does NOT rely on a global reranker score threshold.
    """
    is_contact_query = bool(_CONTACT_QUERY_RE.search(question))
    signals = retrieval_signals if isinstance(retrieval_signals, dict) else {}
    min_sem_dist = signals.get("min_semantic_distance")
    has_sem_dist = bool(signals.get("has_semantic_distances")) and isinstance(
        min_sem_dist, (int, float)
    )
    max_rer_score = signals.get("max_reranker_score")

    parsed_blocks = _SOURCE_BLOCK_RE.findall(context) if context else []
    block_texts = [content for _, content in parsed_blocks] if parsed_blocks else ([context] if context else [])

    if is_contact_query:
        usable_blocks = block_texts
    else:
        usable_blocks = [
            text for text in block_texts
            if not _is_contact_directory_block(text)
        ]

    q_terms = _question_evidence_terms(question)
    usable_terms: set[str] = set()
    for text in usable_blocks:
        usable_terms |= _tokenize_for_overlap(text)
    matched_terms = sorted(q_terms & usable_terms)

    assessment: dict[str, Any] = {
        "sufficient": True,
        "reason": "sufficient",
        "min_semantic_distance": float(min_sem_dist) if has_sem_dist else None,
        "max_semantic_distance_threshold": max_semantic_distance,
        "max_reranker_score": float(max_rer_score) if isinstance(max_rer_score, (int, float)) else None,
        "is_contact_query": is_contact_query,
        "total_blocks": len(block_texts),
        "non_boilerplate_blocks": len(usable_blocks),
        "query_terms": sorted(q_terms),
        "matched_query_terms": matched_terms,
    }

    if has_sem_dist and float(min_sem_dist) > max_semantic_distance:
        assessment["sufficient"] = False
        assessment["reason"] = "semantic_distance_exceeded"
        return assessment

    if not usable_blocks:
        assessment["sufficient"] = False
        assessment["reason"] = "boilerplate_only_context"
        return assessment

    if q_terms and not matched_terms:
        assessment["sufficient"] = False
        assessment["reason"] = "no_query_term_overlap_in_non_boilerplate_context"
        return assessment

    return assessment


def _parse_source_texts(context: str) -> dict[str, str]:
    """Collect all context text chunks belonging to each source ID."""

    if not context:
        return {}

    grouped: dict[str, list[str]] = {}

    for source_id, content in _SOURCE_BLOCK_RE.findall(context):
        grouped.setdefault(source_id, []).append(content.strip())

    return {
        source_id: "\n".join(parts)
        for source_id, parts in grouped.items()
    }


def _split_claims(answer: str) -> list[str]:
    """Split an answer into candidate claim lines or sentences."""

    claims: list[str] = []

    for raw_line in answer.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        # Skip markdown headings and standalone label lines ending with ":".
        if line.startswith("#"):
            continue

        if re.match(r"^\*\*[^*]+:?\*\*:?$", line):
            continue

        stripped_bullet = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip()

        if stripped_bullet.endswith(":") and not _extract_source_ids(stripped_bullet):
            continue

        is_bullet = stripped_bullet != line

        if is_bullet:
            candidates = [stripped_bullet]
        else:
            candidates = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", stripped_bullet)

        for candidate in candidates:
            text = candidate.strip()
            if not text:
                continue
            # Keep any line that carries a citation, an abstention, or substantive prose.
            if (
                _extract_source_ids(text)
                or _is_abstention_claim(text)
                or len(_tokenize_for_overlap(text)) >= 4
            ):
                claims.append(text)

    return claims


def _validate_citations(
    answer: str,
    sources: list[dict[str, Any]],
    context: str = "",
    check_uncited_claims: bool = True,
    excluded_fault_rows: list[dict[str, Any]] | None = None,
    matched_row_terms: list[str] | None = None,
) -> dict[str, Any]:
    """
    Validate citation IDs and run lightweight lexical claim-level checks.

    NOTE: Lexical token overlap is only a heuristic signal to flag likely
    misattributions. It does NOT verify factual entailment.
    """

    ordered_valid_ids = list(
        dict.fromkeys(
            source["source_id"]
            for source in sources
            if isinstance(source, dict)
            and isinstance(source.get("source_id"), str)
            and source["source_id"]
        )
    )
    valid_source_id_set = set(ordered_valid_ids)

    all_cited_ids = _extract_source_ids(answer)
    cited_source_ids = [
        source_id
        for source_id in all_cited_ids
        if source_id in valid_source_id_set
    ]
    invalid_citations = [
        source_id
        for source_id in all_cited_ids
        if source_id not in valid_source_id_set
    ]
    uncited_available_ids = [
        source_id
        for source_id in ordered_valid_ids
        if source_id not in cited_source_ids
    ]

    source_tokens = {
        source_id: _tokenize_for_overlap(text)
        for source_id, text in _parse_source_texts(context).items()
        if source_id in valid_source_id_set
    }

    claims_output: list[dict[str, Any]] = []
    warnings: list[str] = []
    cited_claim_count = 0
    abstention_claim_count = 0
    abstention_with_citations_count = 0
    unsupported_claim_count = 0
    unrelated_claim_count = 0
    excluded_rows = excluded_fault_rows or []
    matched_row_term_set = {
        _normalize_match_token(t)
        for t in (matched_row_terms or [])
        if t
    }

    for claim_text in _split_claims(answer):
        claim_all_ids = _extract_source_ids(claim_text)
        claim_valid_ids = [
            sid for sid in claim_all_ids if sid in valid_source_id_set
        ]
        claim_invalid_ids = [
            sid for sid in claim_all_ids if sid not in valid_source_id_set
        ]
        is_abstention = _is_abstention_claim(claim_text)

        if is_abstention:
            abstention_claim_count += 1

        if claim_valid_ids:
            cited_claim_count += 1

        if is_abstention and claim_all_ids:
            abstention_with_citations_count += 1
            warnings.append(
                f"Abstention statement should not cite source ID(s) "
                f"{claim_all_ids}: {claim_text[:120]}"
            )

        claim_terms = _tokenize_for_overlap(claim_text)
        all_overlaps: dict[str, float] = {}

        if claim_terms and source_tokens:
            for source_id, src_terms in source_tokens.items():
                if not src_terms:
                    all_overlaps[source_id] = 0.0
                    continue
                overlap = len(claim_terms & src_terms) / len(claim_terms)
                all_overlaps[source_id] = round(overlap, 3)

        cited_overlap = {
            sid: all_overlaps.get(sid)
            for sid in claim_valid_ids
        }

        best_overlap = max(all_overlaps.values()) if all_overlaps else 0.0
        best_sources = [
            sid
            for sid, score in all_overlaps.items()
            if score == best_overlap and score > 0
        ]

        potential_misattribution = False
        unsupported_claim = False
        unrelated_fault_leak = False
        if not is_abstention and claim_terms and excluded_rows:
            if not (matched_row_term_set and (claim_terms & matched_row_term_set)):
                for ex_row in excluded_rows:
                    ex_terms = set(ex_row.get("terms") or [])
                    if not ex_terms:
                        continue
                    shared = claim_terms & ex_terms
                    if (
                        len(shared) >= _EXCLUDED_ROW_MIN_SHARED_TERMS
                        and (len(shared) / len(ex_terms)) >= _EXCLUDED_ROW_LEAK_OVERLAP
                    ):
                        unrelated_fault_leak = True
                        unrelated_claim_count += 1
                        warnings.append(
                            f"Unrelated fault-table row leaked (lexical heuristic): "
                            f"claim matches excluded row '{ex_row.get('cause_text', '')[:80]}' "
                            f"without referencing {sorted(matched_row_term_set)}. "
                            f"Claim: {claim_text[:120]}"
                        )
                        break

        if not is_abstention and claim_valid_ids and all_overlaps:
            best_cited_overlap = max(
                all_overlaps.get(sid, 0.0)
                for sid in claim_valid_ids
            )
            if (
                best_overlap >= _MISATTRIBUTION_MIN_BEST_OVERLAP
                and best_cited_overlap <= _MISATTRIBUTION_MAX_CITED_OVERLAP
                and (best_overlap - best_cited_overlap) >= _MISATTRIBUTION_GAP
            ):
                potential_misattribution = True
                warnings.append(
                    f"Possible misattribution (lexical heuristic): claim cites "
                    f"{claim_valid_ids} (max overlap {best_cited_overlap:.2f}), "
                    f"but {best_sources} has higher overlap ({best_overlap:.2f}). "
                    f"Claim: {claim_text[:120]}"
                )
            elif (
                len(claim_terms) >= 2
                and best_cited_overlap < UNSUPPORTED_CLAIM_MAX_OVERLAP
                and best_overlap < UNSUPPORTED_CLAIM_MAX_OVERLAP
            ):
                unsupported_claim = True
                unsupported_claim_count += 1
                warnings.append(
                    f"Unsupported citation (lexical heuristic): claim cites "
                    f"{claim_valid_ids} (max overlap {best_cited_overlap:.2f}, "
                    f"best across all sources {best_overlap:.2f}). "
                    f"Claim: {claim_text[:120]}"
                )
        elif (
            check_uncited_claims
            and not is_abstention
            and not claim_valid_ids
            and not claim_invalid_ids
            and len(claim_terms) >= 2
            and all_overlaps
            and best_overlap < UNSUPPORTED_CLAIM_MAX_OVERLAP
        ):
            unsupported_claim = True
            unsupported_claim_count += 1
            warnings.append(
                f"Unsupported uncited claim (lexical heuristic): best overlap "
                f"across all sources is {best_overlap:.2f}. "
                f"Claim: {claim_text[:120]}"
            )

        if claim_invalid_ids:
            warnings.append(
                f"Invalid citation ID(s) {claim_invalid_ids} in claim: "
                f"{claim_text[:120]}"
            )

        claims_output.append({
            "text": claim_text,
            "is_abstention": is_abstention,
            "cited_source_ids": claim_valid_ids,
            "invalid_citations": claim_invalid_ids,
            "cited_source_overlap": cited_overlap,
            "best_lexical_match_sources": best_sources,
            "best_lexical_overlap": best_overlap,
            "potential_misattribution": potential_misattribution,
            "unsupported_claim": unsupported_claim,
            "unrelated_fault_leak": unrelated_fault_leak,
        })

    all_abstentions = bool(claims_output) and (abstention_claim_count == len(claims_output))

    if invalid_citations:
        status = "invalid_citations_found"
    elif all_abstentions and not cited_source_ids:
        status = "abstained_no_citations"
    elif not cited_source_ids:
        status = "no_citations"
    elif (
        abstention_with_citations_count > 0
        or unsupported_claim_count > 0
        or unrelated_claim_count > 0
        or any(claim["potential_misattribution"] for claim in claims_output)
    ):
        status = "valid_ids_with_warnings"
    else:
        status = "valid_ids_only"

    return {
        "status": status,
        "factual_verification_performed": False,
        "validation_scope": (
            "Verifies cited source IDs against supplied metadata, flags "
            "citations attached to abstention statements, and runs a "
            "lightweight lexical token-overlap heuristic per claim "
            "(including near-zero-overlap unsupported claims and leaked "
            "excluded fault-table rows). Does NOT guarantee factual entailment."
        ),
        "cited_source_ids": cited_source_ids,
        "invalid_citations": invalid_citations,
        "uncited_available_source_ids": uncited_available_ids,
        "claim_count": len(claims_output),
        "cited_claim_count": cited_claim_count,
        "uncited_claim_count": len(claims_output) - cited_claim_count,
        "abstention_claim_count": abstention_claim_count,
        "abstention_with_citations_count": abstention_with_citations_count,
        "unsupported_claim_count": unsupported_claim_count,
        "unrelated_claim_count": unrelated_claim_count,
        "claims": claims_output,
        "warnings": warnings,
    }


def generate_answer(
    question: str,
    context_data: dict[str, Any],
    expand_siblings: bool = True,
    deterministic_row_synthesis: bool = True,
) -> dict[str, Any]:
    """
    Generate a grounded answer from prepared retrieval context.

    Args:
        question: User's industrial question.
        context_data: Output returned by build_context().

    Returns:
        Answer, source metadata, citation validation and generation info.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if not isinstance(context_data, dict):
        raise ValueError("context_data must be a dictionary.")

    context = context_data.get("context", "")
    sources = context_data.get("sources", [])

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Retrieved context is empty.")

    if not isinstance(sources, list):
        raise ValueError("Sources must be a list.")

    filtered_context, fault_table_filter = filter_fault_tables_for_query(
        question=question.strip(),
        context=context,
    )
    active_context = context
    active_sources = sources

    if (
        expand_siblings
        and fault_table_filter["applied"]
        and fault_table_filter["selected_rows"]
    ):
        active_context, active_sources, fault_table_filter = (
            expand_fault_table_siblings(
                question=question.strip(),
                context=context,
                sources=sources,
                initial_filter=fault_table_filter,
            )
        )

    if fault_table_filter["applied"] and fault_table_filter["selected_rows"]:
        answer = _format_deterministic_fault_answer(
            fault_table_filter=fault_table_filter,
            sources=active_sources,
        )
        provider = "deterministic_table_filter"
        model = "none"
        generation_mode = "deterministic_fault_table"
        logger.info(
            "Generated deterministic fault-table answer (%d row(s), col(s) %s; LLM bypassed).",
            len(fault_table_filter["selected_rows"]),
            fault_table_filter["matched_columns"],
        )
    else:
        evidence_assessment = assess_evidence_sufficiency(
            question=question.strip(),
            context=active_context,
            retrieval_signals=context_data.get("retrieval_signals"),
        )
        if not evidence_assessment["sufficient"]:
            logger.info(
                "Abstaining before LLM call (reason=%s, min_semantic_distance=%s, "
                "non_boilerplate_blocks=%d/%d, matched_terms=%s).",
                evidence_assessment["reason"],
                evidence_assessment["min_semantic_distance"],
                evidence_assessment["non_boilerplate_blocks"],
                evidence_assessment["total_blocks"],
                evidence_assessment["matched_query_terms"],
            )
            citation_validation = _validate_citations(
                answer=ABSTENTION_TEXT,
                sources=[],
                context="",
            )
            return {
                "question": question.strip(),
                "answer": ABSTENTION_TEXT,
                "sources": [],
                "cited_source_ids": [],
                "invalid_citations": [],
                "citation_validation": citation_validation,
                "fault_table_filter": fault_table_filter,
                "generation_mode": "abstained_insufficient_evidence",
                "source_count": 0,
                "chunk_count": 0,
                "provider": "evidence_gate",
                "model": "none",
            }

        if (
            deterministic_row_synthesis
            and fault_table_filter.get("row_filtered")
            and fault_table_filter.get("row_filtered_entries")
        ):
            answer = _format_deterministic_row_filtered_answer(
                fault_table_filter=fault_table_filter,
                context=active_context,
            )
            provider = "deterministic_row_filter"
            model = "none"
            generation_mode = "deterministic_row_filtered_fault"
            logger.info(
                "Generated deterministic row-filtered troubleshooting answer "
                "(%d matched entry/entries, terms=%s; LLM bypassed).",
                len(fault_table_filter["row_filtered_entries"]),
                fault_table_filter["matched_row_terms"],
            )
        else:
            prompt = _build_user_prompt(
                question=question.strip(),
                context=active_context,
                sources=active_sources,
                filtered_context=filtered_context,
            )

            provider = settings.llm_provider
            model = (
                settings.ollama_model
                if provider == "ollama"
                else settings.groq_model
            )
            generation_mode = "llm"

            logger.info(
                "Generating answer using provider: %s",
                provider,
            )

            if provider == "ollama":
                answer = _call_ollama(prompt)

            elif provider == "groq":
                answer = _call_groq(prompt)

            else:
                raise AnswerGenerationError(
                    f"Unsupported LLM provider: {provider}"
                )

    use_row_filtered_validation = bool(fault_table_filter.get("row_filtered")) and (
        generation_mode in {"llm", "deterministic_row_filtered_fault"}
    )
    validation_context = filtered_context if use_row_filtered_validation else active_context
    excluded_rows_for_validation = (
        fault_table_filter.get("excluded_row_entries")
        if use_row_filtered_validation
        else None
    )
    matched_row_terms_for_validation = (
        fault_table_filter.get("matched_row_terms")
        if use_row_filtered_validation
        else None
    )

    citation_validation = _validate_citations(
        answer=answer,
        sources=active_sources,
        context=validation_context,
        check_uncited_claims=(generation_mode == "llm"),
        excluded_fault_rows=excluded_rows_for_validation,
        matched_row_terms=matched_row_terms_for_validation,
    )

    # Strip any claim that leaked an excluded unrelated fault-table row.
    if generation_mode == "llm" and citation_validation["unrelated_claim_count"] > 0:
        leaked_texts = {
            claim["text"]
            for claim in citation_validation["claims"]
            if claim["unrelated_fault_leak"]
        }
        kept_lines: list[str] = []
        for raw_line in answer.splitlines():
            stripped_bullet = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", raw_line.strip()).strip()
            if stripped_bullet in leaked_texts or raw_line.strip() in leaked_texts:
                continue
            cleaned_line = raw_line
            for leaked in leaked_texts:
                if leaked in cleaned_line:
                    cleaned_line = cleaned_line.replace(leaked, "")
            cleaned_line = re.sub(r"\s{2,}", " ", cleaned_line).strip()
            if cleaned_line or not raw_line.strip():
                kept_lines.append(cleaned_line if cleaned_line else raw_line)
        cleaned_answer = "\n".join(kept_lines).strip()
        logger.warning(
            "Removed %d leaked unrelated fault-table claim(s) from LLM answer.",
            len(leaked_texts),
        )
        revalidated = _validate_citations(
            answer=cleaned_answer,
            sources=active_sources,
            context=validation_context,
            check_uncited_claims=True,
            excluded_fault_rows=excluded_rows_for_validation,
            matched_row_terms=matched_row_terms_for_validation,
        ) if cleaned_answer else None
        if not cleaned_answer or not revalidated["claims"]:
            answer = ABSTENTION_TEXT
            active_sources = []
            generation_mode = "abstained_ungrounded_output"
            citation_validation = _validate_citations(
                answer=ABSTENTION_TEXT,
                sources=[],
                context="",
            )
        else:
            answer = cleaned_answer
            citation_validation = revalidated

    # Enforce abstention if the LLM returned only unsupported claims with
    # near-zero lexical overlap across all retrieved sources.
    if generation_mode == "llm":
        substantive_claims = [
            claim
            for claim in citation_validation["claims"]
            if not claim["is_abstention"]
        ]
        all_substantive_unsupported = bool(substantive_claims) and all(
            claim["unsupported_claim"] for claim in substantive_claims
        )
        if all_substantive_unsupported:
            logger.warning(
                "Overriding ungrounded LLM answer with abstention (%d/%d "
                "substantive claim(s) had near-zero lexical overlap with all "
                "retrieved sources).",
                len(substantive_claims),
                len(substantive_claims),
            )
            answer = ABSTENTION_TEXT
            active_sources = []
            generation_mode = "abstained_ungrounded_output"
            citation_validation = _validate_citations(
                answer=ABSTENTION_TEXT,
                sources=[],
                context="",
            )
        elif (
            citation_validation["status"] == "abstained_no_citations"
            or (
                citation_validation["claim_count"] > 0
                and citation_validation["abstention_claim_count"]
                == citation_validation["claim_count"]
                and citation_validation["abstention_with_citations_count"] > 0
            )
        ):
            # Clean abstention responses expose no unrelated sources.
            if citation_validation["abstention_with_citations_count"] > 0:
                answer = ABSTENTION_TEXT
                citation_validation = _validate_citations(
                    answer=ABSTENTION_TEXT,
                    sources=[],
                    context="",
                )
            active_sources = []

    cited_sources = citation_validation["cited_source_ids"]
    invalid_citations = citation_validation["invalid_citations"]

    if invalid_citations:
        logger.warning(
            "Answer contained invalid citation IDs: %s",
            invalid_citations,
        )

    if citation_validation["warnings"]:
        logger.warning(
            "Citation validation reported %d warning(s).",
            len(citation_validation["warnings"]),
        )

    logger.info(
        "Answer generated successfully using %s (citation status: %s).",
        provider,
        citation_validation["status"],
    )

    return {
        "question": question.strip(),
        "answer": answer,
        "sources": active_sources,
        "cited_source_ids": cited_sources,
        "invalid_citations": invalid_citations,
        "citation_validation": citation_validation,
        "fault_table_filter": fault_table_filter,
        "generation_mode": generation_mode,
        "source_count": len(active_sources),
        "chunk_count": (
            0
            if generation_mode.startswith("abstained_") or (
                generation_mode == "llm"
                and citation_validation["status"] == "abstained_no_citations"
            )
            else context_data.get("chunk_count", 0)
            + fault_table_filter.get("siblings_added_count", 0)
        ),
        "provider": provider,
        "model": model,
    }
