"""Deterministic keyword/section retriever over explicitly allowlisted project Markdown docs.

Zero vector database, zero embedding dependencies, zero arbitrary filesystem traversal.
Retrieved text is always labeled as untrusted reference material.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ALLOWLISTED_DOCS: tuple[str, ...] = (
    "ml_methodology.md",
    "data_pipeline.md",
    "authentication.md",
    "deployment.md",
)
MAX_SECTIONS_RETURNED = 3
MAX_EXCERPT_CHARS = 1200

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
    }
)


@dataclass(frozen=True)
class DocSection:
    document: str
    section_heading: str
    body: str


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2 and tok not in _STOPWORDS
    ]


def _parse_markdown_sections(doc_name: str, content: str) -> list[DocSection]:
    sections: list[DocSection] = []
    heading = doc_name
    lines: list[str] = []

    def _flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append(DocSection(document=doc_name, section_heading=heading, body=text))

    for raw_line in content.splitlines():
        match = _HEADING_RE.match(raw_line)
        if match:
            _flush()
            heading = match.group(2).strip()[:160]
            lines = []
        else:
            lines.append(raw_line)
    _flush()
    return sections


def _truncate_excerpt(text: str, limit: int = MAX_EXCERPT_CHARS) -> str:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[: max(0, limit - 3)].rstrip()
    return f"{clipped}..."


def _load_allowlisted_sections(docs_dir: Path) -> list[DocSection]:
    base = docs_dir.resolve()
    if not base.is_dir():
        return []
    sections: list[DocSection] = []
    for filename in ALLOWLISTED_DOCS:
        candidate = (base / filename).resolve()
        # Strict containment check — never escape allowlisted directory.
        if candidate.parent != base or not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        sections.extend(_parse_markdown_sections(filename, content))
    return sections


def search_allowlisted_docs(
    docs_dir: Path,
    query: str,
    *,
    max_sections: int = MAX_SECTIONS_RETURNED,
    max_excerpt_chars: int = MAX_EXCERPT_CHARS,
) -> list[dict[str, float | str]]:
    """Return top matching sections deterministically sorted by score, doc, heading."""
    limit = max(1, min(int(max_sections), MAX_SECTIONS_RETURNED))
    char_cap = max(100, min(int(max_excerpt_chars), MAX_EXCERPT_CHARS))
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []

    unique_q = set(q_tokens)
    scored: list[tuple[float, str, str, str]] = []
    for sec in _load_allowlisted_sections(docs_dir):
        heading_tokens = _tokenize(sec.section_heading)
        body_tokens = _tokenize(sec.body)
        if not heading_tokens and not body_tokens:
            continue
        heading_set = set(heading_tokens)
        body_counts: dict[str, int] = {}
        for tok in body_tokens:
            body_counts[tok] = body_counts.get(tok, 0) + 1

        score = 0.0
        for q_tok in unique_q:
            if q_tok in heading_set:
                score += 3.0
            body_hits = body_counts.get(q_tok, 0)
            if body_hits:
                score += min(float(body_hits), 4.0)
        # Small bonus for exact phrase match in heading or body
        norm_q = " ".join(q_tokens)
        if len(norm_q) >= 4:
            if norm_q in sec.section_heading.lower():
                score += 4.0
            elif norm_q in sec.body.lower():
                score += 1.5

        if score > 0.0:
            scored.append((score, sec.document, sec.section_heading, sec.body))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [
        {
            "document": doc,
            "section_heading": heading,
            "excerpt": _truncate_excerpt(body, char_cap),
            "score": round(score, 2),
        }
        for score, doc, heading, body in scored[:limit]
    ]
