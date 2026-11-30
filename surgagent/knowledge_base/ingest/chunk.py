"""Heading-anchored chunking of parsed text documents.

Used by stage 4 of the KB-v2 staged pipeline
(``staged_pipeline.run_stage4_chunking`` via
``build_items_from_parsed_elements``) for every text source: guidelines,
textbooks, StatPearls and the Open Manual of Surgery. Input is a list of
``ParsedElement`` objects (MinerU or Docling layout output); output is one
chunk record per retrievable unit. Tutorial-video and case-record chunks are
built elsewhere (``legacy_chunks`` and the case-library builder in
``staged_pipeline``).

The module also keeps a standalone CLI that parses and chunks the guideline
PDFs directly (output: ``derived/guidelines/page_items.jsonl``); that path
requires Docling.

Design:
    - Heading-anchored splits targeting ~512 tokens per chunk (tokens are
      approximated by whitespace-delimited words, see ``_count_tokens``)
    - Text buffer is flushed on heading change, before tables/figures, at
      document end, and when the token budget is exceeded
    - Text is split at sentence boundaries; tables and figures are never split
    - Tables emitted as atomic chunks; image preserved, markdown only when QC passes
    - Figures emitted as standalone chunks (caption + context, image_path stored)
    - Breadcrumb field per chunk: ancestor heading path
    - v2 hook: image_embedding_ready = False (for future image re-ranking)

Title-handling policy (explicit design decision):
    The document title (DocItemLabel.TITLE, heading_level=1 from parse_pdf) is
    EXCLUDED from breadcrumb and section_path.  Rationale:

    1. The title is document-level metadata, not a section in the hierarchy.
    2. Every chunk already carries the ``title`` field from article_record.json.
    3. If included in the heading stack, the title would be immediately popped
       by the first real section heading (also level 1 or 2), creating an
       inconsistent breadcrumb that appears only in pre-section chunks.
    4. At retrieval time the title is always available as metadata -- breadcrumb
       duplication adds no signal and can confuse downstream rankers.

    Implementation: ``_heading_anchored_chunks`` accepts a ``document_title``
    string.  Any heading whose normalized text matches it is consumed (flushes
    the text buffer) but NOT pushed onto the heading stack.

Chunk schema (all fields present on every chunk record):
    item_id                      str        deterministic "{source}__{entry}__ch{N:04d}"
    entry_id                     str        directory name from source
    source_id                    str        "sages_guidelines" | "tg18_guidelines" | ...
    document_type                str        from article_record.json
    knowledge_type               None       assigned in later labeling step
    procedure                    list[str]  e.g. ["cholecystectomy"]
    tier                         int        from article_record.json
    license                      str        from article_record.json
    title                        str        document title (from article_record.json)
    doi                          str|None
    pmid                         str|None
    year                         int|None
    page_num                     int        page where chunk starts (1-based)
    total_pages                  int
    section_heading              str|None   current heading (None for pre-section text)
    section_path                 list[str]  full hierarchy path (excludes title)
    section_level                int        depth in heading tree (1 = top-level)
    breadcrumb                   list[str]  ancestor heading path (excludes title)
    element_type                 str        "text" | "table" | "figure"
    caption                      str|None   canonical caption for figure/table/plot-family chunks
    image_path                   str|None   extracted figure/table image path
    image_embedding_ready        bool       v2 hook (always False in v1)
    table_markdown               str|None   Markdown for table chunks
    table_caption                str|None   compatibility alias for table caption
    table_extraction_status      str|None   "docling_text" | "docling_text_weak" | "image_backed_only"
    table_extraction_confidence  float|None QC score for structured markdown
    granularity                  str        "chunk" | "table" | "figure"
    text                         str        chunk text content
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from surgagent.knowledge_base.ingest._paths import resolve_pipeline_path
from surgagent.knowledge_base.ingest.parse_pdf import ParsedElement

DEFAULT_TARGET_TOKENS = 512
DEFAULT_MIN_TOKENS = 100
DEFAULT_OVERLAP_TOKENS = 0
DEFAULT_SOURCES = ["sages_guidelines", "tg18_guidelines", "wses_guidelines"]

# doc_type categories per issue #80.  "case" covers CholecT50-style frame-level
# case records; it is handled by a dedicated builder in staged_pipeline and
# never flows through the text chunker.
DOC_TYPE_GUIDELINE = "guideline"
DOC_TYPE_TEXTBOOK = "textbook"
DOC_TYPE_ARTICLE = "article"
DOC_TYPE_CASE = "case"
DOC_TYPE_OPEN_MANUAL = "open_manual"

_SOURCE_DOC_TYPE: dict[str, str] = {
    "sages_guidelines": DOC_TYPE_GUIDELINE,
    "tg18_guidelines": DOC_TYPE_GUIDELINE,
    "wses_guidelines": DOC_TYPE_GUIDELINE,
    "aao_guidelines": DOC_TYPE_GUIDELINE,
    "statpearls": DOC_TYPE_ARTICLE,
    "cholect50_case_library": DOC_TYPE_CASE,
    "open_manual_surgery": DOC_TYPE_OPEN_MANUAL,
}


def infer_doc_type(source_id: str | None, document_type: str | None = None) -> str:
    """Classify a source into one of the #80 chunking categories.

    Priority:
    1. Explicit mapping by ``source_id`` (stable, enumerable).
    2. ``document_type`` string heuristics (case-insensitive).
    3. Fallback -> ``"textbook"`` (heading-anchored + paragraph-split).
    """
    if source_id:
        hit = _SOURCE_DOC_TYPE.get(source_id)
        if hit:
            return hit
        if source_id.endswith("_guidelines"):
            return DOC_TYPE_GUIDELINE

    dt = (document_type or "").strip().lower()
    if not dt:
        return DOC_TYPE_TEXTBOOK
    if "guideline" in dt or "recommendation" in dt:
        return DOC_TYPE_GUIDELINE
    if "statpearls" in dt or "article" in dt or "review" in dt or "imrad" in dt:
        return DOC_TYPE_ARTICLE
    if "case" in dt:
        return DOC_TYPE_CASE
    if "open manual of surgery" in dt:
        return DOC_TYPE_OPEN_MANUAL
    return DOC_TYPE_TEXTBOOK


def infer_source_type(
    source_id: str | None,
    doc_type: str,
    document_type: str | None = None,
) -> str:
    """Map a text source to the ``source_type`` that ``retrieve()`` filters on.

    The Open Manual of Surgery keeps its own ``source_id``, ``source_family``
    and chunking strategy (``doc_type``), but it is an operative manual and is
    retrieved as a ``textbook``, like the other reference texts.
    """
    source = (source_id or "").strip().lower()
    document = (document_type or "").strip().lower()
    if source == "open_manual_surgery" or doc_type == DOC_TYPE_OPEN_MANUAL:
        return "textbook"
    if doc_type == DOC_TYPE_GUIDELINE or source.endswith("_guidelines"):
        return "guideline"
    if doc_type == DOC_TYPE_CASE:
        return "case_record"
    if doc_type in {DOC_TYPE_TEXTBOOK, DOC_TYPE_ARTICLE}:
        return "textbook"
    if "open manual of surgery" in document:
        return "textbook"
    return "guideline"
MIN_CHUNK_TEXT_LENGTH = 80
_WORD_RE = re.compile(r"\S+")
# Lookbehind split: keeps the sentence-ending punctuation attached to the
# preceding segment instead of consuming it as part of the delimiter.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkingConfig:
    """Parameters controlling the text-chunking strategy (see issue #80)."""

    max_tokens: int = DEFAULT_TARGET_TOKENS
    min_tokens: int = DEFAULT_MIN_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    prepend_breadcrumb: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
        if self.min_tokens < 0 or self.min_tokens >= self.max_tokens:
            raise ValueError("min_tokens must be in [0, max_tokens)")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be in [0, max_tokens)")


DEFAULT_CHUNKING_CONFIG = ChunkingConfig()


def _count_tokens(text: str) -> int:
    """Approximate token count via whitespace splitting."""
    return len(_WORD_RE.findall(text))


def make_chunk_text(breadcrumb: list[str] | None, content: str) -> str:
    """Prepend the breadcrumb path to chunk content (see #80).

    Keeps agent queries (knowledge-need articulations) close in embedding space
    to chunks whose raw content uses document-internal phrasing.  When the
    breadcrumb is empty the content is returned unchanged.
    """
    if not breadcrumb:
        return content
    path = " > ".join(str(part) for part in breadcrumb if part)
    if not path:
        return content
    return f"[{path}]\n\n{content}"


def _split_at_sentence_boundary(
    text: str,
    max_tokens: int,
    *,
    min_tokens: int = 0,
    overlap_tokens: int = 0,
) -> list[str]:
    """Split text into segments near ``max_tokens`` at sentence boundaries.

    - ``min_tokens``: segments below this budget are merged into the previous
      or next segment instead of being emitted standalone.
    - ``overlap_tokens``: each new segment is seeded with the tail
      ``overlap_tokens`` words of the previous segment, preserving
      cross-boundary context for retrieval.
    """
    if _count_tokens(text) <= max_tokens:
        return [text]

    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) <= 1:
        # No sentence boundaries found; split by words as last resort
        words = text.split()
        step = max(1, max_tokens - overlap_tokens)
        segments = []
        for i in range(0, len(words), step):
            segments.append(" ".join(words[i : i + max_tokens]))
        return segments

    segments: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def _overlap_seed() -> tuple[list[str], int]:
        if overlap_tokens <= 0 or not segments:
            return [], 0
        tail_words = segments[-1].split()[-overlap_tokens:]
        if not tail_words:
            return [], 0
        return [" ".join(tail_words)], len(tail_words)

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sent_tokens = _count_tokens(sentence)
        if current_tokens + sent_tokens > max_tokens and current:
            segments.append(" ".join(current))
            seed, seed_tokens = _overlap_seed()
            current = [*seed, sentence]
            current_tokens = seed_tokens + sent_tokens
        else:
            current.append(sentence)
            current_tokens += sent_tokens

    if current:
        segments.append(" ".join(current))

    if min_tokens > 0 and len(segments) > 1:
        merged: list[str] = []
        for seg in segments:
            if merged and _count_tokens(merged[-1]) < min_tokens:
                merged[-1] = f"{merged[-1]} {seg}".strip()
            else:
                merged.append(seg)
        # Trailing short segment -> fold into previous
        if len(merged) > 1 and _count_tokens(merged[-1]) < min_tokens:
            tail = merged.pop()
            merged[-1] = f"{merged[-1]} {tail}".strip()
        segments = merged

    return segments


def _build_table_chunk_text(element: ParsedElement) -> str:
    """Build retrieval text for a table chunk.

    Standard RAG handling: if structured markdown is trustworthy, index caption
    plus markdown. Otherwise index caption plus nearby context and keep the
    exported image for downstream visual handling.
    """
    parts: list[str] = []
    if element.caption:
        parts.append(element.caption)

    if element.table_markdown:
        parts.append(element.table_markdown)
    else:
        if element.context_before:
            parts.append(element.context_before)
        if element.context_after:
            parts.append(element.context_after)

    if not parts:
        parts.append("(table image without caption)")
    return "\n\n".join(parts)


@dataclass
class _HeadingState:
    """Tracks the current heading stack for breadcrumb construction."""

    stack: list[tuple[int, str]] = field(default_factory=list)

    def update(self, level: int, text: str) -> None:
        """Push a heading, popping deeper or equal levels first."""
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, text))

    @property
    def breadcrumb(self) -> list[str]:
        return [text for _, text in self.stack]

    @property
    def current_heading(self) -> str | None:
        return self.stack[-1][1] if self.stack else None

    @property
    def current_level(self) -> int:
        return self.stack[-1][0] if self.stack else 0

    @property
    def section_path(self) -> list[str]:
        return list(self.breadcrumb)


def _normalize_for_title_match(text: str) -> str:
    """Normalize text for title comparison (lowercase, collapsed whitespace)."""
    return re.sub(r"\s+", " ", text.strip().lower())


# Detects the opening of a clinical-guideline recommendation statement.
# Covers SAGES / TG18 / WSES / AAO phrasings and GRADE framing.
_RECOMMENDATION_RE = re.compile(
    r"(?ix)^\s*(?:"
    r"recommendation\s*[:\.\u2013\u2014-]\s*|"
    r"grade\s*[:\.]\s*|"
    r"(?:strong|weak|conditional)\s+recommendation\b|"
    r"we\s+(?:recommend|suggest)\b|"
    r"the\s+(?:guideline\s+)?panel\s+(?:recommends|suggests)\b|"
    r"it\s+is\s+recommended\s+that\b"
    r")"
)


def _is_recommendation_paragraph(text: str) -> bool:
    """True if ``text`` opens with a recognised recommendation pattern."""
    if not text:
        return False
    head = text.lstrip()[:250]
    return bool(_RECOMMENDATION_RE.match(head))


def _heading_anchored_chunks(
    elements: list[ParsedElement],
    config: ChunkingConfig = DEFAULT_CHUNKING_CONFIG,
    *,
    document_title: str | None = None,
) -> list[dict]:
    """Convert parsed elements into heading-anchored chunks.

    Parameters
    ----------
    elements : list[ParsedElement]
        Ordered elements from parse_document (stage 1).
    config : ChunkingConfig
        Token budgets (``max_tokens``, ``min_tokens``, ``overlap_tokens``) and
        breadcrumb policy.
    document_title : str | None
        The document title from article_record.json.  When set, any heading
        element whose normalized text matches this title is consumed (the text
        buffer is flushed to maintain clean boundaries) but NOT pushed onto the
        heading stack.  This keeps breadcrumb and section_path free of
        document-level metadata -- see module docstring for rationale.

    Algorithm:
    1. Walk elements maintaining a heading stack -> breadcrumb
    2. Accumulate text elements under current heading -> buffer
    3. When buffer exceeds ``config.max_tokens``, split at sentence boundary
       with ``config.overlap_tokens`` word carry-over
    4. Segments shorter than ``config.min_tokens`` are merged into neighbours
    5. Tables -> standalone chunk, never split
    6. Figures -> standalone chunk with caption+context
    7. Heading change or end -> flush buffer
    8. Title headings flush the buffer but are excluded from the heading stack
    """
    heading_state = _HeadingState()
    chunks: list[dict] = []
    text_buffer: list[str] = []
    buffer_tokens = 0
    buffer_start_page = 1
    normalized_title = _normalize_for_title_match(document_title) if document_title else None

    def _flush_buffer() -> None:
        nonlocal text_buffer, buffer_tokens, buffer_start_page
        if not text_buffer:
            return
        combined = "\n".join(text_buffer)
        segments = _split_at_sentence_boundary(
            combined,
            config.max_tokens,
            min_tokens=config.min_tokens,
            overlap_tokens=config.overlap_tokens,
        )
        for segment in segments:
            if len(segment.strip()) < MIN_CHUNK_TEXT_LENGTH:
                continue
            chunks.append({
                "element_type": "text",
                "text": segment.strip(),
                "page_num": buffer_start_page,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "chunk",
                "chunk_type": "paragraph",
                "parent_id": None,
                "caption": None,
                "table_markdown": None,
                "table_caption": None,
                "image_path": None,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "image_embedding_ready": False,
            })
        text_buffer = []
        buffer_tokens = 0

    for element in elements:
        if element.element_type == "heading":
            # Flush accumulated text before heading change
            _flush_buffer()
            buffer_start_page = element.page_num

            # Title exclusion: consume the heading (buffer flushed above) but
            # do NOT push it onto the heading stack.  The document title is
            # metadata, not a section -- every chunk carries it via the
            # "title" field from article_record.json.
            if (
                normalized_title is not None
                and _normalize_for_title_match(element.text) == normalized_title
            ):
                continue

            heading_state.update(element.heading_level or 1, element.text)

        elif element.element_type == "table":
            # Flush text, then emit table as atomic chunk
            _flush_buffer()
            table_text = _build_table_chunk_text(element)
            chunks.append({
                "element_type": "table",
                "text": table_text,
                "page_num": element.page_num,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "table",
                "chunk_type": "table",
                "parent_id": None,
                "caption": element.caption,
                "table_markdown": element.table_markdown,
                "table_caption": element.caption,
                "image_path": element.image_path,
                "table_extraction_status": element.table_extraction_status,
                "table_extraction_confidence": element.table_extraction_confidence,
                "image_embedding_ready": False,
            })

        elif element.element_type == "figure":
            # Flush text, then emit figure as atomic chunk
            _flush_buffer()
            # Figure text = caption + surrounding context
            fig_parts = []
            if element.caption:
                fig_parts.append(element.caption)
            if element.context_before:
                fig_parts.append(element.context_before)
            if element.context_after:
                fig_parts.append(element.context_after)
            fig_text = "\n".join(fig_parts) if fig_parts else "(figure without caption)"

            chunks.append({
                "element_type": "figure",
                "text": fig_text,
                "page_num": element.page_num,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "figure",
                "chunk_type": "figure",
                "parent_id": None,
                "caption": element.caption,
                "table_markdown": None,
                "table_caption": None,
                "image_path": element.image_path,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "image_embedding_ready": False,
            })

        elif element.element_type in ("text", "list", "formula"):
            if not text_buffer:
                buffer_start_page = element.page_num
            text_buffer.append(element.text)
            buffer_tokens += _count_tokens(element.text)

            if buffer_tokens >= config.max_tokens:
                _flush_buffer()
                buffer_start_page = element.page_num

    # Flush any remaining text
    _flush_buffer()
    return chunks


def _recommendation_atomic_chunks(
    elements: list[ParsedElement],
    config: ChunkingConfig = DEFAULT_CHUNKING_CONFIG,
    *,
    document_title: str | None = None,
) -> list[dict]:
    """Guideline-oriented chunking: recommendation-atomic + rationale linking (#80).

    Behaviour
    ---------
    1. Text paragraphs that match ``_is_recommendation_paragraph`` are emitted as
       atomic chunks (``chunk_type="recommendation"``).  They are **never split
       mid-sentence**, even if the paragraph exceeds ``config.max_tokens``.
    2. The text paragraphs that follow a recommendation *within the same
       section* are bundled into a single ``chunk_type="rationale"`` chunk with
       ``parent_id`` pointing back to the recommendation (resolved post-hoc via
       ``parent_ref``).  The rationale bundle ends at the next recommendation,
       the next heading change, a table/figure boundary, or document end.
    3. Everything else (background, definitions) falls through to
       heading-anchored ``chunk_type="paragraph"`` splitting.
    4. Tables/figures/headings are handled identically to the heading-anchored
       strategy, so parent/child linking stays within text boundaries.
    """
    heading_state = _HeadingState()
    chunks: list[dict] = []
    text_buffer: list[str] = []
    buffer_tokens = 0
    buffer_start_page = 1
    normalized_title = _normalize_for_title_match(document_title) if document_title else None

    # Rationale bundling state: paragraphs that belong to the most recent
    # recommendation in the current section.
    rationale_buffer: list[str] = []
    rationale_start_page = 1
    rationale_parent_ref: str | None = None
    recommendation_counter = 0

    def _flush_buffer() -> None:
        nonlocal text_buffer, buffer_tokens, buffer_start_page
        if not text_buffer:
            return
        combined = "\n".join(text_buffer)
        segments = _split_at_sentence_boundary(
            combined,
            config.max_tokens,
            min_tokens=config.min_tokens,
            overlap_tokens=config.overlap_tokens,
        )
        for segment in segments:
            if len(segment.strip()) < MIN_CHUNK_TEXT_LENGTH:
                continue
            chunks.append({
                "element_type": "text",
                "text": segment.strip(),
                "page_num": buffer_start_page,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "chunk",
                "chunk_type": "paragraph",
                "parent_id": None,
                "caption": None,
                "table_markdown": None,
                "table_caption": None,
                "image_path": None,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "image_embedding_ready": False,
            })
        text_buffer = []
        buffer_tokens = 0

    def _flush_rationale() -> None:
        nonlocal rationale_buffer, rationale_parent_ref, rationale_start_page
        if not rationale_buffer or rationale_parent_ref is None:
            rationale_buffer = []
            rationale_parent_ref = None
            return
        combined = "\n".join(rationale_buffer).strip()
        if len(combined) < MIN_CHUNK_TEXT_LENGTH:
            rationale_buffer = []
            rationale_parent_ref = None
            return
        # Rationale bundles may be long; still split at sentence boundaries so a
        # single overlong evidence block doesn't blow the retrieval budget.
        segments = _split_at_sentence_boundary(
            combined,
            config.max_tokens,
            min_tokens=config.min_tokens,
            overlap_tokens=config.overlap_tokens,
        )
        for segment in segments:
            if len(segment.strip()) < MIN_CHUNK_TEXT_LENGTH:
                continue
            chunks.append({
                "element_type": "text",
                "text": segment.strip(),
                "page_num": rationale_start_page,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "chunk",
                "chunk_type": "rationale",
                "parent_id": rationale_parent_ref,
                "caption": None,
                "table_markdown": None,
                "table_caption": None,
                "image_path": None,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "image_embedding_ready": False,
            })
        rationale_buffer = []
        rationale_parent_ref = None

    def _flush_all() -> None:
        _flush_rationale()
        _flush_buffer()

    def _emit_recommendation(text: str, page: int) -> str:
        """Emit an atomic recommendation chunk and return its parent_ref slug."""
        nonlocal recommendation_counter
        recommendation_counter += 1
        ref = f"__ref__rec_{recommendation_counter:04d}"
        chunks.append({
            "element_type": "text",
            "text": text.strip(),
            "page_num": page,
            "section_heading": heading_state.current_heading,
            "section_path": heading_state.section_path,
            "section_level": heading_state.current_level,
            "breadcrumb": heading_state.breadcrumb,
            "granularity": "chunk",
            "chunk_type": "recommendation",
            "parent_id": None,
            "parent_ref": ref,
            "caption": None,
            "table_markdown": None,
            "table_caption": None,
            "image_path": None,
            "table_extraction_status": None,
            "table_extraction_confidence": None,
            "image_embedding_ready": False,
        })
        return ref

    for element in elements:
        if element.element_type == "heading":
            _flush_all()
            buffer_start_page = element.page_num

            if (
                normalized_title is not None
                and _normalize_for_title_match(element.text) == normalized_title
            ):
                continue

            heading_state.update(element.heading_level or 1, element.text)

        elif element.element_type == "table":
            _flush_all()
            table_text = _build_table_chunk_text(element)
            chunks.append({
                "element_type": "table",
                "text": table_text,
                "page_num": element.page_num,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "table",
                "chunk_type": "table",
                "parent_id": None,
                "caption": element.caption,
                "table_markdown": element.table_markdown,
                "table_caption": element.caption,
                "image_path": element.image_path,
                "table_extraction_status": element.table_extraction_status,
                "table_extraction_confidence": element.table_extraction_confidence,
                "image_embedding_ready": False,
            })

        elif element.element_type == "figure":
            _flush_all()
            fig_parts = []
            if element.caption:
                fig_parts.append(element.caption)
            if element.context_before:
                fig_parts.append(element.context_before)
            if element.context_after:
                fig_parts.append(element.context_after)
            fig_text = "\n".join(fig_parts) if fig_parts else "(figure without caption)"
            chunks.append({
                "element_type": "figure",
                "text": fig_text,
                "page_num": element.page_num,
                "section_heading": heading_state.current_heading,
                "section_path": heading_state.section_path,
                "section_level": heading_state.current_level,
                "breadcrumb": heading_state.breadcrumb,
                "granularity": "figure",
                "chunk_type": "figure",
                "parent_id": None,
                "caption": element.caption,
                "table_markdown": None,
                "table_caption": None,
                "image_path": element.image_path,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "image_embedding_ready": False,
            })

        elif element.element_type in ("text", "list", "formula"):
            if _is_recommendation_paragraph(element.text):
                # A recommendation resets both buffers: any pending plain text
                # belongs before the recommendation, and any pending rationale
                # belongs to the *previous* recommendation.
                _flush_all()
                rationale_parent_ref = _emit_recommendation(element.text, element.page_num)
                rationale_start_page = element.page_num
                continue

            if rationale_parent_ref is not None:
                # Bundle post-recommendation paragraphs into a rationale chunk.
                if not rationale_buffer:
                    rationale_start_page = element.page_num
                rationale_buffer.append(element.text)
                # Rationale never merges with plain buffer; cap its size so a
                # runaway section doesn't produce a single giant rationale.
                if sum(_count_tokens(t) for t in rationale_buffer) >= config.max_tokens * 4:
                    _flush_rationale()
                continue

            # Ordinary text paragraph.
            if not text_buffer:
                buffer_start_page = element.page_num
            text_buffer.append(element.text)
            buffer_tokens += _count_tokens(element.text)
            if buffer_tokens >= config.max_tokens:
                _flush_buffer()
                buffer_start_page = element.page_num

    _flush_all()
    return chunks


# IMRAD / StatPearls section policy (#80).  Headings are normalised (lowercased,
# whitespace-collapsed) before lookup so Docling variants like "Clinical
# Signifi cance" still bucket correctly.  The three buckets are:
#   - "skip":    bibliography / UI cruft; dropped entirely
#   - "high":    preserved as 1-2 chunks per section (relaxed token budget)
#   - "medium":  standard heading-anchored splitting (default if unmatched)
_IMRAD_SKIP_PATTERNS = (
    r"^references?$",
    r"^bibliography$",
    r"^review questions$",
    r"^figures?$",
    r"^copyright\b.*",
    r"^affi?\s?liations?$",
    r"^disclosures?$",
    r"^acknowledg(e)?ments?$",
    r"^funding$",
    r"^conflicts? of interest$",
    r"^\s*q\s*$",
    r"^continuing education activity$",
)
_IMRAD_HIGH_PATTERNS = (
    r"^abstract$",
    r"^summary$",
    r"^introduction$",
    r"^background$",
    r"^conclusions?$",
    r"^clinical signifi\s?cance$",
    r"^enhancing healthcare team outcomes?$",
    r"^overview$",
)
_IMRAD_SKIP_RE = re.compile("|".join(_IMRAD_SKIP_PATTERNS), re.IGNORECASE)
_IMRAD_HIGH_RE = re.compile("|".join(_IMRAD_HIGH_PATTERNS), re.IGNORECASE)


def _imrad_section_policy(heading: str | None) -> str:
    """Classify a top-level section heading into ``skip`` | ``high`` | ``medium``."""
    if not heading:
        return "medium"
    normalized = re.sub(r"\s+", " ", heading.strip().lower())
    if _IMRAD_SKIP_RE.match(normalized):
        return "skip"
    if _IMRAD_HIGH_RE.match(normalized):
        return "high"
    return "medium"


def _imrad_chunks(
    elements: list[ParsedElement],
    config: ChunkingConfig = DEFAULT_CHUNKING_CONFIG,
    *,
    document_title: str | None = None,
) -> list[dict]:
    """Article-oriented chunking: IMRAD + StatPearls section routing (#80).

    - Sections recognised as bibliography / UI cruft are dropped entirely.
    - Sections recognised as high-value (Intro, Conclusion, Clinical
      Significance, ...) are chunked with a relaxed token budget so short dense
      sections do not get fragmented.
    - Everything else falls through to heading-anchored behaviour.

    The policy is applied per *top-level section*, not per heading level — i.e.
    ``section_path[0]`` determines the bucket for the current element.  This
    matches how StatPearls articles expose a flat H1 list (Introduction,
    Structure and Function, ...) and how PMC IMRAD places Methods/Results as
    top-level headings.
    """
    high_budget = max(
        config.max_tokens,
        int(round(config.max_tokens * 1.5)),
    )
    high_config = ChunkingConfig(
        max_tokens=high_budget,
        min_tokens=min(config.min_tokens, high_budget - 1),
        overlap_tokens=min(config.overlap_tokens, high_budget - 1),
        prepend_breadcrumb=config.prepend_breadcrumb,
    )

    # Walk elements maintaining a "current policy" that updates every time we
    # cross a heading matched by the skip/high classifier.  ``skip`` regions
    # drop content outright; ``high`` regions use the relaxed budget; default
    # regions inherit the caller's config.  This sidesteps the level-guessing
    # fragility of top-level section grouping -- documents can mix H1 and H2
    # arbitrarily (StatPearls has trailing H1 "Figures" blocks after an H2
    # body) without breaking the filter.
    normalized_title = _normalize_for_title_match(document_title) if document_title else None

    grouped: list[tuple[str, list[ParsedElement]]] = []
    current_policy = "medium"
    current_elements: list[ParsedElement] = []

    def _flush_group() -> None:
        nonlocal current_elements
        if current_elements:
            grouped.append((current_policy, current_elements))
            current_elements = []

    for element in elements:
        if element.element_type == "heading":
            text = element.text or ""
            is_title_heading = (
                normalized_title is not None
                and _normalize_for_title_match(text) == normalized_title
            )
            policy_override = (
                None if is_title_heading else _imrad_section_policy(text)
            )
            if policy_override == "skip":
                _flush_group()
                current_policy = "skip"
                continue
            if policy_override == "high":
                _flush_group()
                current_policy = "high"
                current_elements.append(element)
                continue
            if policy_override == "medium":
                _flush_group()
                current_policy = "medium"
                current_elements.append(element)
                continue
            # Title heading or deeper heading without a policy reset -- keep
            # it under the current bucket so nested subheadings contribute to
            # the breadcrumb stack inside _heading_anchored_chunks.
            if current_policy != "skip":
                current_elements.append(element)
            continue

        if current_policy == "skip":
            continue
        current_elements.append(element)

    _flush_group()

    chunks: list[dict] = []
    for policy, section_elements in grouped:
        if policy == "skip":
            continue
        section_config = high_config if policy == "high" else config
        chunks.extend(
            _heading_anchored_chunks(
                section_elements,
                section_config,
                document_title=document_title,
            )
        )
    return chunks


def _resolve_config(
    config: ChunkingConfig | None,
    target_tokens: int | None,
) -> ChunkingConfig:
    """Back-compat shim: accept either an explicit config or a legacy target_tokens."""
    if config is not None and target_tokens is not None:
        raise ValueError("Pass either config= or target_tokens=, not both.")
    if config is not None:
        return config
    if target_tokens is not None:
        return ChunkingConfig(max_tokens=target_tokens)
    return DEFAULT_CHUNKING_CONFIG


# Strategy dispatcher (#80).  The signature is:
#   strategy(elements, config, *, document_title) -> list[dict]
# Additional doc-type-specific strategies (recommendation-atomic for guidelines,
# IMRAD for articles) are registered here as they come online.  Until then,
# heading-anchored chunking is the default for every doc_type -- which
# matches today's behaviour and keeps the dispatcher free of regressions.
_STRATEGIES: dict[str, Any] = {
    DOC_TYPE_GUIDELINE: _recommendation_atomic_chunks,
    DOC_TYPE_TEXTBOOK: _heading_anchored_chunks,
    DOC_TYPE_ARTICLE: _imrad_chunks,
    DOC_TYPE_OPEN_MANUAL: _heading_anchored_chunks,
}


def _select_strategy(doc_type: str):
    return _STRATEGIES.get(doc_type, _heading_anchored_chunks)


def build_items_from_parsed_elements(
    elements: list[ParsedElement],
    *,
    source_id: str,
    entry_id: str,
    record: dict,
    target_tokens: int | None = None,
    config: ChunkingConfig | None = None,
) -> list[dict]:
    """Convert parsed elements plus document metadata into chunk items.

    Routes ``elements`` to a chunking strategy selected by ``doc_type``
    (derived from ``source_id`` + ``record['document_type']``).
    """
    resolved = _resolve_config(config, target_tokens)
    doc_type = infer_doc_type(source_id, record.get("document_type"))
    strategy = _select_strategy(doc_type)
    raw_chunks = strategy(
        elements,
        resolved,
        document_title=record.get("title"),
    )
    total_pages = max((el.page_num for el in elements), default=1) if elements else 1

    items: list[dict] = []
    for chunk_idx, chunk in enumerate(raw_chunks):
        item_id = f"{source_id}__{entry_id}__ch{chunk_idx:04d}"
        caption = chunk.get("caption")
        element_type = str(chunk.get("element_type") or "text")
        item = {
            "item_id": item_id,
            "entry_id": entry_id,
            "source_id": source_id,
            "source_type": infer_source_type(source_id, doc_type, record.get("document_type")),
            "source_family": record.get("source_family"),
            "document_type": record.get("document_type"),
            "doc_type": doc_type,
            "knowledge_type": None,
            "procedure": record.get("procedure") or [],
            "tier": record.get("tier", 2),
            "license": record.get("license"),
            "source_url": record.get("source_url"),
            "text_source_url": record.get("text_source_url"),
            "license_url": record.get("license_url"),
            "license_note": record.get("license_note"),
            "attribution": record.get("attribution"),
            "upstream_repo": record.get("upstream_repo"),
            "upstream_path": record.get("upstream_path"),
            "upstream_text_path": record.get("upstream_text_path"),
            "source_collection": record.get("source_collection"),
            "original_filename": record.get("original_filename"),
            "accessed_at": record.get("accessed_at"),
            "title": record.get("title"),
            "doi": record.get("doi"),
            "pmid": record.get("pmid"),
            "year": record.get("year"),
            "page_num": chunk["page_num"],
            "total_pages": total_pages,
            "section_heading": chunk["section_heading"],
            "section_path": chunk["section_path"],
            "section_level": chunk["section_level"],
            "breadcrumb": chunk["breadcrumb"],
            "element_type": element_type,
            "caption": caption,
            "image_path": chunk["image_path"],
            "image_embedding_ready": chunk["image_embedding_ready"],
            "table_markdown": chunk["table_markdown"],
            "table_caption": (
                chunk.get("table_caption")
                if element_type == "table"
                else None
            ),
            "table_extraction_status": chunk["table_extraction_status"],
            "table_extraction_confidence": chunk["table_extraction_confidence"],
            "granularity": chunk["granularity"],
            "chunk_type": chunk.get("chunk_type", "paragraph"),
            "parent_id": chunk.get("parent_id"),
            "text": chunk["text"],
        }
        # Carry the strategy-level parent_ref through so _resolve_parent_ids can
        # map it to the assigned item_id; popped before serialisation.
        if "parent_ref" in chunk:
            item["parent_ref"] = chunk["parent_ref"]
        items.append(item)

    # Resolve parent_id slugs emitted by strategies into final item_ids.
    _resolve_parent_ids(items)
    return items


def _resolve_parent_ids(items: list[dict]) -> None:
    """Map strategy-level ``parent_ref`` slugs to final ``item_id`` values.

    Strategies may emit ``parent_id`` as either ``None``, an already-final
    ``item_id``, or a slug of the form ``"__ref__<slug>"`` that pairs with a
    ``parent_ref`` field on the parent chunk.  Resolving post-hoc keeps the
    strategy functions independent of item_id assignment.
    """
    by_ref: dict[str, str] = {}
    for item in items:
        ref = item.pop("parent_ref", None)
        if ref:
            by_ref[ref] = item["item_id"]
    for item in items:
        pid = item.get("parent_id")
        if isinstance(pid, str) and pid.startswith("__ref__"):
            item["parent_id"] = by_ref.get(pid)


def chunk_document(
    entry_dir: str | Path,
    source_id: str,
    *,
    target_tokens: int | None = None,
    config: ChunkingConfig | None = None,
    figure_output_dir: str | Path | None = None,
) -> list[dict]:
    """Parse and chunk one guideline PDF (stages 1+2 combined).

    Reads article_record.json from entry_dir, parses the PDF via Docling,
    and returns heading-anchored chunks with full metadata.

    The document title from article_record.json is passed to the chunker so
    that the title heading is excluded from breadcrumb/section_path (see
    module docstring for the title-handling policy rationale).

    Raises ImportError if Docling is not installed (no silent fallback).
    Returns empty list if PDF missing or unreadable.
    """
    from surgagent.knowledge_base.ingest.parse_pdf import parse_document

    entry_dir = Path(entry_dir)
    record_path = entry_dir / "article_record.json"
    if not record_path.exists():
        return []

    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not record.get("pdf_available"):
        return []

    pdf_path = entry_dir / "content.pdf"
    if not pdf_path.exists():
        return []

    entry_id = record.get("entry_id", entry_dir.name)

    try:
        elements = parse_document(pdf_path, output_dir=figure_output_dir)
    except ImportError as exc:
        raise ImportError(
            f"Docling is required for v1 guideline PDF parsing but is not installed. "
            f"Install it with:  pip install docling\n"
            f"Failed on: {entry_dir.name}"
        ) from exc
    except Exception as exc:
        print(f"  [!] Failed to parse {pdf_path.name}: {exc}")
        return []

    return build_items_from_parsed_elements(
        elements,
        source_id=source_id,
        entry_id=entry_id,
        record=record,
        target_tokens=target_tokens,
        config=config,
    )


def run_chunking(
    source_dirs: list[str] | None = None,
    output_path: str = "derived/guidelines/page_items.jsonl",
    *,
    target_tokens: int | None = None,
    config: ChunkingConfig | None = None,
    figure_output_dir: str | Path | None = None,
) -> list[dict]:
    """Process all guideline PDFs from given source directories.

    Returns the full list of items written.
    """
    if source_dirs is None:
        source_dirs = [f"sources/{s}" for s in DEFAULT_SOURCES]

    out_path = resolve_pipeline_path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from surgagent.knowledge_base.ingest.parse_pdf import ensure_docling_artifacts, pdf_needs_ocr

    pdf_paths: list[Path] = []
    for source_dir_str in source_dirs:
        source_root = resolve_pipeline_path(source_dir_str)
        if not source_root.exists():
            continue
        for entry_dir in sorted(d for d in source_root.iterdir() if d.is_dir()):
            pdf_path = entry_dir / "content.pdf"
            if pdf_path.exists():
                pdf_paths.append(pdf_path)

    if pdf_paths:
        include_ocr = any(pdf_needs_ocr(pdf_path) for pdf_path in pdf_paths)
        try:
            ensure_docling_artifacts(include_ocr=include_ocr)
        except Exception as exc:
            print(f"  [!] Docling preflight unavailable, continuing with auto-download/global cache: {exc}")

    all_items: list[dict] = []
    stats: dict[str, dict] = {}

    for source_dir_str in source_dirs:
        source_root = resolve_pipeline_path(source_dir_str)
        if not source_root.exists():
            print(f"  [!] Source directory not found: {source_root}")
            continue

        source_id = source_root.name
        entry_dirs = sorted(
            d for d in source_root.iterdir()
            if d.is_dir() and (d / "article_record.json").exists()
        )

        source_stats = {"docs": 0, "chunks": 0, "skipped": 0}

        print(f"\n{'=' * 60}")
        print(f"Source: {source_id}  ({len(entry_dirs)} entries)")
        print(f"{'=' * 60}")

        for entry_dir in entry_dirs:
            fig_dir = Path(figure_output_dir) / source_id / entry_dir.name if figure_output_dir else None
            items = chunk_document(
                entry_dir,
                source_id,
                target_tokens=target_tokens,
                config=config,
                figure_output_dir=fig_dir,
            )

            if items:
                all_items.extend(items)
                source_stats["docs"] += 1
                source_stats["chunks"] += len(items)

                # Show element type breakdown
                type_counts = Counter(it["element_type"] for it in items)
                type_summary = ", ".join(
                    f"{count} {etype}" for etype, count in type_counts.most_common()
                )
                print(
                    f"  {entry_dir.name[:50]:<50} "
                    f"{len(items):>3} chunks  [{type_summary}]"
                )
            else:
                source_stats["skipped"] += 1

        stats[source_id] = source_stats

    # Write output
    with out_path.open("w", encoding="utf-8") as fh:
        for item in all_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    total_docs = 0
    total_chunks = 0
    for source_id, s in stats.items():
        print(
            f"  {source_id:<25} {s['docs']:>3} docs  "
            f"{s['chunks']:>5} chunks  ({s['skipped']} skipped)"
        )
        total_docs += s["docs"]
        total_chunks += s["chunks"]

    print(f"  {'TOTAL':<25} {total_docs:>3} docs  {total_chunks:>5} chunks")
    print(f"\nOutput: {out_path}")

    # Breadcrumb distribution
    breadcrumb_counts: Counter[str] = Counter()
    for item in all_items:
        if item.get("breadcrumb"):
            top = item["breadcrumb"][0]
            breadcrumb_counts[top] += 1

    if breadcrumb_counts:
        print(f"\nTop-level sections (across all docs):")
        for section, count in breadcrumb_counts.most_common(15):
            print(f"  {section[:50]:<50} {count:>4} chunks")

    return all_items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Heading-anchored chunking of guideline PDFs via Docling."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Source directory names under sources/ (default: all 3 guideline sets)",
    )
    parser.add_argument(
        "--output",
        default="derived/guidelines/page_items.jsonl",
        help="Output path for page_items.jsonl",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_TARGET_TOKENS,
        help=f"Max tokens per text chunk (default: {DEFAULT_TARGET_TOKENS}).",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help=f"Min tokens per text chunk; shorter segments are merged (default: {DEFAULT_MIN_TOKENS}).",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=DEFAULT_OVERLAP_TOKENS,
        help=f"Overlap tokens carried to the next chunk (default: {DEFAULT_OVERLAP_TOKENS}).",
    )
    args = parser.parse_args()

    source_dirs = None
    if args.sources:
        source_dirs = [f"sources/{s}" for s in args.sources]

    items = run_chunking(
        source_dirs=source_dirs,
        output_path=args.output,
        config=ChunkingConfig(
            max_tokens=args.max_tokens,
            min_tokens=args.min_tokens,
            overlap_tokens=args.overlap_tokens,
        ),
    )
    print(f"\nDone. {len(items)} chunks written.")
