"""File-backed ingest pipeline for KnowledgeUnit generation."""

from __future__ import annotations

import json
import math
import re

import numpy as np
from collections import Counter
from pathlib import Path
from typing import Any

from surgagent.knowledge_base.surgknow import (
    CaseContent,
    Granularity,
    KnowledgeType,
    KnowledgeUnit,
    Modality,
    SourceType,
    TextContent,
    VECTOR_TEXT,
    VideoContent,
    make_unit_id,
)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "into",
    "while",
    "were",
    "was",
    "are",
    "is",
    "of",
    "to",
    "in",
    "on",
    "a",
    "an",
}


def _find_embeddings(chunk_path: Path) -> dict[str, np.ndarray] | None:
    """Return a dict of arrays from the paired .npz if it exists, else None.

    Convention: chunks/.../foo.jsonl -> embeddings/.../foo.npz
    Arrays are loaded eagerly so the file handle is closed immediately.
    """
    parts = chunk_path.resolve().parts
    try:
        idx = next(i for i, p in enumerate(parts) if p == "chunks")
    except StopIteration:
        return None
    emb_path = Path(*parts[:idx], "embeddings", *parts[idx + 1:]).with_suffix(".npz")
    if not emb_path.exists():
        return None
    with np.load(emb_path) as npz:
        return {k: npz[k] for k in npz.files}


def ingest_seed_corpus(min_per_source: int = 52) -> list[KnowledgeUnit]:
    """Return a deterministic synthetic pilot corpus for local tests/dev."""
    from surgagent.knowledge_base.pilot.build_pilot import generate_synthetic_units

    return generate_synthetic_units(min_per_source=min_per_source)


def ingest_from_source(
    source_path: str | Path,
    source_type: str | SourceType,
    metadata: dict[str, Any] | None = None,
) -> list[KnowledgeUnit]:
    """Backwards-compatible alias to :func:`ingest_source`."""
    return ingest_source(source_path=source_path, source_type=source_type, metadata=metadata)


def ingest_source(
    source_path: str | Path,
    source_type: str | SourceType,
    metadata: dict[str, Any] | None,
) -> list[KnowledgeUnit]:
    """Ingest one source payload into KnowledgeUnits."""
    meta = dict(metadata or {})
    st = _coerce_source_type(source_type)
    path = Path(source_path)

    if st in {SourceType.GUIDELINE, SourceType.TEXTBOOK}:
        return _ingest_pdf(path, st, meta)
    if st == SourceType.TUTORIAL_VIDEO:
        return _ingest_tutorial_jsonl(path, st, meta)
    if st == SourceType.CASE_RECORD:
        return _ingest_case_jsonl(path, st, meta)
    raise ValueError(f"Unsupported source_type: {source_type}")


def _ingest_pdf(path: Path, source_type: SourceType, metadata: dict[str, Any]) -> list[KnowledgeUnit]:
    pages_text = _extract_pdf_text(path)
    paragraphs = []
    for page_text in pages_text:
        pieces = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        paragraphs.extend(pieces)
    if not paragraphs:
        return []

    paragraph_chunks: list[str] = []
    for paragraph in paragraphs:
        paragraph_chunks.extend(_chunk_text(paragraph, chunk_tokens=300, overlap_tokens=50))
    if not paragraph_chunks:
        return []

    keywords_per_chunk = _top_tfidf_terms(paragraph_chunks, top_k=15)
    units: list[KnowledgeUnit] = []
    for chunk, keywords in zip(paragraph_chunks, keywords_per_chunk):
        procedure = _infer_procedure(chunk, metadata)
        phase = _infer_phase(chunk, metadata)
        ktype = _resolve_knowledge_type(
            source_type=source_type,
            text=chunk,
            metadata=metadata,
            default=KnowledgeType.DECLARATIVE,
        )
        unit = KnowledgeUnit(
            id=make_unit_id(),
            source_type=source_type,
            modality=Modality.TEXT,
            knowledge_type=ktype,
            procedure=procedure,
            phase=phase,
            granularity=Granularity.PARAGRAPH,
            parent_id=None,
            summary=_truncate_words(chunk, 150),
            content=TextContent(raw=chunk, html=f"<p>{chunk}</p>"),
            keywords=keywords,
        )
        _attach_quality(unit, metadata)
        units.append(unit)
    return units


def _ingest_tutorial_jsonl(
    path: Path,
    source_type: SourceType,
    metadata: dict[str, Any],
) -> list[KnowledgeUnit]:
    rows = _read_jsonl(path)
    if not rows:
        return []
    embeddings = _find_embeddings(path)
    texts = [str(row.get("transcript", "")) for row in rows]
    keywords_per_row = _top_tfidf_terms(texts, top_k=15)
    units: list[KnowledgeUnit] = []
    for i, (row, keywords) in enumerate(zip(rows, keywords_per_row)):
        transcript = str(row.get("transcript", ""))
        procedure = _infer_procedure(transcript, metadata, row)
        phase = _infer_phase(transcript, metadata, row)
        ktype = _resolve_knowledge_type(
            source_type=source_type,
            text=transcript,
            metadata={**metadata, **row},
            default=KnowledgeType.PROCEDURAL,
        )
        content = VideoContent(
            url=str(row.get("url", "")),
            start_sec=float(row.get("start_sec", 0.0)),
            end_sec=float(row.get("end_sec", 0.0)),
            transcript=transcript,
            frame_ids=[str(fid) for fid in row.get("frame_ids", [])],
        )
        unit = KnowledgeUnit(
            id=make_unit_id(),
            source_type=source_type,
            modality=Modality.VIDEO_SEGMENT,
            knowledge_type=ktype,
            procedure=procedure,
            phase=phase,
            granularity=Granularity.VIDEO_CLIP,
            parent_id=None,
            summary=_truncate_words(transcript, 150),
            content=content,
            keywords=keywords,
        )
        if embeddings is not None:
            if "text" in embeddings:
                unit.embedding[VECTOR_TEXT] = np.asarray(
                    embeddings["text"][i], dtype=np.float32
                )
            if "image" in embeddings:
                unit.image_embedding = embeddings["image"][i]
        _attach_quality(unit, metadata, row)
        units.append(unit)
    return units


def _ingest_annotation_rows(
    rows: list[dict[str, Any]],
    source_type: SourceType,
    metadata: dict[str, Any],
    embeddings: Any = None,
) -> list[KnowledgeUnit]:
    """Ingest dataset annotation records (VideoContent format) as CASE_RECORD units.

    Records come from build_dataset_chunks.py and carry url/transcript/frame_ids
    rather than the procedure/phase_sequence/instrument_log of a classic case record.
    Each record represents a deduplicated interval of consecutive identical labels.
    """
    texts = [str(row.get("transcript", "")) for row in rows]
    keywords_per_row = _top_tfidf_terms(texts, top_k=15)
    units: list[KnowledgeUnit] = []
    for i, (row, keywords) in enumerate(zip(rows, keywords_per_row)):
        transcript = str(row.get("transcript", ""))
        procedure = _infer_procedure(transcript, metadata, row)
        phase = _infer_phase(transcript, metadata, row)
        content = VideoContent(
            url=str(row.get("url", "")),
            start_sec=float(row.get("start_sec", 0.0)),
            end_sec=float(row.get("end_sec", 0.0)),
            transcript=transcript,
            frame_ids=[str(fid) for fid in row.get("frame_ids", [])],
        )
        unit = KnowledgeUnit(
            id=make_unit_id(),
            source_type=source_type,
            modality=Modality.VIDEO_SEGMENT,
            knowledge_type=KnowledgeType.CONDITIONAL,
            procedure=procedure,
            phase=phase,
            granularity=Granularity.VIDEO_CLIP,
            parent_id=None,
            summary=_truncate_words(transcript, 150),
            content=content,
            keywords=keywords,
        )
        if embeddings is not None:
            if "text" in embeddings:
                unit.embedding[VECTOR_TEXT] = np.asarray(
                    embeddings["text"][i], dtype=np.float32
                )
            if "image" in embeddings:
                unit.image_embedding = embeddings["image"][i]
        _attach_quality(unit, metadata, row)
        units.append(unit)
    return units


def _ingest_case_jsonl(
    path: Path,
    source_type: SourceType,
    metadata: dict[str, Any],
) -> list[KnowledgeUnit]:
    rows = _read_jsonl(path)
    if not rows:
        return []
    # Annotation records produced by build_dataset_chunks carry VideoContent fields.
    if "url" in rows[0]:
        return _ingest_annotation_rows(rows, source_type, metadata, _find_embeddings(path))
    units: list[KnowledgeUnit] = []
    for row in rows:
        phase_sequence = [str(p) for p in row.get("phase_sequence", [])]
        instrument_log = [str(i) for i in row.get("instrument_log", [])]
        outcome = str(row.get("outcome", ""))
        procedure_field = str(row.get("procedure", "")).strip()
        summary_source = " ".join(
            [
                procedure_field,
                " ".join(phase_sequence),
                " ".join(instrument_log),
                outcome,
            ]
        )
        procedure = _infer_procedure(summary_source, metadata, row)
        phase = _infer_phase(summary_source, metadata, row)
        ktype = _resolve_knowledge_type(
            source_type=source_type,
            text=summary_source,
            metadata={**metadata, **row},
            default=KnowledgeType.CONDITIONAL,
        )
        content = CaseContent(
            procedure=procedure_field or procedure[0],
            phase_sequence=phase_sequence,
            instrument_log=instrument_log,
            outcome=outcome,
            complication_flag=bool(row.get("complication_flag", False)),
        )
        keywords = _top_terms(summary_source, top_k=15)
        unit = KnowledgeUnit(
            id=make_unit_id(),
            source_type=source_type,
            modality=Modality.TEXT,
            knowledge_type=ktype,
            procedure=procedure,
            phase=phase,
            granularity=Granularity.CASE,
            parent_id=None,
            summary=_truncate_words(summary_source, 150),
            content=content,
            keywords=keywords,
        )
        _attach_quality(unit, metadata, row)
        units.append(unit)
    return units


def _extract_pdf_text(path: Path) -> list[str]:
    paths = []
    if path.is_dir():
        paths = sorted(path.rglob("*.pdf"))
    elif path.suffix.lower() == ".pdf":
        paths = [path]
    else:
        raise ValueError(f"Expected .pdf file or directory, got: {path}")

    pages: list[str] = []
    try:
        import pdfplumber  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError("pdfplumber is required for PDF ingest.") from exc

    for pdf_path in paths:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(text)
    return pages


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected .jsonl input, got: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _chunk_text(text: str, chunk_tokens: int, overlap_tokens: int) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) <= chunk_tokens:
        return [" ".join(tokens)]
    step = max(1, chunk_tokens - overlap_tokens)
    chunks: list[str] = []
    for start in range(0, len(tokens), step):
        part = tokens[start : start + chunk_tokens]
        if not part:
            continue
        chunks.append(" ".join(part))
        if start + chunk_tokens >= len(tokens):
            break
    return chunks


def _truncate_words(text: str, n_words: int) -> str:
    words = text.split()
    return " ".join(words[:n_words])


def _top_tfidf_terms(texts: list[str], top_k: int) -> list[list[str]]:
    token_docs = [_clean_tokens(text) for text in texts]
    doc_freq: Counter[str] = Counter()
    for doc in token_docs:
        doc_freq.update(set(doc))
    n_docs = max(1, len(token_docs))
    results: list[list[str]] = []
    for doc in token_docs:
        tf = Counter(doc)
        scores: dict[str, float] = {}
        for tok, freq in tf.items():
            idf = math.log((n_docs + 1.0) / (1.0 + doc_freq[tok])) + 1.0
            scores[tok] = float(freq) * idf
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        results.append([tok for tok, _ in ranked[:top_k]])
    return results


def _top_terms(text: str, top_k: int) -> list[str]:
    tokens = _clean_tokens(text)
    counts = Counter(tokens)
    return [tok for tok, _ in counts.most_common(top_k)]


def _clean_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 2]


def _infer_procedure(text: str, metadata: dict[str, Any], row: dict[str, Any] | None = None) -> list[str]:
    if row and row.get("procedure"):
        return [str(row["procedure"]).lower()]
    if metadata.get("procedure"):
        return [str(metadata["procedure"]).lower()]
    low = text.lower()
    if "cholecyst" in low:
        return ["cholecystectomy"]
    return ["unknown"]


def _infer_phase(
    text: str,
    metadata: dict[str, Any],
    row: dict[str, Any] | None = None,
) -> list[str]:
    if row and row.get("phase"):
        value = row["phase"]
        if isinstance(value, list):
            return [str(v).lower() for v in value]
        return [str(value).lower()]
    if metadata.get("phase"):
        value = metadata["phase"]
        if isinstance(value, list):
            return [str(v).lower() for v in value]
        return [str(value).lower()]

    low = text.lower()
    guesses = []
    if "dissection" in low:
        guesses.append("dissection")
    if "clipping" in low:
        guesses.append("clipping cutting")
    if "closure" in low:
        guesses.append("closure")
    return guesses


def _resolve_knowledge_type(
    source_type: SourceType,
    text: str,
    metadata: dict[str, Any],
    default: KnowledgeType,
) -> KnowledgeType:
    explicit = metadata.get("knowledge_type")
    if explicit:
        return KnowledgeType(str(explicit))
    return _auto_classify_knowledge_type(source_type=source_type, text=text, default=default)


def _auto_classify_knowledge_type(
    source_type: SourceType,
    text: str,
    default: KnowledgeType,
) -> KnowledgeType:
    low = text.lower()
    if source_type == SourceType.CASE_RECORD:
        return KnowledgeType.CONDITIONAL
    if source_type == SourceType.TUTORIAL_VIDEO:
        return KnowledgeType.PROCEDURAL
    conditional_markers = ("if ", "unless ", "when ", "complication", "risk")
    if any(marker in low for marker in conditional_markers):
        return KnowledgeType.CONDITIONAL
    procedural_markers = ("step", "dissection", "clip", "approach", "technique")
    if any(marker in low for marker in procedural_markers):
        return KnowledgeType.PROCEDURAL
    return default


def _coerce_source_type(source_type: str | SourceType) -> SourceType:
    if isinstance(source_type, SourceType):
        return source_type
    return SourceType(str(source_type))


def _attach_quality(unit: KnowledgeUnit, *meta_sources: dict[str, Any]) -> None:
    quality = 1.0
    for source in meta_sources:
        if not source:
            continue
        if "quality" in source:
            quality = float(source["quality"])
            break
    setattr(unit, "quality", quality)


__all__ = ["ingest_source", "ingest_from_source", "ingest_seed_corpus"]
