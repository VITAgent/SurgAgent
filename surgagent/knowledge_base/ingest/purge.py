"""Normalize, de-duplicate, and enrich chunk records before indexing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_URL_LINE_RE = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
_BROKEN_URL_RE = re.compile(
    r"(?:https?\s*:\s*/\s*/|www\s*\.\s*)(?:[A-Za-z0-9_\-/]+\s*){3,}",
    re.IGNORECASE,
)
_SINGLE_LETTER_LINE_RE = re.compile(r"(?:[A-Za-z]\s*){6,}")
_CITATION_LINE_RE = re.compile(r"^\s*\d{1,3}[\.\)]\s+")
_DOI_RE = re.compile(r"\b(?:doi|pmid)\b|10\.\d{4,9}/", re.IGNORECASE)
_YEAR_PAREN_RE = re.compile(r"\((?:19|20)\d{2}[a-z]?\)")
_JOURNALISH_RE = re.compile(
    r"\b(?:surg|endosc|gastro|hepatobiliary|pancreat|ann\b|bmj|hpb|meta-analysis|systematic review)\b",
    re.IGNORECASE,
)
_AFFILIATION_PREFIX_RE = re.compile(
    r"^(?:other members of|department of|division of|section of|unit of|university of|faculty of|school of|institute of|hospital|center for|centre for)\b",
    re.IGNORECASE,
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
    "or",
    "by",
    "as",
}
_PROCEDURE_RULES = [
    ("cholecystectomy", ("cholecyst", "gallbladder", "cystic duct", "bile duct")),
    ("achalasia", ("achalasia", "poem", "heller myotomy")),
    ("ventral_hernia", ("ventral hernia", "incisional hernia", "hernia defect")),
    ("hernia", ("inguinal hernia", "hernia repair", "hernia")),
    ("endoscopy", ("endoscopic", "endoscopy", "scope")),
    ("tamis", ("tamis", "transanal minimally invasive surgery")),
    ("tbi", ("traumatic brain injury", "tbi")),
]
_PHASE_RULES = [
    ("preparation", ("preparation", "setup", "patient positioning", "access")),
    ("dissection", ("dissection", "exposure", "mobilization")),
    ("clipping cutting", ("clip", "clipping", "cutting", "transection")),
    ("gallbladder retrieval", ("retrieval", "specimen extraction", "endobag")),
    ("closure", ("closure", "closing", "fascial closure", "skin closure")),
]
_LOW_VALUE_HEADING_MARKERS = (
    "references",
    "important links",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "appendices",
    "abbreviations",
    "acronyms",
    "find us around the web",
    "author affiliations",
    "conflict of interest",
    "disclosure",
    "disclosures",
    "funding",
    "authors",
    "author contributions",
    "supplementary",
)
_LOW_VALUE_EXACT_HEADINGS = {
    "sages",
    "society of american gastrointestinal endoscopic surgeons (sages)",
    "ssat, eaes)",
    "ssat, eaes",
}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path.cwd() / p


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize_heading(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def is_low_value_heading(heading: Any) -> bool:
    normalized = _normalize_heading(heading)
    if normalized in _LOW_VALUE_EXACT_HEADINGS:
        return True
    return any(marker in normalized for marker in _LOW_VALUE_HEADING_MARKERS)


_WATERMARK_MARKERS = ("telegram", "@khu_medical", "@khu medical", "khu medical")
_PURE_NUMBER_RE = re.compile(r"^[\s\d.,/-]+$")


def is_watermark(text: str) -> bool:
    """Telegram / pirate-channel watermark text injected into PDF dumps."""
    t = (text or "").lower()
    return any(m in t for m in _WATERMARK_MARKERS)


def is_pure_page_number(text: str) -> bool:
    """Chunk that is only digits / punctuation — leftover page-number tokens."""
    t = (text or "").strip()
    if len(t) > 30:
        return False
    if not _PURE_NUMBER_RE.match(t):
        return False
    return any(c.isdigit() for c in t)


def is_too_short_low_signal(text: str) -> bool:
    """Very short chunk with no sentence punctuation — likely orphan token."""
    t = (text or "").strip()
    return 0 < len(t) < 20 and "." not in t and "," not in t


def _as_int(value: Any) -> int | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def is_reference_like(record: dict[str, Any]) -> bool:
    heading = _normalize_heading(record.get("section_heading"))
    if "references" in heading or "bibliography" in heading:
        return True

    text = str(record.get("text") or record.get("transcript") or "").strip()
    if not text:
        return False

    page_num = _as_int(record.get("page_num"))
    total_pages = _as_int(record.get("total_pages"))
    near_end = bool(
        page_num is not None
        and total_pages is not None
        and total_pages > 0
        and (page_num / total_pages) >= 0.6
    )

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    numbered_lines = sum(bool(_CITATION_LINE_RE.match(line)) for line in lines)
    doi_lines = sum(bool(_DOI_RE.search(line)) for line in lines)
    author_year_lines = sum(
        bool(_YEAR_PAREN_RE.search(line)) and ("," in line or "et al" in line.lower())
        for line in lines
    )
    journalish_lines = sum(bool(_JOURNALISH_RE.search(line)) for line in lines)
    citationish_lines = sum(
        bool(_CITATION_LINE_RE.match(line))
        or bool(_DOI_RE.search(line))
        or ("et al" in line.lower())
        or (bool(_YEAR_PAREN_RE.search(line)) and "," in line)
        for line in lines
    )

    citation_markers = len(re.findall(r"(?:^|\s)\d{1,3}[\.\)]\s+", text))
    doi_markers = len(_DOI_RE.findall(text))
    year_markers = len(_YEAR_PAREN_RE.findall(text))

    if near_end and numbered_lines >= 5 and citationish_lines >= 6:
        return True
    if near_end and lines and citationish_lines / len(lines) >= 0.45 and (doi_lines >= 2 or author_year_lines >= 3):
        return True
    if near_end and citation_markers >= 2 and journalish_lines >= 1 and len(text) <= 1000:
        return True
    if near_end and citation_markers >= 5 and ((doi_markers + year_markers) >= 3 or journalish_lines >= 2):
        return True
    if near_end and citation_markers >= 8 and (doi_markers + year_markers) >= 4:
        return True
    if near_end and citation_markers >= 12 and journalish_lines >= 3:
        return True
    return False


def is_affiliation_like(record: dict[str, Any]) -> bool:
    text = " ".join(str(record.get("text") or record.get("transcript") or "").split())
    if not text:
        return False
    if len(text) > 900:
        return False
    prefix = text[:180]
    if prefix.lower().startswith("other members of"):
        return True
    return bool(_AFFILIATION_PREFIX_RE.search(prefix)) and prefix.count(",") >= 4


def is_name_list_like(record: dict[str, Any]) -> bool:
    text = " ".join(str(record.get("text") or record.get("transcript") or "").split())
    if not text:
        return False
    if len(text) > 600:
        return False
    punctuation = sum(text.count(mark) for mark in ".?!")
    separators = text.count(",") + text.count(";")
    return separators >= 6 and punctuation <= 2


def normalize_publication_date(record: dict[str, Any]) -> str | None:
    value = record.get("publication_date")
    if value:
        return str(value)
    year = record.get("year")
    try:
        if year is None or str(year).strip() == "":
            return None
        return f"{int(year):04d}-01-01"
    except (TypeError, ValueError):
        return None


def infer_source_type(record: dict[str, Any]) -> str:
    """Return the record's ``source_type``, classifying it only when missing.

    Every producer (the chunker, the case-library builder and the
    case_record / tutorial_video loader) already sets ``source_type``. The
    fallback reuses the chunker's classifier so there is a single source of
    truth for the mapping.
    """
    source_type = record.get("source_type")
    if source_type:
        return str(source_type)

    from surgagent.knowledge_base.ingest.chunk import (  # noqa: PLC0415
        infer_doc_type,
        infer_source_type as classify_source_type,
    )

    source_id = record.get("source_id")
    document_type = record.get("document_type")
    return classify_source_type(
        source_id, infer_doc_type(source_id, document_type), document_type
    )


def infer_procedure(record: dict[str, Any]) -> list[str]:
    existing = [str(v).strip().lower() for v in record.get("procedure") or [] if str(v).strip()]
    if existing:
        return list(dict.fromkeys(existing))

    haystack = " ".join(
        str(record.get(key, ""))
        for key in ("title", "section_heading", "text", "summary", "entry_id")
    ).lower()
    found = [name for name, markers in _PROCEDURE_RULES if any(marker in haystack for marker in markers)]
    return list(dict.fromkeys(found))


def infer_phase(record: dict[str, Any]) -> list[str]:
    existing = [str(v).strip().lower() for v in record.get("phase") or [] if str(v).strip()]
    if existing:
        return list(dict.fromkeys(existing))

    haystack = " ".join(
        str(record.get(key, ""))
        for key in ("section_heading", "section_path", "text", "summary")
    ).lower()
    found = [name for name, markers in _PHASE_RULES if any(marker in haystack for marker in markers)]
    return list(dict.fromkeys(found))


def infer_knowledge_type(record: dict[str, Any]) -> str:
    value = record.get("knowledge_type")
    if value:
        return str(value)

    text = " ".join(
        str(record.get(key, ""))
        for key in ("title", "section_heading", "text", "summary", "document_type")
    ).lower()

    if any(marker in text for marker in ("if ", "unless ", "complication", "risk", "contraindication")):
        return "conditional"
    if any(marker in text for marker in ("step", "technique", "approach", "dissection", "procedure")):
        return "procedural"
    if any(marker in text for marker in ("recommendation", "guideline", "consensus", "should", "suggest")):
        return "declarative"
    return "declarative"


def extract_keywords(text: str, top_k: int = 12) -> list[str]:
    counts = Counter(tok for tok in _tokenize(text) if tok not in _STOPWORDS and len(tok) > 2)
    return [tok for tok, _ in counts.most_common(top_k)]


def clean_ocr_artifacts(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _BROKEN_URL_RE.search(line):
            continue
        if _URL_LINE_RE.search(line) and len(line) < 140:
            continue
        if _SINGLE_LETTER_LINE_RE.fullmatch(line):
            continue
        if re.fullmatch(r"[\W_]+", line):
            continue
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def strip_irrelevant_boilerplate(text: str) -> str:
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            kept.append("")
            continue
        upper = line.upper()
        if is_low_value_heading(upper):
            continue
        if any(token in line for token in ("Go to:", "Jump to:", "Skip to:", "Log in (http")):
            continue
        if "find a sages surgeon" in line.lower():
            continue
        kept.append(line)

    result = "\n".join(kept)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def purge_text(text: str) -> str:
    text = clean_ocr_artifacts(text)
    text = strip_irrelevant_boilerplate(text)
    return text.strip()


def purge_record(record: dict[str, Any]) -> dict[str, Any] | None:
    text_key = "text" if "text" in record else "transcript"
    text = purge_text(str(record.get(text_key, "")))
    if not text:
        return None

    purged = dict(record)
    purged[text_key] = text
    purged["text"] = text
    purged["source_type"] = infer_source_type(purged)
    purged["publication_date"] = normalize_publication_date(purged)
    purged["procedure"] = infer_procedure(purged)
    purged["phase"] = infer_phase(purged)
    purged["knowledge_type"] = infer_knowledge_type(purged)
    purged["keywords"] = extract_keywords(text)
    purged["reference_like"] = is_reference_like(purged)
    purged["affiliation_like"] = is_affiliation_like(purged)
    purged["name_list_like"] = is_name_list_like(purged)
    if purged.get("caption") is None and record.get("table_caption") is not None:
        purged["caption"] = record.get("table_caption")
    if (
        str(purged.get("element_type") or "") == "table"
        and purged.get("table_caption") is None
        and purged.get("caption") is not None
    ):
        purged["table_caption"] = purged.get("caption")
    # Pass through v2 pipeline fields
    for passthrough_key in (
        "element_type",
        "breadcrumb",
        "image_path",
        "image_embedding_ready",
        "caption",
        "table_markdown",
        "table_caption",
        "table_extraction_status",
        "table_extraction_confidence",
    ):
        if passthrough_key in record:
            purged[passthrough_key] = record[passthrough_key]

    purged["watermark_like"] = is_watermark(text)
    purged["pure_page_number"] = is_pure_page_number(text)
    purged["too_short_low_signal"] = is_too_short_low_signal(text)
    purged["exclude_from_retrieval"] = bool(
        purged["reference_like"]
        or purged["affiliation_like"]
        or purged["name_list_like"]
        or is_low_value_heading(purged.get("section_heading"))
        or purged["watermark_like"]
        or purged["pure_page_number"]
        or purged["too_short_low_signal"]
    )
    if purged["reference_like"]:
        purged["section_heading"] = "REFERENCES"
        section_path = [str(v) for v in purged.get("section_path") or [] if str(v).strip()]
        if section_path:
            section_path[-1] = "REFERENCES"
        else:
            section_path = ["REFERENCES"]
        purged["section_path"] = section_path
        purged["section_level"] = int(purged.get("section_level") or 1)
    return purged


# Clip sources whose text is a short caption or a template sentence. Distinct
# clips legitimately share the same text, so they are never deduplicated by
# text -- in a full rebuild just as when they are appended to an index.
CLIP_SOURCE_TYPES = frozenset({"tutorial_video", "case_record"})


def purge_records(
    records: list[dict[str, Any]],
    *,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    """Clean records and, if ``deduplicate``, drop repeated document text.

    Deduplication only applies to text documents; tutorial_video and
    case_record chunks (``CLIP_SOURCE_TYPES``) are always kept.
    """
    seen: set[str] = set()
    purged_records: list[dict[str, Any]] = []

    for record in records:
        purged = purge_record(record)
        if purged is None:
            continue
        if deduplicate and purged.get("source_type") not in CLIP_SOURCE_TYPES:
            normalized = re.sub(r"\s+", " ", purged["text"]).strip().lower()
            fingerprint = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
        purged_records.append(purged)

    return purged_records


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_purge(
    input_path: str | Path,
    output_path: str | Path,
    *,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    """Purge a JSONL file containing text-bearing records."""

    in_path = _resolve_path(input_path)
    out_path = _resolve_path(output_path)
    records = _load_jsonl(in_path)
    purged = purge_records(records, deduplicate=deduplicate)
    _write_jsonl(out_path, purged)
    return purged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Purge noisy KB chunk records before indexing.")
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="Keep exact duplicate records instead of removing them.",
    )
    args = parser.parse_args()

    rows = run_purge(
        input_path=args.input,
        output_path=args.output,
        deduplicate=not args.no_deduplicate,
    )
    print(f"Purged {len(rows)} records -> {args.output}")
