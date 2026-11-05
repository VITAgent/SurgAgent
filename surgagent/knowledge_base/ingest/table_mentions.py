"""Extract surrounding table mentions as verbatim table-chunk descriptions (#81).

For each Stage 4 table chunk, scan the same document's non-table chunks for
sentences that reference the table by label (``Table 1``, ``Tab. 3``, ranges
like ``Tables 3-6``). The verbatim sentence(s) become the chunk's
``description`` / ``mentions`` metadata and are appended to the chunk's
``text`` so downstream dense + BM25 indexing pick them up without any schema
surgery. Table content itself is unchanged; only referencing prose is added.

Rationale: agent queries ("CVS criteria in ...", "severity grading ...") rarely
match raw table columns, but typically share vocabulary with the narrative
sentences that cite the table. Adding those sentences lets hybrid retrieval
surface the table even when the query does not mention any column header.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from surgagent.knowledge_base.ingest._paths import kb_v2_stage_dir

logger = logging.getLogger(__name__)

# Matches a single table label: "Table 1", "Tab. 3", "Table A1", "Table 2b".
_LABEL_RE = re.compile(
    r"\bTab(?:le|\.?)\s*[A-Z]?(\d+)[A-Za-z]?\b",
    re.IGNORECASE,
)

# Matches a label range: "Tables 3-6", "Tables 1 to 4", "Tables 2\u20135".
_RANGE_RE = re.compile(
    r"\bTab(?:les|\.?s)?\s*[A-Z]?(\d+)\s*(?:[-\u2010-\u2015\u2212]|to)\s*[A-Z]?(\d+)\b",
    re.IGNORECASE,
)

# Conservative sentence splitter (period / question / exclamation followed by
# whitespace and an uppercase letter). Fine for medical prose; keeps the
# module dep-free.
_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u00c0-\u017f])")

# Cap how many mentions we keep per table. Two is enough for context and
# avoids blowing out the 512-token MedCPT window at re-embed time.
_MAX_MENTIONS_PER_TABLE = 4
# Hard cap on mention length (characters). Very long paragraphs are usually a
# sentence-splitter miss and would dominate the chunk embedding.
_MAX_MENTION_CHARS = 400
# Minimum informative length. Bare fragments like "Table 1." or "See Table 3."
# add noise without context; skip them.
_MIN_MENTION_CHARS = 30
# How many characters into the table markdown we scan for the anchor label.
_ANCHOR_SCAN_CHARS = 240


def _table_numbers_in_sentence(sentence: str) -> set[int]:
    """Return every Table-N number cited in a single sentence (singles + ranges)."""
    numbers: set[int] = set()
    for m in _LABEL_RE.finditer(sentence):
        numbers.add(int(m.group(1)))
    for m in _RANGE_RE.finditer(sentence):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi and hi - lo < 20:  # guard runaway ranges
            numbers.update(range(lo, hi + 1))
    return numbers


def _table_number(chunk: dict[str, Any]) -> int | None:
    """Resolve the table's numeric label.

    Priority: explicit caption fields, then the first header-like row of the
    markdown. Returns ``None`` if the table has no detectable number (common
    for schema-only tables without captions); those chunks are left untouched.
    """
    for key in ("caption", "table_caption"):
        val = chunk.get(key)
        if val:
            m = _LABEL_RE.search(str(val))
            if m:
                return int(m.group(1))
    md = str(chunk.get("table_markdown") or chunk.get("text") or "")
    m = _LABEL_RE.search(md[:_ANCHOR_SCAN_CHARS])
    if m:
        return int(m.group(1))
    return None


def _split_sentences(text: str) -> list[str]:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not collapsed:
        return []
    return _SENT_END_RE.split(collapsed)


def _find_mentions(text_corpus: str, table_number: int) -> list[str]:
    """Return verbatim sentences in ``text_corpus`` that cite ``table_number``."""
    matches: list[str] = []
    seen: set[str] = set()
    for sentence in _split_sentences(text_corpus):
        stripped = sentence.strip()
        if not stripped or len(stripped) > _MAX_MENTION_CHARS:
            continue
        if len(stripped) < _MIN_MENTION_CHARS:
            continue
        if table_number not in _table_numbers_in_sentence(stripped):
            continue
        if stripped in seen:
            continue
        seen.add(stripped)
        matches.append(stripped)
        if len(matches) >= _MAX_MENTIONS_PER_TABLE:
            break
    return matches


def _is_table(chunk: dict[str, Any]) -> bool:
    return chunk.get("chunk_type") == "table" or chunk.get("element_type") == "table"


def _group_by_document(
    chunks: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        key = (str(chunk.get("source_id") or ""), str(chunk.get("entry_id") or ""))
        buckets[key].append(chunk)
    return buckets


def enrich_chunks(chunks: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Enrich table chunks in-memory with ``mentions`` / ``description`` / augmented ``text``.

    The non-table corpus is built once per document, then every table in that
    document is searched against it. Stats: tables seen, labelled, matched,
    and total mentions collected.
    """
    out = [dict(c) for c in chunks]
    stats = {
        "tables_total": 0,
        "tables_with_label": 0,
        "tables_with_mentions": 0,
        "mentions_total": 0,
    }
    groups = _group_by_document(out)
    for doc_chunks in groups.values():
        corpus_parts = [
            str(c.get("text") or "")
            for c in doc_chunks
            if not _is_table(c)
        ]
        if not corpus_parts:
            continue
        corpus = "\n".join(corpus_parts)
        for chunk in doc_chunks:
            if not _is_table(chunk):
                continue
            stats["tables_total"] += 1
            number = _table_number(chunk)
            if number is None:
                continue
            stats["tables_with_label"] += 1
            mentions = _find_mentions(corpus, number)
            if not mentions:
                continue
            stats["tables_with_mentions"] += 1
            stats["mentions_total"] += len(mentions)

            chunk["mentions"] = mentions
            chunk["description"] = " ".join(mentions)
            existing_text = str(chunk.get("text") or "").rstrip()
            chunk["text"] = (
                existing_text
                + "\n\nReferenced as: "
                + chunk["description"]
            )
    return out, stats


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    *,
    stage4_root: Path | None = None,
    in_place: bool = False,
    sources: list[str] | None = None,
) -> dict[str, Any]:
    """Walk stage-4 sources and emit enriched chunks (in-place or sidecar).

    When ``in_place`` is False (default) the enriched output goes to
    ``chunks_with_mentions.jsonl`` next to the original ``chunks.jsonl`` so
    the operation is non-destructive. Set ``in_place=True`` to overwrite the
    canonical stage-4 artifact once the change has been verified.
    """
    root = Path(stage4_root) if stage4_root is not None else kb_v2_stage_dir("stage4")
    summary: dict[str, Any] = {
        "sources": {},
        "totals": {
            "tables_total": 0,
            "tables_with_label": 0,
            "tables_with_mentions": 0,
            "mentions_total": 0,
        },
    }
    for src_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if sources and src_dir.name not in sources:
            continue
        chunks_path = src_dir / "chunks.jsonl"
        if not chunks_path.exists():
            continue
        rows = _load_jsonl(chunks_path)
        enriched, stats = enrich_chunks(rows)
        out_path = chunks_path if in_place else src_dir / "chunks_with_mentions.jsonl"
        _write_jsonl(out_path, enriched)
        summary["sources"][src_dir.name] = stats
        for key, value in stats.items():
            summary["totals"][key] += value
        logger.info(
            "%s: %d/%d tables matched, %d mentions",
            src_dir.name,
            stats["tables_with_mentions"],
            stats["tables_total"],
            stats["mentions_total"],
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--stage4-root",
        type=Path,
        default=None,
        help="Stage-4 root (default: resolved via kb_v2_stage_dir).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite chunks.jsonl instead of writing chunks_with_mentions.jsonl.",
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        default=None,
        help="Restrict to this source_id (repeatable).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = run(
        stage4_root=args.stage4_root,
        in_place=args.in_place,
        sources=args.sources,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
