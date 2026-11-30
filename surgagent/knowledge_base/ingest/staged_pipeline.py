"""KB-v2 staged ingest pipeline.

This module exposes the public 5-stage KB-v2 pipeline:

1. Input Classification
2. Layout Parsing
3. Figure / Table Handling
4. Chunking + Hierarchy Reconstruction
5. Metadata Annotation + Text Embedding

The final vector-store build is treated as the output finalizer after stage 5.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from bs4 import BeautifulSoup

from surgagent.knowledge_base.ingest._paths import (
    KB_V2_ROOT,
    PROJECT_ROOT,
    SOURCE_DATA_ROOT,
    SOURCES_ROOT,
    kb_v2_stage_dir,
)
from surgagent.knowledge_base.ingest.chunk import (
    DEFAULT_CHUNKING_CONFIG,
    ChunkingConfig,
    build_items_from_parsed_elements,
)
from surgagent.knowledge_base.ingest.clean_statpearls import clean_text, extract_sections
from surgagent.knowledge_base.ingest.embed import run_embedding
from surgagent.knowledge_base.ingest.index import build_index
from surgagent.knowledge_base.ingest.parse_pdf import (
    ParsedElement,
    ensure_docling_artifacts,
    parse_document,
    pdf_needs_ocr,
)
from surgagent.knowledge_base.ingest.purge import purge_records

PUBLIC_STAGE_ORDER = ("stage1", "stage2", "stage3", "stage4", "stage5", "output")
# Text sources of SurgWiki. Case records are built separately from the
# training splits of all benchmark datasets (build_dataset_chunks.py +
# ingest_legacy_kb.py); the CholecT50-only case library below is opt-in.
DEFAULT_SOURCE_SELECTION = (
    "sages_guidelines",
    "tg18_guidelines",
    "wses_guidelines",
    "statpearls",
    "books",
    "open_manual_surgery",
)
# Only training annotations may enter the knowledge base.
CASE_LIBRARY_SPLIT = "train"
OPEN_MANUAL_SOURCE_ID = "open_manual_surgery"
OPEN_MANUAL_SOURCE_FAMILY = "open_manual"


@dataclass
class ClassifiedSource:
    source_family: str
    source_id: str
    entry_id: str
    input_assets: dict[str, str] = field(default_factory=dict)
    ingest_route: str = ""
    title: str | None = None
    document_type: str | None = None
    procedure: list[str] = field(default_factory=list)
    year: int | None = None
    license: str | None = None
    status: str = "ready"
    skip_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ClassifiedSource":
        return cls(
            source_family=str(record.get("source_family") or ""),
            source_id=str(record.get("source_id") or ""),
            entry_id=str(record.get("entry_id") or ""),
            input_assets={
                str(k): str(v) for k, v in (record.get("input_assets") or {}).items() if str(v).strip()
            },
            ingest_route=str(record.get("ingest_route") or ""),
            title=record.get("title"),
            document_type=record.get("document_type"),
            procedure=_coerce_list(record.get("procedure")),
            year=_coerce_int(record.get("year")),
            license=record.get("license"),
            status=str(record.get("status") or "ready"),
            skip_reason=record.get("skip_reason"),
            metadata=dict(record.get("metadata") or {}),
        )


@dataclass
class TypedElement:
    element_type: str
    text: str
    caption: str | None
    page_num: int
    entry_id: str
    source_family: str
    source_id: str
    heading_level: int | None = None
    image_path: str | None = None
    context_before: str = ""
    context_after: str = ""
    bbox: list[float] | None = None
    table_markdown: str | None = None
    table_html: str | None = None
    table_extraction_status: str | None = None
    table_extraction_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_parsed_element(
        cls,
        element: ParsedElement,
        *,
        entry_id: str,
        source_family: str,
        source_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> "TypedElement":
        bbox = [float(v) for v in element.bbox] if element.bbox is not None else None
        return cls(
            element_type=element.element_type,
            text=element.text,
            caption=element.caption,
            page_num=int(element.page_num),
            entry_id=entry_id,
            source_family=source_family,
            source_id=source_id,
            heading_level=element.heading_level,
            image_path=element.image_path,
            context_before=element.context_before,
            context_after=element.context_after,
            bbox=bbox,
            table_markdown=element.table_markdown,
            table_html=element.table_html,
            table_extraction_status=element.table_extraction_status,
            table_extraction_confidence=element.table_extraction_confidence,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "TypedElement":
        bbox_raw = record.get("bbox")
        bbox = [float(v) for v in bbox_raw] if isinstance(bbox_raw, (list, tuple)) else None
        confidence = record.get("table_extraction_confidence")
        return cls(
            element_type=str(record.get("element_type") or "text"),
            text=str(record.get("text") or ""),
            caption=record.get("caption"),
            page_num=int(record.get("page_num") or 1),
            entry_id=str(record.get("entry_id") or ""),
            source_family=str(record.get("source_family") or ""),
            source_id=str(record.get("source_id") or ""),
            heading_level=_coerce_int(record.get("heading_level")),
            image_path=record.get("image_path"),
            context_before=str(record.get("context_before") or ""),
            context_after=str(record.get("context_after") or ""),
            bbox=bbox,
            table_markdown=record.get("table_markdown"),
            table_html=record.get("table_html"),
            table_extraction_status=record.get("table_extraction_status"),
            table_extraction_confidence=(
                float(confidence) if confidence is not None else None
            ),
            metadata=dict(record.get("metadata") or {}),
        )

    def to_parsed_element(self) -> ParsedElement:
        bbox_tuple = tuple(float(v) for v in self.bbox) if self.bbox is not None else None
        return ParsedElement(
            element_type=self.element_type,
            text=self.text,
            heading_level=self.heading_level,
            table_markdown=self.table_markdown,
            caption=self.caption,
            image_path=self.image_path,
            context_before=self.context_before,
            context_after=self.context_after,
            table_extraction_status=self.table_extraction_status,
            table_extraction_confidence=self.table_extraction_confidence,
            table_html=self.table_html,
            page_num=self.page_num,
            bbox=bbox_tuple,
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip().lower() for v in value if str(v).strip()]
    if isinstance(value, tuple):
        return [str(v).strip().lower() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip().lower()]
    return []


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_record_metadata(record: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "source_family",
        "source_url",
        "text_source_url",
        "license_url",
        "license_note",
        "attribution",
        "upstream_repo",
        "upstream_path",
        "upstream_text_path",
        "source_collection",
        "original_filename",
        "accessed_at",
    )
    return {key: record.get(key) for key in keys if record.get(key) is not None}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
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


def _quote_markdown(text: str) -> str:
    lines = str(text or "").strip().splitlines()
    if not lines:
        return "_empty_"
    return "\n".join(f"> {line}" if line.strip() else ">" for line in lines)


def _render_table_markdown_sidecar(
    *,
    source: ClassifiedSource,
    element: TypedElement,
    ordinal: int,
    stage_name: str,
) -> str:
    lines = [
        f"# Table {ordinal:03d}",
        "",
        f"- stage: `{stage_name}`",
        f"- source_id: `{source.source_id}`",
        f"- entry_id: `{source.entry_id}`",
        f"- page: `{element.page_num}`",
    ]
    if element.caption:
        lines.append(f"- caption: {element.caption}")
    if element.table_extraction_status:
        lines.append(f"- extraction_status: `{element.table_extraction_status}`")
    if element.table_extraction_confidence is not None:
        lines.append(f"- extraction_confidence: `{element.table_extraction_confidence:.3f}`")
    if element.image_path:
        lines.append(f"- image_path: `{element.image_path}`")

    lines.extend(
        [
            "",
            "## Context Before",
            "",
            _quote_markdown(element.context_before),
            "",
            "## Table Markdown",
            "",
        ]
    )
    if element.table_markdown and element.table_markdown.strip():
        lines.append(element.table_markdown.strip())
    else:
        lines.append("_missing_")

    lines.extend(
        [
            "",
            "## Context After",
            "",
            _quote_markdown(element.context_after),
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _render_document_markdown(
    *,
    source: ClassifiedSource,
    elements: list[TypedElement],
    stage_name: str,
) -> str:
    title = str(source.title or source.entry_id or "Untitled document").strip()
    lines = [
        f"# {title}",
        "",
        f"- stage: `{stage_name}`",
        f"- source_id: `{source.source_id}`",
        f"- entry_id: `{source.entry_id}`",
    ]
    if source.document_type:
        lines.append(f"- document_type: `{source.document_type}`")
    if source.procedure:
        lines.append(f"- procedure: `{', '.join(source.procedure)}`")
    if source.license:
        lines.append(f"- license: `{source.license}`")
    if source.year is not None:
        lines.append(f"- year: `{source.year}`")

    table_counter = 0
    figure_counter = 0
    for element in elements:
        text = str(element.text or "").strip()
        if element.element_type == "heading":
            heading_level = min(max(int(element.heading_level or 2), 1), 6)
            heading_text = text or f"Section {heading_level}"
            lines.extend(["", "#" * heading_level + " " + heading_text, ""])
            continue

        if element.element_type == "text":
            if text:
                lines.extend([text, ""])
            continue

        if element.element_type == "list":
            if text:
                lines.extend([f"- {text}", ""])
            continue

        if element.element_type == "formula":
            if text:
                lines.extend(["```text", text, "```", ""])
            continue

        if element.element_type == "table":
            table_counter += 1
            heading = element.caption or f"Table {table_counter:03d}"
            lines.extend(["", f"### {heading}", ""])
            lines.append(f"- table_id: `table_{table_counter:03d}`")
            lines.append(f"- page: `{element.page_num}`")
            if element.table_extraction_status:
                lines.append(f"- extraction_status: `{element.table_extraction_status}`")
            if element.image_path:
                lines.append(f"- image_path: `{element.image_path}`")
            lines.extend(["", "**Context before**", "", _quote_markdown(element.context_before), ""])
            if element.table_markdown and element.table_markdown.strip():
                lines.extend([element.table_markdown.strip(), ""])
            elif text:
                lines.extend([text, ""])
            else:
                lines.extend(["_missing_", ""])
            lines.extend(["**Context after**", "", _quote_markdown(element.context_after), ""])
            continue

        if element.element_type == "figure":
            figure_counter += 1
            heading = element.caption or f"Figure {figure_counter:03d}"
            lines.extend(["", f"### {heading}", ""])
            lines.append(f"- figure_id: `figure_{figure_counter:03d}`")
            lines.append(f"- page: `{element.page_num}`")
            if element.image_path:
                lines.append(f"- image_path: `{element.image_path}`")
            lines.extend(["", "**Context before**", "", _quote_markdown(element.context_before), ""])
            if text:
                lines.extend([text, ""])
            else:
                lines.extend(["_missing_", ""])
            lines.extend(["**Context after**", "", _quote_markdown(element.context_after), ""])
            continue

        if text:
            lines.extend([text, ""])

    return "\n".join(lines).rstrip() + "\n"


def _write_markdown_debug_artifacts(
    *,
    out_dir: Path,
    source: ClassifiedSource,
    elements: list[TypedElement],
    stage_name: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    document_markdown_path = out_dir / "document.md"
    tables_dir = out_dir / "tables_md"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for stale in tables_dir.glob("table_*.md"):
        stale.unlink()

    table_rows: list[dict[str, Any]] = []
    table_counter = 0
    for element in elements:
        if element.element_type != "table":
            continue
        table_counter += 1
        table_path = tables_dir / f"table_{table_counter:03d}_p{int(element.page_num):03d}.md"
        table_path.write_text(
            _render_table_markdown_sidecar(
                source=source,
                element=element,
                ordinal=table_counter,
                stage_name=stage_name,
            ),
            encoding="utf-8",
        )
        table_rows.append(
            {
                "table_id": f"table_{table_counter:03d}",
                "page_num": int(element.page_num),
                "caption": element.caption,
                "path": str(table_path),
            }
        )

    document_markdown_path.write_text(
        _render_document_markdown(
            source=source,
            elements=elements,
            stage_name=stage_name,
        ),
        encoding="utf-8",
    )
    _write_json(
        tables_dir / "manifest.json",
        {
            "created_at": _now_iso(),
            "stage": stage_name,
            "source_id": source.source_id,
            "entry_id": source.entry_id,
            "num_tables": len(table_rows),
            "tables": table_rows,
        },
    )
    return {
        "document_markdown_path": str(document_markdown_path),
        "table_markdown_dir": str(tables_dir),
        "num_table_markdown_files": len(table_rows),
    }


def _parsed_source_record(entry_dir: Path, source_id: str, source_family: str) -> ClassifiedSource:
    """Build ClassifiedSource from a MinerU-parsed source directory."""
    record_path = entry_dir / "article_record.json"
    record = _read_json(record_path) if record_path.exists() else {}
    parsed_path = entry_dir / "parsed_elements.json"
    pdf_path = entry_dir / "content.pdf"

    input_assets: dict[str, str] = {}
    if parsed_path.exists():
        input_assets["parsed_elements"] = str(parsed_path)
    if pdf_path.exists():
        input_assets["pdf"] = str(pdf_path)

    has_parsed = parsed_path.exists()
    status = "ready" if has_parsed else "skipped"
    skip_reason = None if has_parsed else "missing parsed_elements.json"

    # Extract year from published_at for guidelines
    year = _coerce_int(record.get("year"))
    if year is None and record.get("published_at"):
        import re as _re
        m = _re.search(r"\b(19|20)\d{2}\b", str(record["published_at"]))
        if m:
            year = int(m.group())

    # For StatPearls entry_id: use dir name; for guidelines: use record field
    if source_family == "statpearls":
        entry_id = entry_dir.name
        title = record.get("title")
        document_type = "StatPearls"
    else:
        entry_id = str(record.get("entry_id") or entry_dir.name)
        title = record.get("title")
        document_type = record.get("document_type")

    return ClassifiedSource(
        source_family=source_family,
        source_id=source_id,
        entry_id=entry_id,
        input_assets=input_assets,
        ingest_route="mineru_parsed",
        title=title,
        document_type=document_type,
        procedure=_coerce_list(record.get("procedure")),
        year=year,
        license=record.get("license"),
        status=status,
        skip_reason=skip_reason,
        metadata=_source_record_metadata(record),
    )


def _guideline_record(entry_dir: Path, source_id: str) -> ClassifiedSource:
    record_path = entry_dir / "article_record.json"
    record = _read_json(record_path) if record_path.exists() else {}
    pdf_path = entry_dir / "content.pdf"
    status = "ready" if pdf_path.exists() else "skipped"
    skip_reason = None if pdf_path.exists() else "missing content.pdf"
    return ClassifiedSource(
        source_family="guideline",
        source_id=source_id,
        entry_id=str(record.get("entry_id") or entry_dir.name),
        input_assets={"pdf": str(pdf_path)} if pdf_path.exists() else {},
        ingest_route="pdf_docling",
        title=record.get("title"),
        document_type=record.get("document_type"),
        procedure=_coerce_list(record.get("procedure")),
        year=_coerce_int(record.get("year")),
        license=record.get("license"),
        status=status,
        skip_reason=skip_reason,
        metadata=_source_record_metadata(record),
    )


def _book_record(entry_dir: Path) -> ClassifiedSource:
    record_path = entry_dir / "article_record.json"
    record = _read_json(record_path) if record_path.exists() else {}
    pdf_path = entry_dir / "content.pdf"
    status = "ready" if pdf_path.exists() else "skipped"
    skip_reason = None if pdf_path.exists() else "missing content.pdf"
    return ClassifiedSource(
        source_family="textbook",
        source_id="books",
        entry_id=str(record.get("entry_id") or entry_dir.name),
        input_assets={"pdf": str(pdf_path)} if pdf_path.exists() else {},
        ingest_route="pdf_docling",
        title=record.get("title"),
        document_type=record.get("document_type") or "Textbook",
        procedure=_coerce_list(record.get("procedure")),
        year=_coerce_int(record.get("year")),
        license=record.get("license"),
        status=status,
        skip_reason=skip_reason,
        metadata=_source_record_metadata(record),
    )


def _statpearls_record(entry_dir: Path) -> ClassifiedSource:
    record_path = entry_dir / "article_record.json"
    record = _read_json(record_path) if record_path.exists() else {}
    pdf_path = entry_dir / "content.pdf"
    printable_path = entry_dir / "printable.html"
    raw_path = entry_dir / "raw.html"
    input_assets: dict[str, str] = {}
    if pdf_path.exists():
        input_assets["pdf"] = str(pdf_path)
    if printable_path.exists():
        input_assets["printable_html"] = str(printable_path)
    if raw_path.exists():
        input_assets["raw_html"] = str(raw_path)

    if pdf_path.exists():
        route = "statpearls_pdf_first"
        status = "ready"
        skip_reason = None
    elif printable_path.exists() or raw_path.exists():
        route = "statpearls_html_only"
        status = "ready"
        skip_reason = None
    else:
        route = "statpearls_missing"
        status = "skipped"
        skip_reason = "missing pdf and html"

    return ClassifiedSource(
        source_family="statpearls",
        source_id="statpearls",
        entry_id=entry_dir.name,
        input_assets=input_assets,
        ingest_route=route,
        title=record.get("title"),
        document_type=record.get("document_type") or "StatPearls",
        procedure=_coerce_list(record.get("procedure")),
        year=_coerce_int(record.get("year")),
        license=record.get("license"),
        status=status,
        skip_reason=skip_reason,
        metadata=_source_record_metadata(record),
    )


def _open_manual_raw_record(entry_dir: Path) -> ClassifiedSource:
    record_path = entry_dir / "article_record.json"
    record = _read_json(record_path) if record_path.exists() else {}
    pdf_path = entry_dir / "content.pdf"
    input_assets = {"pdf": str(pdf_path)} if pdf_path.exists() else {}
    return ClassifiedSource(
        source_family=OPEN_MANUAL_SOURCE_FAMILY,
        source_id=OPEN_MANUAL_SOURCE_ID,
        entry_id=str(record.get("entry_id") or entry_dir.name),
        input_assets=input_assets,
        ingest_route="mineru_required",
        title=record.get("title"),
        document_type=record.get("document_type") or "Open Manual of Surgery",
        procedure=_coerce_list(record.get("procedure")),
        year=_coerce_int(record.get("year")),
        license=record.get("license"),
        status="skipped",
        skip_reason=(
            "requires MinerU parse; run scripts/parse_all_guidelines.py "
            "--sources open_manual_surgery --output-suffix _hybrid"
        ),
        metadata=_source_record_metadata(record),
    )


def _case_library_records(cholect50_root: Path) -> list[ClassifiedSource]:
    """Classify the CholecT50 case library, reading the training split only.

    Validation and test annotations are never ingested: evaluation labels must
    not leak into the retrieval corpus.
    """
    records: list[ClassifiedSource] = []
    split_dir = cholect50_root / CASE_LIBRARY_SPLIT
    if split_dir.is_dir():
        jsonl_path = split_dir / "triplet_detection.jsonl"
        status = "ready" if jsonl_path.exists() else "skipped"
        skip_reason = None if jsonl_path.exists() else "missing triplet_detection.jsonl"
        records.append(
            ClassifiedSource(
                source_family="case_library",
                source_id="cholect50_case_library",
                entry_id=f"triplet_detection_{split_dir.name}",
                input_assets={"jsonl": str(jsonl_path)} if jsonl_path.exists() else {},
                ingest_route="case_library",
                title=f"CholecT50 triplet detection ({split_dir.name})",
                document_type="case_library",
                procedure=["cholecystectomy"],
                year=None,
                license="dataset",
                status=status,
                skip_reason=skip_reason,
            )
        )
    return records


def _source_selected(source_id: str, source_family: str, selected_sources: set[str] | None) -> bool:
    if not selected_sources:
        return True
    aliases = {
        source_id,
        source_family,
        "guidelines" if source_family == "guideline" else source_family,
        "cases" if source_family == "case_library" else source_family,
    }
    return bool(aliases & selected_sources)


def classify_sources(
    *,
    selected_sources: list[str] | None = None,
    sources_root: Path = SOURCES_ROOT,
    source_data_root: Path = SOURCE_DATA_ROOT,
    cholect50_root: Path = PROJECT_ROOT / "data" / "cholect50",
) -> list[ClassifiedSource]:
    """Discover KB inputs and assign them to the public stage routes.

    When ``source_data_root`` contains MinerU-parsed data, those are
    preferred over the local sources (route ``mineru_parsed``).  This avoids
    re-parsing with Docling in Stage 2.
    """
    selected = {s.strip() for s in selected_sources or [] if str(s).strip()} or None
    classified: list[ClassifiedSource] = []

    for source_id in ("sages_guidelines", "tg18_guidelines", "wses_guidelines"):
        if not _source_selected(source_id, "guideline", selected):
            continue
        # Prefer MinerU-parsed data over local sources
        # Try hybrid dir first, then plain name, then old/ subdir
        parsed_source_dir: Path | None = None
        for candidate in (
            source_data_root / f"{source_id}_hybrid",
            source_data_root / source_id,
            source_data_root / "old" / source_id,
        ):
            if candidate.exists():
                parsed_source_dir = candidate
                break
        if parsed_source_dir is not None:
            for entry_dir in sorted(d for d in parsed_source_dir.iterdir() if d.is_dir()):
                if not (entry_dir / "parsed_elements.json").exists():
                    continue
                classified.append(_parsed_source_record(entry_dir, source_id, "guideline"))
            continue
        # Fallback to local sources
        root = sources_root / source_id
        if not root.exists():
            continue
        for entry_dir in sorted(d for d in root.iterdir() if d.is_dir()):
            if not (entry_dir / "article_record.json").exists():
                continue
            classified.append(_guideline_record(entry_dir, source_id))

    # StatPearls: prefer MinerU-parsed data (hybrid dir first, then plain, then old/)
    parsed_statpearls_root: Path | None = None
    for _candidate in (
        source_data_root / "statpearls_hybrid",
        source_data_root / "statpearls",
        source_data_root / "old" / "statpearls",
    ):
        if _candidate.exists():
            parsed_statpearls_root = _candidate
            break
    if _source_selected("statpearls", "statpearls", selected) and parsed_statpearls_root is not None:
        for entry_dir in sorted(d for d in parsed_statpearls_root.iterdir() if d.is_dir()):
            if not (entry_dir / "parsed_elements.json").exists():
                continue
            classified.append(_parsed_source_record(entry_dir, "statpearls", "statpearls"))
    elif _source_selected("statpearls", "statpearls", selected):
        statpearls_root = sources_root / "statpearls"
        if statpearls_root.exists():
            for entry_dir in sorted(d for d in statpearls_root.iterdir() if d.is_dir()):
                classified.append(_statpearls_record(entry_dir))

    # Books / textbooks: prefer MinerU-parsed output (hybrid dir first, then plain)
    if _source_selected("books", "textbook", selected):
        parsed_books_root: Path | None = None
        for _candidate in (
            source_data_root / "books_hybrid",
            source_data_root / "books",
        ):
            if _candidate.exists():
                parsed_books_root = _candidate
                break
        if parsed_books_root is not None:
            for entry_dir in sorted(d for d in parsed_books_root.iterdir() if d.is_dir()):
                if not (entry_dir / "parsed_elements.json").exists():
                    continue
                classified.append(_parsed_source_record(entry_dir, "books", "textbook"))
        else:
            books_root = sources_root / "books"
            if books_root.exists():
                for entry_dir in sorted(d for d in books_root.iterdir() if d.is_dir()):
                    if not (entry_dir / "article_record.json").exists():
                        continue
                    classified.append(_book_record(entry_dir))

    if _source_selected(OPEN_MANUAL_SOURCE_ID, OPEN_MANUAL_SOURCE_FAMILY, selected):
        open_manual_root: Path | None = None
        for _candidate in (
            source_data_root / f"{OPEN_MANUAL_SOURCE_ID}_hybrid",
            source_data_root / OPEN_MANUAL_SOURCE_ID,
        ):
            if _candidate.exists():
                open_manual_root = _candidate
                break
        if open_manual_root is not None:
            for entry_dir in sorted(d for d in open_manual_root.iterdir() if d.is_dir()):
                if not (entry_dir / "parsed_elements.json").exists():
                    continue
                classified.append(
                    _parsed_source_record(entry_dir, OPEN_MANUAL_SOURCE_ID, OPEN_MANUAL_SOURCE_FAMILY)
                )
        else:
            raw_root = source_data_root / f"_{OPEN_MANUAL_SOURCE_ID}_source"
            if raw_root.exists():
                for entry_dir in sorted(d for d in raw_root.iterdir() if d.is_dir()):
                    if not (entry_dir / "article_record.json").exists():
                        continue
                    classified.append(_open_manual_raw_record(entry_dir))

    if _source_selected("cholect50_case_library", "case_library", selected) and cholect50_root.exists():
        classified.extend(_case_library_records(cholect50_root))

    return classified


def run_stage1_classification(
    *,
    selected_sources: list[str] | None = None,
    sources_root: Path = SOURCES_ROOT,
    source_data_root: Path = SOURCE_DATA_ROOT,
    cholect50_root: Path = PROJECT_ROOT / "data" / "cholect50",
    resume: bool = False,
) -> tuple[Path, Path]:
    """Write the stage-1 classification inventory and manifest."""
    out_dir = kb_v2_stage_dir("stage1")
    out_dir.mkdir(parents=True, exist_ok=True)
    classified_path = out_dir / "classified_sources.jsonl"
    manifest_path = out_dir / "manifest.json"
    if resume and classified_path.exists() and manifest_path.exists():
        manifest = _read_json(manifest_path)
        requested_sources = sorted(
            {str(value).strip() for value in (selected_sources or []) if str(value).strip()}
        )
        resumed_sources = sorted(
            {str(value).strip() for value in (manifest.get("selected_sources") or []) if str(value).strip()}
        )
        if resumed_sources == requested_sources:
            return classified_path, manifest_path

    classified = classify_sources(
        selected_sources=selected_sources,
        sources_root=sources_root,
        source_data_root=source_data_root,
        cholect50_root=cholect50_root,
    )
    rows = [item.to_record() for item in classified]
    _write_jsonl(classified_path, rows)

    by_family = Counter(item.source_family for item in classified)
    by_route = Counter(item.ingest_route for item in classified)
    manifest = {
        "created_at": _now_iso(),
        "num_sources": len(classified),
        "num_ready": sum(1 for item in classified if item.status == "ready"),
        "num_skipped": sum(1 for item in classified if item.status != "ready"),
        "by_family": dict(by_family),
        "by_route": dict(by_route),
        "selected_sources": sorted(
            {str(value).strip() for value in (selected_sources or []) if str(value).strip()}
        ),
        "classified_sources_path": str(classified_path),
    }
    _write_json(manifest_path, manifest)
    return classified_path, manifest_path


def _load_classified_sources(classified_path: Path | None = None) -> list[ClassifiedSource]:
    path = classified_path or (kb_v2_stage_dir("stage1") / "classified_sources.jsonl")
    return [ClassifiedSource.from_record(row) for row in _read_jsonl(path)]


def _choose_html_asset(input_assets: dict[str, str]) -> Path | None:
    for key in ("printable_html", "raw_html"):
        asset = input_assets.get(key)
        if asset:
            path = Path(asset)
            if path.exists():
                return path
    return None


def _source_requires_docling(source: ClassifiedSource) -> bool:
    if source.status != "ready":
        return False
    if source.ingest_route == "mineru_parsed":
        return False
    if source.source_family == "case_library":
        return False
    if source.ingest_route == "statpearls_html_only":
        return False
    return bool(source.input_assets.get("pdf"))


def _html_table_to_markdown(table_tag: Any) -> str | None:
    rows: list[list[str]] = []
    header_rows = 0
    for tr in table_tag.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        values = [" ".join(cell.stripped_strings) for cell in cells]
        if not any(values):
            continue
        rows.append(values)
        if tr.find("th") is not None and header_rows == len(rows) - 1:
            header_rows += 1
    if not rows:
        return None
    num_cols = max(len(row) for row in rows)
    normalized = [row + [""] * (num_cols - len(row)) for row in rows]
    header = normalized[0]
    body = normalized[1:] if len(normalized) > 1 else []
    header_line = "| " + " | ".join(header) + " |"
    separator = "| " + " | ".join("---" for _ in header) + " |"
    lines = [header_line, separator]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_html_visual_assists(html_path: Path) -> dict[str, list[dict[str, Any]]]:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    tables: list[dict[str, Any]] = []
    figures: list[dict[str, Any]] = []

    for table in soup.find_all("table"):
        caption_tag = table.find("caption")
        caption = " ".join(caption_tag.stripped_strings) if caption_tag is not None else None
        markdown = _html_table_to_markdown(table)
        tables.append(
            {
                "caption": caption or None,
                "table_markdown": markdown,
                "table_html": str(table),
            }
        )

    seen_figure_nodes: set[int] = set()
    for figure in soup.find_all("figure"):
        seen_figure_nodes.add(id(figure))
        figcaption = figure.find("figcaption")
        caption = " ".join(figcaption.stripped_strings) if figcaption is not None else None
        if not caption:
            img = figure.find("img")
            if img is not None:
                caption = img.get("alt") or img.get("title")
        figures.append({"caption": caption or None})

    for img in soup.find_all("img"):
        parent_figure = img.find_parent("figure")
        if parent_figure is not None and id(parent_figure) in seen_figure_nodes:
            continue
        caption = img.get("alt") or img.get("title")
        if caption:
            figures.append({"caption": str(caption)})

    return {"tables": tables, "figures": figures}


def _statpearls_html_to_typed_elements(source: ClassifiedSource, html_path: Path) -> list[TypedElement]:
    html_text = html_path.read_bytes()
    sections = extract_sections(html_text)
    elements: list[TypedElement] = []

    for idx, section in enumerate(sections, start=1):
        heading = str(section.get("heading") or "").strip()
        cleaned = clean_text(str(section.get("raw_text") or ""))
        if heading:
            elements.append(
                TypedElement(
                    element_type="heading",
                    text=heading,
                    caption=None,
                    page_num=idx,
                    entry_id=source.entry_id,
                    source_family=source.source_family,
                    source_id=source.source_id,
                    heading_level=1,
                )
            )
        if cleaned:
            elements.append(
                TypedElement(
                    element_type="text",
                    text=cleaned,
                    caption=None,
                    page_num=idx,
                    entry_id=source.entry_id,
                    source_family=source.source_family,
                    source_id=source.source_id,
                )
            )

    assists = _extract_html_visual_assists(html_path)
    for idx, table in enumerate(assists["tables"], start=1):
        caption = table.get("caption")
        markdown = table.get("table_markdown")
        text_parts = [part for part in (caption, markdown) if part]
        elements.append(
            TypedElement(
                element_type="table",
                text="\n\n".join(text_parts) if text_parts else "(table)",
                caption=str(caption) if caption else None,
                page_num=max(1, idx),
                entry_id=source.entry_id,
                source_family=source.source_family,
                source_id=source.source_id,
                table_markdown=str(markdown) if markdown else None,
                table_html=str(table.get("table_html") or ""),
                table_extraction_status="html_backfill",
            )
        )
    for idx, figure in enumerate(assists["figures"], start=1):
        caption = figure.get("caption")
        elements.append(
            TypedElement(
                element_type="figure",
                text=str(caption or ""),
                caption=str(caption) if caption else None,
                page_num=max(1, idx),
                entry_id=source.entry_id,
                source_family=source.source_family,
                source_id=source.source_id,
            )
        )
    return elements


def _case_record_text(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    answer = row.get("answer")
    if isinstance(answer, list):
        answer_text = "; ".join(str(item) for item in answer if str(item).strip())
    elif isinstance(answer, dict):
        answer_text = json.dumps(answer, ensure_ascii=False, sort_keys=True)
    else:
        answer_text = str(answer or "").strip()
    context = row.get("context") or {}
    metadata = row.get("metadata") or {}
    phase_hint = str(context.get("phase_hint") or "").strip()
    surgery_type = str(context.get("surgery_type") or "").strip()
    video_id = str(metadata.get("video_id") or context.get("video_id") or "").strip()
    frame_id = str(metadata.get("frame_id") or "").strip()
    parts = [
        f"Dataset: {metadata.get('dataset')}" if metadata.get("dataset") else "",
        f"Surgery type: {surgery_type}" if surgery_type else "",
        f"Video: {video_id}" if video_id else "",
        f"Frame: {frame_id}" if frame_id else "",
        f"Phase hint: {phase_hint}" if phase_hint else "",
        f"Action triplets: {answer_text}" if answer_text else "",
    ]
    return "\n".join(part for part in parts if part), {
        "video_id": video_id,
        "frame_id": frame_id,
        "phase_hint": phase_hint,
        "surgery_type": surgery_type,
        "media": row.get("media") or [],
        "split": metadata.get("split"),
        "labels": answer,
    }


def _case_jsonl_to_typed_elements(source: ClassifiedSource, jsonl_path: Path) -> list[TypedElement]:
    rows = _read_jsonl(jsonl_path)
    elements: list[TypedElement] = []
    for idx, row in enumerate(rows, start=1):
        text, metadata = _case_record_text(row)
        image_path = None
        for media in row.get("media") or []:
            if isinstance(media, dict) and str(media.get("kind") or "") == "image":
                image_path = str(media.get("path") or "") or None
                break
        elements.append(
            TypedElement(
                element_type="case",
                text=text,
                caption=None,
                page_num=1,
                entry_id=source.entry_id,
                source_family=source.source_family,
                source_id=source.source_id,
                image_path=image_path,
                metadata={"row_index": idx, **metadata},
            )
        )
    return elements


def _mineru_parsed_to_typed_elements(
    source: ClassifiedSource,
    parsed_path: Path,
) -> list[TypedElement]:
    """Load parsed_elements.json from MinerU and convert to TypedElement list."""
    raw_elements = json.loads(parsed_path.read_text(encoding="utf-8"))
    elements: list[TypedElement] = []
    for item in raw_elements:
        etype = str(item.get("element_type") or "text")
        elements.append(TypedElement(
            element_type=etype,
            text=str(item.get("text") or ""),
            caption=item.get("caption"),
            page_num=int(item.get("page_num") or 1),
            entry_id=source.entry_id,
            source_family=source.source_family,
            source_id=source.source_id,
            heading_level=_coerce_int(item.get("heading_level")),
            image_path=item.get("image_path"),
            context_before=str(item.get("context_before") or ""),
            context_after=str(item.get("context_after") or ""),
            bbox=[float(v) for v in item["bbox"]] if item.get("bbox") else None,
            table_markdown=item.get("table_markdown"),
            table_html=item.get("table_html"),
            table_extraction_status=item.get("table_extraction_status"),
            table_extraction_confidence=(
                float(item["table_extraction_confidence"])
                if item.get("table_extraction_confidence") is not None else None
            ),
        ))
    return elements


def run_stage2_layout(
    *,
    classified_path: Path | None = None,
    resume: bool = False,
) -> tuple[Path, Path]:
    """Parse discovered sources into typed layout elements."""
    sources = _load_classified_sources(classified_path)
    out_root = kb_v2_stage_dir("stage2")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    processed = 0
    html_fallbacks = 0
    skipped = 0
    failures: list[dict[str, str]] = []
    docling_preflight: dict[str, Any] | None = None

    pending_pdf_sources = []
    runnable_sources = [source for source in sources if source.status == "ready"]
    for source in sources:
        if not _source_requires_docling(source):
            continue
        out_dir = out_root / source.source_id / source.entry_id
        typed_path = out_dir / "typed_elements.jsonl"
        meta_path = out_dir / "layout_meta.json"
        if resume and typed_path.exists() and meta_path.exists():
            continue
        pending_pdf_sources.append(source)

    if pending_pdf_sources:
        include_ocr = any(
            pdf_needs_ocr(Path(source.input_assets["pdf"]))
            for source in pending_pdf_sources
            if source.input_assets.get("pdf")
        )
        try:
            artifacts_path = ensure_docling_artifacts(include_ocr=include_ocr)
            docling_preflight = {
                "status": "ready",
                "artifacts_path": str(artifacts_path),
                "include_ocr": include_ocr,
                "num_pdf_sources": len(pending_pdf_sources),
            }
        except Exception as exc:
            docling_preflight = {
                "status": "deferred",
                "include_ocr": include_ocr,
                "num_pdf_sources": len(pending_pdf_sources),
                "error": str(exc),
            }

    for source in sources:
        if source.status != "ready":
            skipped += 1
            continue
        source_idx = processed + 1
        total_sources = len(runnable_sources)
        print(f"  [{source_idx}/{total_sources}] stage2 {source.source_id}/{source.entry_id}")
        out_dir = out_root / source.source_id / source.entry_id
        typed_path = out_dir / "typed_elements.jsonl"
        meta_path = out_dir / "layout_meta.json"
        if resume and typed_path.exists() and meta_path.exists():
            elements = [TypedElement.from_record(row) for row in _read_jsonl(typed_path)]
            markdown_info = _write_markdown_debug_artifacts(
                out_dir=out_dir,
                source=source,
                elements=elements,
                stage_name="stage2_layout",
            )
            meta = _read_json(meta_path)
            meta.update(markdown_info)
            _write_json(meta_path, meta)
            processed += 1
            print(f"    resumed {len(elements)} elements")
            continue

        elements: list[TypedElement] = []
        layout_mode = source.ingest_route
        html_path = _choose_html_asset(source.input_assets)
        try:
            if source.ingest_route == "mineru_parsed":
                parsed_path = Path(source.input_assets["parsed_elements"])
                elements = _mineru_parsed_to_typed_elements(source, parsed_path)
            elif source.source_family == "case_library":
                jsonl_path = Path(source.input_assets["jsonl"])
                elements = _case_jsonl_to_typed_elements(source, jsonl_path)
            elif source.ingest_route == "statpearls_html_only":
                if html_path is None:
                    raise FileNotFoundError(f"No HTML asset found for {source.entry_id}")
                elements = _statpearls_html_to_typed_elements(source, html_path)
            else:
                pdf_path = Path(source.input_assets["pdf"])
                asset_out = out_dir / "assets"
                parsed = parse_document(pdf_path, output_dir=str(asset_out))
                elements = [
                    TypedElement.from_parsed_element(
                        element,
                        entry_id=source.entry_id,
                        source_family=source.source_family,
                        source_id=source.source_id,
                    )
                    for element in parsed
                ]
        except Exception as exc:
            if source.source_family == "statpearls" and html_path is not None:
                elements = _statpearls_html_to_typed_elements(source, html_path)
                layout_mode = "statpearls_html_fallback"
                html_fallbacks += 1
                print(f"    html fallback after PDF parse error: {exc}")
            else:
                failures.append({"entry_id": source.entry_id, "error": str(exc)})
                print(f"    FAILED: {exc}")
                continue

        _write_jsonl(typed_path, [element.to_record() for element in elements])
        markdown_info = _write_markdown_debug_artifacts(
            out_dir=out_dir,
            source=source,
            elements=elements,
            stage_name="stage2_layout",
        )
        _write_json(
            meta_path,
            {
                "created_at": _now_iso(),
                "entry_id": source.entry_id,
                "source_id": source.source_id,
                "source_family": source.source_family,
                "layout_mode": layout_mode,
                "num_elements": len(elements),
                "html_asset": str(html_path) if html_path is not None else None,
                **markdown_info,
            },
        )
        processed += 1
        print(f"    wrote {len(elements)} elements ({layout_mode})")

    _write_json(
        manifest_path,
        {
            "created_at": _now_iso(),
            "processed": processed,
            "skipped": skipped,
            "html_fallbacks": html_fallbacks,
            "failures": failures,
            "docling_preflight": docling_preflight,
        },
    )
    return out_root, manifest_path


def _normalize_caption(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


_DOCUMENT_CAPTION_RE = re.compile(
    r"^\s*(?P<label>(?P<prefix>(?i:Table|Tab\.?|Figure|Fig\.?))\s+"
    r"[A-Z]?\d+(?:\.\d+)?[A-Za-z]?)(?:\s*(?::|\.(?!\d))|\s+)"
    r"\s*(?P<title>[A-Z0-9].{3,260})$",
)
_TABLE_REFERENCE_LABEL_RE = re.compile(
    r"\b(?P<label>(?i:Table|Tab\.?)\s+[A-Z]?\d+(?:\.\d+)?[A-Za-z]?)\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_MAX_TABLE_MENTIONS_PER_ELEMENT = 4
_MAX_TABLE_MENTION_CHARS = 400
_MIN_TABLE_MENTION_CHARS = 30


@dataclass(frozen=True)
class _DocumentCaptionCandidate:
    kind: str
    label: str
    caption: str
    element_index: int
    page_num: int


def _caption_kind(prefix: str) -> str:
    return "figure" if prefix.lower().startswith(("fig", "figure")) else "table"


def _normalize_caption_label(label: str) -> str:
    value = re.sub(r"\s+", " ", label.strip()).lower()
    value = re.sub(r"^tab\.?(?=\s|$)", "table", value)
    value = re.sub(r"^fig\.?(?=\s|$)", "figure", value)
    return value


def _split_reference_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for line in str(text or "").splitlines():
        collapsed = re.sub(r"\s+", " ", line).strip()
        if collapsed:
            sentences.extend(_SENTENCE_SPLIT_RE.split(collapsed))
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _caption_candidate_from_text(
    text: str,
    *,
    element_index: int,
    page_num: int,
) -> _DocumentCaptionCandidate | None:
    """Return a caption candidate when a text block itself is caption-shaped."""
    value = re.sub(r"\s+", " ", str(text or "").strip())
    if not value or len(value) > 320:
        return None
    match = _DOCUMENT_CAPTION_RE.match(value)
    if not match:
        return None
    prefix = match.group("prefix")
    label = match.group("label")
    return _DocumentCaptionCandidate(
        kind=_caption_kind(prefix),
        label=_normalize_caption_label(label),
        caption=value,
        element_index=element_index,
        page_num=int(page_num or 1),
    )


def _build_document_caption_index(
    elements: list[TypedElement],
) -> list[_DocumentCaptionCandidate]:
    """Collect explicit Table/Figure caption text blocks once per document."""
    candidates: list[_DocumentCaptionCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for idx, element in enumerate(elements):
        if element.element_type not in {"text", "heading"}:
            continue
        candidate = _caption_candidate_from_text(
            element.text,
            element_index=idx,
            page_num=element.page_num,
        )
        if candidate is None:
            continue
        key = (
            candidate.kind,
            candidate.label,
            _normalize_caption(candidate.caption),
        )
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    return candidates


def _table_self_caption_candidate(
    element: TypedElement,
    *,
    element_index: int,
) -> _DocumentCaptionCandidate | None:
    """Recover table captions embedded as the first markdown/text row."""
    if element.element_type != "table":
        return None
    for value in (element.table_markdown, element.text):
        if not value:
            continue
        first_line = str(value).strip().splitlines()[0] if str(value).strip() else ""
        first_cell = first_line.strip().strip("|").split("|", 1)[0].strip()
        candidate = _caption_candidate_from_text(
            first_cell,
            element_index=element_index,
            page_num=element.page_num,
        )
        if candidate is not None and candidate.kind == "table":
            return candidate
    return None


def _apply_caption_candidate(
    element: TypedElement,
    candidate: _DocumentCaptionCandidate,
    *,
    source: str,
) -> None:
    element.caption = candidate.caption
    element.metadata["caption_source"] = source
    element.metadata["caption_label"] = candidate.label
    if element.element_type == "figure" and not element.text.strip():
        parts = [element.caption, element.context_before, element.context_after]
        element.text = "\n".join(part for part in parts if part)


def _table_label_from_element(element: TypedElement) -> str | None:
    caption = str(element.caption or "").strip()
    if caption:
        candidate = _caption_candidate_from_text(
            caption,
            element_index=0,
            page_num=element.page_num,
        )
        if candidate is not None and candidate.kind == "table":
            return candidate.label
        match = _TABLE_REFERENCE_LABEL_RE.search(caption)
        if match:
            return _normalize_caption_label(match.group("label"))
    metadata_label = element.metadata.get("caption_label")
    if metadata_label:
        return _normalize_caption_label(str(metadata_label))
    return None


def _assign_table_descriptions_from_captions_and_mentions(
    elements: list[TypedElement],
) -> int:
    """Build table descriptions only from real captions and text references."""
    assigned = 0
    for element in elements:
        if element.element_type != "table":
            continue

        caption = str(element.caption or "").strip()
        mentions_value = element.metadata.get("mentions")
        mentions = (
            [
                str(value).strip()
                for value in mentions_value
                if str(value).strip()
            ]
            if isinstance(mentions_value, list)
            else []
        )

        parts: list[str] = []
        if caption:
            parts.append(caption)
        for mention in mentions:
            if mention not in parts:
                parts.append(mention)

        if not parts:
            continue

        element.metadata["description"] = " ".join(parts)
        if caption and mentions:
            element.metadata["description_source"] = "caption_and_document_table_reference"
        elif caption:
            element.metadata["description_source"] = "caption"
        else:
            element.metadata["description_source"] = "document_table_reference"
        assigned += 1
    return assigned


def _assign_table_mentions_from_document(
    elements: list[TypedElement],
) -> dict[str, int]:
    """Attach narrative table references as table mentions."""
    label_to_tables: dict[str, list[TypedElement]] = {}
    for element in elements:
        if element.element_type != "table":
            continue
        label = _table_label_from_element(element)
        if not label:
            continue
        label_to_tables.setdefault(label, []).append(element)

    stats = {
        "table_mention_sentences_indexed": 0,
        "table_mentions_assigned_from_document": 0,
        "tables_with_mentions_from_document": 0,
    }
    if not label_to_tables:
        return stats

    mentions_by_label: dict[str, list[str]] = {label: [] for label in label_to_tables}
    seen_by_label: dict[str, set[str]] = {label: set() for label in label_to_tables}
    for element in elements:
        if element.element_type != "text":
            continue
        for sentence in _split_reference_sentences(element.text):
            if not (_MIN_TABLE_MENTION_CHARS <= len(sentence) <= _MAX_TABLE_MENTION_CHARS):
                continue
            if _caption_candidate_from_text(
                sentence,
                element_index=0,
                page_num=element.page_num,
            ):
                continue
            labels = {
                _normalize_caption_label(match.group("label"))
                for match in _TABLE_REFERENCE_LABEL_RE.finditer(sentence)
            }
            for label in sorted(labels):
                if label not in mentions_by_label:
                    continue
                if len(mentions_by_label[label]) >= _MAX_TABLE_MENTIONS_PER_ELEMENT:
                    continue
                if sentence in seen_by_label[label]:
                    continue
                mentions_by_label[label].append(sentence)
                seen_by_label[label].add(sentence)
                stats["table_mention_sentences_indexed"] += 1

    for label, mentions in mentions_by_label.items():
        if not mentions:
            continue
        for table in label_to_tables[label]:
            existing = table.metadata.get("mentions")
            merged = (
                [str(value).strip() for value in existing if str(value).strip()]
                if isinstance(existing, list)
                else []
            )
            added = 0
            for mention in mentions:
                cleaned = str(mention).strip()
                if not cleaned or cleaned in merged:
                    continue
                if len(merged) >= _MAX_TABLE_MENTIONS_PER_ELEMENT:
                    break
                merged.append(cleaned)
                added += 1
            if not merged:
                continue
            table.metadata["mentions"] = merged
            if added:
                stats["tables_with_mentions_from_document"] += 1
                stats["table_mentions_assigned_from_document"] += added

    return stats


def _assign_document_caption_index(
    elements: list[TypedElement],
    *,
    max_index_distance: int = 8,
    max_page_distance: int = 4,
) -> dict[str, int]:
    """Assign document-level caption candidates to nearby uncaptioned visuals.

    This repairs parser output where a caption survived as a standalone text
    element, while the following table/figure element has ``caption=None``.
    Existing visual captions are never overwritten.
    """
    candidates = _build_document_caption_index(elements)
    stats = {
        "document_caption_candidates": len(candidates),
        "captions_assigned_from_document_index": 0,
        "table_captions_assigned_from_document_index": 0,
        "figure_captions_assigned_from_document_index": 0,
        "table_captions_recovered_from_self_text": 0,
        "table_mention_sentences_indexed": 0,
        "table_mentions_assigned_from_document": 0,
        "tables_with_mentions_from_document": 0,
        "table_descriptions_from_caption_or_mentions": 0,
    }

    by_kind: dict[str, list[_DocumentCaptionCandidate]] = {"table": [], "figure": []}
    for candidate in candidates:
        by_kind[candidate.kind].append(candidate)

    for idx, element in enumerate(elements):
        if element.element_type not in {"table", "figure"}:
            continue
        if str(element.caption or "").strip():
            continue

        self_candidate = _table_self_caption_candidate(element, element_index=idx)
        if self_candidate is not None:
            _apply_caption_candidate(
                element,
                self_candidate,
                source="table_self_text",
            )
            stats["table_captions_recovered_from_self_text"] += 1
            continue

        kind_candidates = by_kind.get(element.element_type, [])
        best: tuple[tuple[int, int, int], _DocumentCaptionCandidate] | None = None
        for candidate in kind_candidates:
            index_distance = abs(idx - candidate.element_index)
            page_distance = abs(int(element.page_num or 1) - candidate.page_num)
            if index_distance > max_index_distance or page_distance > max_page_distance:
                continue
            # Prefer preceding captions, then nearest element, then same-page.
            follows_caption = 0 if candidate.element_index <= idx else 1
            score = (follows_caption, index_distance, page_distance)
            if best is None or score < best[0]:
                best = (score, candidate)
        if best is None:
            continue

        candidate = best[1]
        _apply_caption_candidate(
            element,
            candidate,
            source="document_caption_index",
        )
        stats["captions_assigned_from_document_index"] += 1
        stats[f"{element.element_type}_captions_assigned_from_document_index"] += 1

    mention_stats = _assign_table_mentions_from_document(elements)
    stats.update(mention_stats)
    stats["table_descriptions_from_caption_or_mentions"] = (
        _assign_table_descriptions_from_captions_and_mentions(elements)
    )
    return stats


def run_stage3_visual_handling(
    *,
    classified_path: Path | None = None,
    resume: bool = False,
) -> tuple[Path, Path]:
    """Backfill captions/tables and compute visual QC summaries."""
    sources = _load_classified_sources(classified_path)
    stage2_root = kb_v2_stage_dir("stage2")
    out_root = kb_v2_stage_dir("stage3")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    processed = 0
    qc_rows: list[dict[str, Any]] = []
    total_sources = sum(
        1
        for source in sources
        if (stage2_root / source.source_id / source.entry_id / "typed_elements.jsonl").exists()
    )

    for source in sources:
        typed_path = stage2_root / source.source_id / source.entry_id / "typed_elements.jsonl"
        if not typed_path.exists():
            continue
        source_idx = processed + 1
        print(f"  [{source_idx}/{total_sources}] stage3 {source.source_id}/{source.entry_id}")
        out_dir = out_root / source.source_id / source.entry_id
        handled_path = out_dir / "handled_elements.jsonl"
        qc_path = out_dir / "qc_summary.json"
        if resume and handled_path.exists() and qc_path.exists():
            elements = [TypedElement.from_record(row) for row in _read_jsonl(handled_path)]
            markdown_info = _write_markdown_debug_artifacts(
                out_dir=out_dir,
                source=source,
                elements=elements,
                stage_name="stage3_elements",
            )
            qc_summary = _read_json(qc_path)
            qc_summary.update(markdown_info)
            _write_json(qc_path, qc_summary)
            processed += 1
            print(f"    resumed {len(elements)} handled elements")
            continue

        elements = [TypedElement.from_record(row) for row in _read_jsonl(typed_path)]
        html_path = _choose_html_asset(source.input_assets)
        assists = _extract_html_visual_assists(html_path) if html_path is not None else {"tables": [], "figures": []}
        table_idx = 0
        figure_idx = 0
        mismatches = 0

        for element in elements:
            if element.element_type == "table":
                html_table = assists["tables"][table_idx] if table_idx < len(assists["tables"]) else None
                if html_table is not None:
                    html_caption = html_table.get("caption")
                    if element.caption and html_caption and _normalize_caption(element.caption) != _normalize_caption(html_caption):
                        mismatches += 1
                    if not element.caption:
                        element.caption = html_caption
                    if not element.table_markdown:
                        markdown = html_table.get("table_markdown")
                        element.table_markdown = str(markdown) if markdown else None
                    if not element.table_html:
                        html = html_table.get("table_html")
                        element.table_html = str(html) if html else None
                    if not element.text.strip():
                        parts = [part for part in (element.caption, element.table_markdown) if part]
                        element.text = "\n\n".join(parts) if parts else "(table)"
                    if element.table_extraction_status is None and element.table_markdown:
                        element.table_extraction_status = "html_backfill"
                table_idx += 1
            elif element.element_type == "figure":
                html_figure = assists["figures"][figure_idx] if figure_idx < len(assists["figures"]) else None
                if html_figure is not None:
                    html_caption = html_figure.get("caption")
                    if element.caption and html_caption and _normalize_caption(element.caption) != _normalize_caption(html_caption):
                        mismatches += 1
                    if not element.caption:
                        element.caption = html_caption
                    if not element.text.strip() and element.caption:
                        parts = [element.caption, element.context_before, element.context_after]
                        element.text = "\n".join(part for part in parts if part)
                figure_idx += 1

        document_caption_stats = _assign_document_caption_index(elements)

        visual_elements = [element for element in elements if element.element_type in {"figure", "table"}]
        captioned = [element for element in visual_elements if str(element.caption or "").strip()]
        image_backed_only = [
            element
            for element in elements
            if element.element_type == "table" and element.table_extraction_status == "image_backed_only"
        ]
        missing_assets = [
            element.image_path
            for element in visual_elements
            if element.image_path and not Path(element.image_path).exists()
        ]
        qc_summary = {
            "created_at": _now_iso(),
            "entry_id": source.entry_id,
            "source_id": source.source_id,
            "num_visual_elements": len(visual_elements),
            "num_captioned_visual_elements": len(captioned),
            "caption_coverage": (
                round(len(captioned) / len(visual_elements), 4) if visual_elements else 1.0
            ),
            "num_image_backed_only_tables": len(image_backed_only),
            "missing_asset_paths": missing_assets,
            "html_visual_backfill_available": bool(assists["tables"] or assists["figures"]),
            "html_pdf_mismatches": mismatches,
            **document_caption_stats,
        }
        _write_jsonl(handled_path, [element.to_record() for element in elements])
        markdown_info = _write_markdown_debug_artifacts(
            out_dir=out_dir,
            source=source,
            elements=elements,
            stage_name="stage3_elements",
        )
        qc_summary.update(markdown_info)
        _write_json(qc_path, qc_summary)
        qc_rows.append(qc_summary)
        processed += 1
        print(
            "    wrote "
            f"{len(elements)} handled elements "
            f"(caption_coverage={qc_summary['caption_coverage']:.2f}, "
            f"html_mismatches={qc_summary['html_pdf_mismatches']})"
        )

    _write_json(
        manifest_path,
        {
            "created_at": _now_iso(),
            "processed": processed,
            "entries": qc_rows,
        },
    )
    return out_root, manifest_path


def _classification_to_doc_record(source: ClassifiedSource) -> dict[str, Any]:
    record = {
        "document_type": source.document_type,
        "source_family": source.source_family,
        "procedure": source.procedure,
        "tier": 1 if source.source_family == "case_library" else 2,
        "license": source.license,
        "title": source.title,
        "year": source.year,
    }
    record.update(source.metadata)
    return record


def _case_elements_to_chunk_items(
    source: ClassifiedSource,
    elements: list[TypedElement],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx, element in enumerate(elements):
        metadata = dict(element.metadata)
        phase_hint = str(metadata.get("phase_hint") or "").strip()
        section_path = [part for part in ("Case Library", phase_hint or None) if part]
        image_path = element.image_path
        items.append(
            {
                "item_id": f"{source.source_id}__{source.entry_id}__ch{idx:04d}",
                "entry_id": source.entry_id,
                "source_id": source.source_id,
                "source_type": "case_record",
                "document_type": source.document_type,
                "doc_type": "case",
                "knowledge_type": None,
                "procedure": source.procedure or ["cholecystectomy"],
                "tier": 1,
                "license": source.license,
                "title": source.title,
                "year": source.year,
                "page_num": 1,
                "total_pages": 1,
                "section_heading": phase_hint or "Case Library",
                "section_path": section_path,
                "section_level": len(section_path),
                "breadcrumb": section_path,
                "element_type": "case",
                "caption": None,
                "image_path": image_path,
                "image_embedding_ready": False,
                "table_markdown": None,
                "table_caption": None,
                "table_extraction_status": None,
                "table_extraction_confidence": None,
                "granularity": "case",
                "chunk_type": "case_frame",
                "parent_id": None,
                "text": element.text,
                "video_id": metadata.get("video_id"),
                "frame_id": metadata.get("frame_id"),
                "frame_ids": [str(metadata["frame_id"])] if metadata.get("frame_id") not in (None, "") else [],
                "split": metadata.get("split"),
                "labels": metadata.get("labels"),
            }
        )
    return items


def _apply_visual_metadata_to_chunk_items(
    elements: list[TypedElement],
    items: list[dict[str, Any]],
) -> None:
    """Carry Stage-3 visual metadata onto matching Stage-4 visual chunks."""
    visual_elements = [
        (idx, element)
        for idx, element in enumerate(elements)
        if element.element_type in {"table", "figure"}
    ]
    used_element_indexes: set[int] = set()

    def _score_match(element: TypedElement, item: dict[str, Any]) -> int:
        score = 0
        if int(element.page_num or 1) != int(item.get("page_num") or 1):
            score += 20
        if _normalize_caption(element.caption) == _normalize_caption(item.get("caption")):
            score -= 10
        elif element.caption and item.get("caption"):
            score += 50
        if element.image_path and item.get("image_path"):
            score += 0 if str(element.image_path) == str(item.get("image_path")) else 30
        if element.table_markdown and item.get("table_markdown"):
            score += 0 if element.table_markdown == item.get("table_markdown") else 15
        return score

    def _has_strong_match(element: TypedElement, item: dict[str, Any]) -> bool:
        element_caption = _normalize_caption(element.caption)
        item_caption = _normalize_caption(item.get("caption"))
        if element_caption and item_caption and element_caption == item_caption:
            return True
        if element.image_path and item.get("image_path"):
            return str(element.image_path) == str(item.get("image_path"))
        if element.table_markdown and item.get("table_markdown"):
            return element.table_markdown == item.get("table_markdown")
        return False

    for item in items:
        if item.get("element_type") not in {"table", "figure"}:
            continue
        candidates = [
            (idx, element)
            for idx, element in visual_elements
            if idx not in used_element_indexes
            and element.element_type == item.get("element_type")
        ]
        if not candidates:
            continue
        strong_candidates = [
            (idx, element)
            for idx, element in candidates
            if _has_strong_match(element, item)
        ]
        if not strong_candidates:
            continue
        best_idx, element = min(
            strong_candidates,
            key=lambda pair: (_score_match(pair[1], item), pair[0]),
        )
        used_element_indexes.add(best_idx)
        metadata = dict(element.metadata)
        for key in (
            "caption_source",
            "caption_label",
            "description",
            "description_source",
        ):
            if key in metadata and metadata[key] not in (None, ""):
                item[key] = metadata[key]
        mentions = metadata.get("mentions")
        if isinstance(mentions, list) and mentions:
            item["mentions"] = [
                str(value).strip() for value in mentions if str(value).strip()
            ]
            if item["mentions"] and not item.get("description"):
                item["description"] = " ".join(item["mentions"])
                item["description_source"] = (
                    "document_table_reference"
                    if item.get("element_type") == "table"
                    else "document_figure_reference"
                )


def run_stage4_chunking(
    *,
    classified_path: Path | None = None,
    target_tokens: int | None = None,
    config: ChunkingConfig | None = None,
    resume: bool = False,
) -> tuple[Path, Path]:
    """Chunk handled elements into retrieval items."""
    if config is not None and target_tokens is not None:
        raise ValueError("Pass either config= or target_tokens=, not both.")
    if config is None:
        config = ChunkingConfig(max_tokens=target_tokens) if target_tokens else DEFAULT_CHUNKING_CONFIG

    sources = _load_classified_sources(classified_path)
    stage3_root = kb_v2_stage_dir("stage3")
    out_root = kb_v2_stage_dir("stage4")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"

    grouped_rows: dict[str, list[dict[str, Any]]] = {}
    source_counts: dict[str, int] = {}
    for source in sources:
        handled_path = stage3_root / source.source_id / source.entry_id / "handled_elements.jsonl"
        if not handled_path.exists():
            continue
        rows = grouped_rows.setdefault(source.source_id, [])
        elements = [TypedElement.from_record(row) for row in _read_jsonl(handled_path)]
        if source.source_family == "case_library":
            items = _case_elements_to_chunk_items(source, elements)
        else:
            parsed = [element.to_parsed_element() for element in elements]
            items = build_items_from_parsed_elements(
                parsed,
                source_id=source.source_id,
                entry_id=source.entry_id,
                record=_classification_to_doc_record(source),
                config=config,
            )
            _apply_visual_metadata_to_chunk_items(elements, items)
        rows.extend(items)
        source_counts[source.source_id] = source_counts.get(source.source_id, 0) + len(items)

    for source_id, rows in grouped_rows.items():
        source_dir = out_root / source_id
        chunks_path = source_dir / "chunks.jsonl"
        if resume and chunks_path.exists():
            continue
        _write_jsonl(chunks_path, rows)

    _write_json(
        manifest_path,
        {
            "created_at": _now_iso(),
            "source_chunk_counts": source_counts,
            "chunking_config": {
                "max_tokens": config.max_tokens,
                "min_tokens": config.min_tokens,
                "overlap_tokens": config.overlap_tokens,
                "prepend_breadcrumb": config.prepend_breadcrumb,
            },
        },
    )
    return out_root, manifest_path


def run_stage5_metadata_embedding(
    *,
    embed_model: str = "jina-v4",
    embed_dim: int | None = None,
    batch_size: int = 8,
    device: str | None = None,
    table_text_mode: str = "caption-first",
    table_image_model: str = "none",
    table_image_model_name: str = "vidore/colpali-v1.3",
    table_image_batch_size: int = 2,
    resume: bool = False,
    model_config: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> tuple[Path, Path]:
    """Run metadata cleanup plus text embedding for every source chunk file."""
    stage4_root = kb_v2_stage_dir("stage4")
    out_root = kb_v2_stage_dir("stage5")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    processed_sources: list[dict[str, Any]] = []

    for source_dir in sorted(d for d in stage4_root.iterdir() if d.is_dir()):
        chunks_path = source_dir / "chunks.jsonl"
        if not chunks_path.exists():
            continue
        out_dir = out_root / source_dir.name
        items_path = out_dir / "items.jsonl"
        embeddings_path = out_dir / "embeddings.npy"
        if resume and items_path.exists() and embeddings_path.exists():
            processed_sources.append(
                {
                    "source_id": source_dir.name,
                    "items_path": str(items_path),
                    "embeddings_path": str(embeddings_path),
                    "resumed": True,
                }
            )
            continue

        rows = _read_jsonl(chunks_path)
        purged = purge_records(rows)  # clip sources are never deduplicated
        _write_jsonl(items_path, purged)
        embeddings, item_ids = run_embedding(
            input_path=str(items_path),
            output_dir=str(out_dir),
            model=embed_model,
            dim=embed_dim,
            batch_size=batch_size,
            device=device,
            table_text_mode=table_text_mode,
            table_image_model=table_image_model,
            table_image_model_name=table_image_model_name,
            table_image_batch_size=table_image_batch_size,
            model_config=model_config,
            remote_endpoint=remote_endpoint,
            remote_api_key=remote_api_key,
        )
        processed_sources.append(
            {
                "source_id": source_dir.name,
                "num_input_rows": len(rows),
                "num_items": len(purged),
                "num_embeddings": int(embeddings.shape[0]) if isinstance(embeddings, np.ndarray) and embeddings.size else 0,
                "num_item_ids": len(item_ids),
                "items_path": str(items_path),
                "embeddings_path": str(out_dir / "embeddings.npy"),
                "item_ids_path": str(out_dir / "item_ids.json"),
                "caption_coverage": (
                    round(
                        sum(1 for row in purged if str(row.get("caption") or "").strip())
                        / len(purged),
                        4,
                    )
                    if purged else 1.0
                ),
            }
        )

    _write_json(
        manifest_path,
        {
            "created_at": _now_iso(),
            "processed_sources": processed_sources,
            "embed_model": embed_model,
            "table_text_mode": table_text_mode,
        },
    )
    return out_root, manifest_path


def build_stage_output_index(
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Merge stage-5 source artifacts and build the final flat index."""
    stage5_root = kb_v2_stage_dir("stage5")
    output_root = kb_v2_stage_dir("output")
    manifest_path = output_root / "manifest.json"
    if resume and manifest_path.exists():
        return _read_json(manifest_path)

    all_items: list[dict[str, Any]] = []
    all_embeddings: list[np.ndarray] = []
    all_ids: list[str] = []
    all_image_embeddings: list[np.ndarray] = []
    all_image_ids: list[str] = []
    all_table_embeddings: list[np.ndarray] = []
    all_table_ids: list[str] = []

    for source_dir in sorted(d for d in stage5_root.iterdir() if d.is_dir()):
        items_path = source_dir / "items.jsonl"
        emb_path = source_dir / "embeddings.npy"
        ids_path = source_dir / "item_ids.json"
        image_emb_path = source_dir / "image_embeddings.npy"
        image_ids_path = source_dir / "image_item_ids.json"
        table_emb_path = source_dir / "table_image_embeddings.npy"
        table_ids_path = source_dir / "table_image_item_ids.json"

        if not items_path.exists() or not emb_path.exists() or not ids_path.exists():
            continue

        items = _read_jsonl(items_path)
        embeddings = np.load(str(emb_path)).astype(np.float32)
        item_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        all_items.extend(items)
        all_embeddings.append(embeddings)
        all_ids.extend(str(item_id) for item_id in item_ids)

        if image_emb_path.exists() and image_ids_path.exists():
            all_image_embeddings.append(np.load(str(image_emb_path)).astype(np.float32))
            all_image_ids.extend(json.loads(image_ids_path.read_text(encoding="utf-8")))
        elif table_emb_path.exists() and table_ids_path.exists():
            all_image_embeddings.append(np.load(str(table_emb_path)).astype(np.float32))
            all_image_ids.extend(json.loads(table_ids_path.read_text(encoding="utf-8")))

        if table_emb_path.exists() and table_ids_path.exists():
            all_table_embeddings.append(np.load(str(table_emb_path)).astype(np.float32))
            all_table_ids.extend(json.loads(table_ids_path.read_text(encoding="utf-8")))

    if not all_items or not all_embeddings:
        raise ValueError("No stage-5 artifacts found for final KB-v2 index build.")

    merge_root = KB_V2_ROOT / "output" / "_merged"
    merge_root.mkdir(parents=True, exist_ok=True)
    merged_items_path = merge_root / "items.jsonl"
    merged_emb_path = merge_root / "embeddings.npy"
    merged_ids_path = merge_root / "item_ids.json"
    _write_jsonl(merged_items_path, all_items)
    np.save(str(merged_emb_path), np.vstack(all_embeddings).astype(np.float32))
    merged_ids_path.write_text(json.dumps(all_ids), encoding="utf-8")

    merged_image_emb_path: Path | None = None
    merged_image_ids_path: Path | None = None
    if all_image_embeddings and all_image_ids:
        merged_image_emb_path = merge_root / "image_embeddings.npy"
        merged_image_ids_path = merge_root / "image_item_ids.json"
        np.save(str(merged_image_emb_path), np.vstack(all_image_embeddings).astype(np.float32))
        merged_image_ids_path.write_text(json.dumps(all_image_ids), encoding="utf-8")

    merged_table_emb_path: Path | None = None
    merged_table_ids_path: Path | None = None
    if all_table_embeddings and all_table_ids:
        merged_table_emb_path = merge_root / "table_image_embeddings.npy"
        merged_table_ids_path = merge_root / "table_image_item_ids.json"
        np.save(str(merged_table_emb_path), np.vstack(all_table_embeddings).astype(np.float32))
        merged_table_ids_path.write_text(json.dumps(all_table_ids), encoding="utf-8")

    manifest = build_index(
        items_path=merged_items_path,
        embeddings_path=merged_emb_path,
        item_ids_path=merged_ids_path,
        image_embeddings_path=merged_image_emb_path,
        image_item_ids_path=merged_image_ids_path,
        table_image_embeddings_path=merged_table_emb_path,
        table_image_item_ids_path=merged_table_ids_path,
        index_path=output_root,
        collection_name="surgagent_kb_v2",
        force=True,
    )
    output_manifest = {
        "created_at": _now_iso(),
        "index_manifest": manifest,
        "merged_items_path": str(merged_items_path),
        "merged_embeddings_path": str(merged_emb_path),
        "merged_item_ids_path": str(merged_ids_path),
        "merged_image_embeddings_path": str(merged_image_emb_path) if merged_image_emb_path else None,
        "merged_image_item_ids_path": str(merged_image_ids_path) if merged_image_ids_path else None,
    }
    _write_json(manifest_path, output_manifest)
    return output_manifest


def ensure_stage_dependencies(stage_name: str) -> None:
    """Raise a helpful error if required prior-stage artifacts are missing."""
    required = {
        "stage2": kb_v2_stage_dir("stage1") / "classified_sources.jsonl",
        "stage3": kb_v2_stage_dir("stage2") / "manifest.json",
        "stage4": kb_v2_stage_dir("stage3") / "manifest.json",
        "stage5": kb_v2_stage_dir("stage4") / "manifest.json",
        "output": kb_v2_stage_dir("stage5") / "manifest.json",
    }
    dependency = required.get(stage_name)
    if dependency is not None and not dependency.exists():
        raise FileNotFoundError(
            f"Cannot start from {stage_name}: missing prerequisite artifact {dependency}"
        )


__all__ = [
    "ClassifiedSource",
    "TypedElement",
    "PUBLIC_STAGE_ORDER",
    "build_stage_output_index",
    "classify_sources",
    "ensure_stage_dependencies",
    "run_stage1_classification",
    "run_stage2_layout",
    "run_stage3_visual_handling",
    "run_stage4_chunking",
    "run_stage5_metadata_embedding",
]
