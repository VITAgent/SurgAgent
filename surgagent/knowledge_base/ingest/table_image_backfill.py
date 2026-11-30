"""Local table-image backfill for MinerU-parsed ``parsed_elements.json`` files.

This module intentionally does **not** use Docling, MinerU, or any external
API. It walks existing document folders under ``SOURCE_DATA_ROOT``, uses already
saved table images as the primary source of truth, reconstructs a conservative
table matrix from OCR bounding boxes, and writes enriched JSON sidecars without
touching the original ``parsed_elements.json``.
"""

from __future__ import annotations

import csv
import difflib
import html
import io
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import numpy as np
from PIL import Image

from surgagent.knowledge_base.ingest._paths import SOURCE_DATA_ROOT
from surgagent.knowledge_base.ingest.parse_pdf import _table_markdown_quality

DEFAULT_SOURCE_ORDER = (
    "sages_guidelines",
    "statpearls",
    "tg18_guidelines",
    "wses_guidelines",
)

_CAPTION_RE = re.compile(
    r"^(?:table|tab\.?)\s*[A-Z]?\d+[A-Za-z]?(?:\s*[:.\-)]|\s+).+",
    re.IGNORECASE,
)
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(value: str | None) -> str:
    return _WHITESPACE_RE.sub(" ", str(value or "").replace("\u00a0", " ")).strip()


def _normalize_caption_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _normalize_text(value).lower()).strip()


def _strip_markup_breaks(text: str) -> str:
    return text.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")


def _is_placeholder_table_text(text: str | None) -> bool:
    cleaned = _normalize_text(text)
    return cleaned in {"", "(table image)", "(table)", "(table image without caption)"}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@dataclass(frozen=True)
class OCRWord:
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def cx(self) -> float:
        return self.left + (self.width / 2.0)

    @property
    def cy(self) -> float:
        return self.top + (self.height / 2.0)


@dataclass
class OCRLine:
    words: list[OCRWord]
    top: float
    bottom: float

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 1.0)

    @property
    def cy(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class ExtractionMetrics:
    num_rows: int
    num_cols: int
    token_coverage: float
    header_non_empty: int
    first_body_non_empty: int
    last_body_non_empty: int
    average_cell_line_count: float
    max_cell_line_count: int
    markdown_quality: float


@dataclass
class TableImageExtractionResult:
    markdown: str | None
    html: str | None
    caption: str | None
    confidence: float | None
    metrics: ExtractionMetrics | None
    review_reason: str | None
    source_image_path: str

    @property
    def accepted(self) -> bool:
        return self.review_reason is None and bool(self.markdown and self.html)


class TableImageExtractor(Protocol):
    def extract(self, image_path: Path, *, caption: str | None = None) -> TableImageExtractionResult:
        ...

    def quick_visible_caption(self, image_path: Path) -> str | None:
        ...


class LocalOCRTableImageExtractor:
    """Conservative table reconstruction from a single table image."""

    def __init__(self, *, tesseract_binary: str = "tesseract") -> None:
        self._tesseract_binary = tesseract_binary

    def extract(self, image_path: Path, *, caption: str | None = None) -> TableImageExtractionResult:
        words = self._ocr_words(image_path, psm=11)
        if len(words) < 8:
            return TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=caption,
                confidence=None,
                metrics=None,
                review_reason="too_few_ocr_tokens",
                source_image_path=str(image_path),
            )

        image_width = max(word.right for word in words)
        boundaries = _infer_column_boundaries(words, image_width=image_width)
        if boundaries is None or len(boundaries) < 3:
            return TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=caption,
                confidence=None,
                metrics=None,
                review_reason="unable_to_infer_columns",
                source_image_path=str(image_path),
            )

        lines = _group_words_to_lines(words)
        if len(lines) < 2:
            return TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=caption,
                confidence=None,
                metrics=None,
                review_reason="unable_to_group_lines",
                source_image_path=str(image_path),
            )

        line_cells = [_cells_for_line(line, boundaries) for line in lines]
        logical_rows = _build_logical_rows(lines, line_cells)
        matrix, coverage = _rows_to_matrix(logical_rows, len(boundaries) - 1, total_words=len(words))
        matrix = _trim_empty_edges(matrix)
        if len(matrix) < 2:
            return TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=caption,
                confidence=None,
                metrics=None,
                review_reason="insufficient_matrix_rows",
                source_image_path=str(image_path),
            )

        markdown = _matrix_to_markdown(matrix)
        table_html = _matrix_to_html(matrix)
        if not markdown or not table_html:
            return TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=caption,
                confidence=None,
                metrics=None,
                review_reason="serialization_failed",
                source_image_path=str(image_path),
            )

        inferred_caption = caption or self.quick_visible_caption(image_path)
        metrics = _compute_metrics(matrix=matrix, coverage=coverage, markdown=markdown)
        review_reason = _quality_gate(metrics)
        confidence = round(
            max(
                0.0,
                min(
                    1.0,
                    (metrics.token_coverage * 0.45)
                    + (min(metrics.markdown_quality, 5.0) / 5.0 * 0.35)
                    + (min(metrics.header_non_empty / max(metrics.num_cols, 1), 1.0) * 0.20),
                ),
            ),
            4,
        )

        return TableImageExtractionResult(
            markdown=markdown,
            html=table_html,
            caption=inferred_caption,
            confidence=confidence,
            metrics=metrics,
            review_reason=review_reason,
            source_image_path=str(image_path),
        )

    def quick_visible_caption(self, image_path: Path) -> str | None:
        with Image.open(image_path) as image:
            width, height = image.size
            crop = image.crop((0, 0, width, max(1, int(height * 0.18))))
            with tempfile.NamedTemporaryFile(suffix=".png") as handle:
                crop.save(handle.name)
                words = self._ocr_words(Path(handle.name), psm=11)

        if not words:
            return None

        lines = _group_words_to_lines(words)
        for line in lines:
            text = _normalize_text(" ".join(word.text for word in line.words))
            if _CAPTION_RE.match(text):
                return text
        return None

    def _ocr_words(self, image_path: Path, *, psm: int) -> list[OCRWord]:
        proc = subprocess.run(
            [self._tesseract_binary, str(image_path), "stdout", "--psm", str(psm), "tsv"],
            check=True,
            capture_output=True,
            text=True,
        )
        return _parse_tsv_words(proc.stdout)


def _parse_tsv_words(payload: str) -> list[OCRWord]:
    reader = csv.DictReader(io.StringIO(payload), delimiter="\t")
    words: list[OCRWord] = []
    for row in reader:
        text = _normalize_text(row.get("text"))
        if not text or not _ALNUM_RE.search(text):
            continue
        try:
            confidence = float(row.get("conf") or -1.0)
            left = int(row["left"])
            top = int(row["top"])
            width = int(row["width"])
            height = int(row["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < 20.0:
            continue
        words.append(
            OCRWord(
                text=text,
                left=left,
                top=top,
                width=width,
                height=height,
                confidence=confidence,
            )
        )
    words.sort(key=lambda word: (word.cy, word.left))
    return words


def _group_words_to_lines(words: list[OCRWord]) -> list[OCRLine]:
    lines: list[OCRLine] = []
    for word in words:
        placed = False
        for line in lines:
            tolerance = max(14.0, 0.65 * max(word.height, line.height))
            if abs(word.cy - line.cy) <= tolerance:
                line.words.append(word)
                line.words.sort(key=lambda item: item.left)
                line.top = min(line.top, word.top)
                line.bottom = max(line.bottom, word.bottom)
                placed = True
                break
        if not placed:
            lines.append(OCRLine(words=[word], top=float(word.top), bottom=float(word.bottom)))
    lines.sort(key=lambda line: (line.cy, line.words[0].left if line.words else 0))
    return lines


def _merge_centers(centers: list[int], *, min_gap: int) -> list[int]:
    if not centers:
        return []
    merged = [centers[0]]
    for center in centers[1:]:
        if center - merged[-1] < min_gap:
            merged[-1] = int(round((merged[-1] + center) / 2.0))
        else:
            merged.append(center)
    return merged


def _infer_column_boundaries(words: list[OCRWord], *, image_width: int) -> list[int] | None:
    if image_width <= 0:
        return None

    occupancy = np.zeros(image_width, dtype=np.int32)
    for word in words:
        occupancy[word.left:word.right] += 1

    low_threshold = max(1, int(np.percentile(occupancy, 20)))
    low_positions = np.where(occupancy <= low_threshold)[0]
    if len(low_positions) == 0:
        return None

    min_run = max(12, image_width // 110)
    raw_centers: list[int] = []
    start = prev = int(low_positions[0])
    for value in low_positions[1:]:
        current = int(value)
        if current - prev <= 2:
            prev = current
            continue
        if prev - start >= min_run:
            raw_centers.append((start + prev) // 2)
        start = prev = current
    if prev - start >= min_run:
        raw_centers.append((start + prev) // 2)

    internal = [center for center in raw_centers if center > image_width * 0.05 and center < image_width * 0.95]
    internal = _merge_centers(sorted(internal), min_gap=max(40, image_width // 30))
    if not internal:
        return None

    return [0, *internal, image_width]


def _cells_for_line(line: OCRLine, boundaries: list[int]) -> list[str]:
    cells: list[str] = []
    for left, right in zip(boundaries, boundaries[1:]):
        bucket = [word.text for word in line.words if left <= word.cx < right]
        cells.append(_normalize_text(" ".join(bucket)))
    return cells


def _build_logical_rows(lines: list[OCRLine], line_cells: list[list[str]]) -> list[list[tuple[OCRLine, list[str]]]]:
    if not lines:
        return []

    gap_threshold = 36.0
    initial_rows: list[list[tuple[OCRLine, list[str]]]] = []
    current: list[tuple[OCRLine, list[str]]] = [(lines[0], line_cells[0])]
    for previous_line, next_line, next_cells in zip(lines, lines[1:], line_cells[1:]):
        gap = next_line.cy - previous_line.cy
        if gap > gap_threshold:
            initial_rows.append(current)
            current = []
        current.append((next_line, next_cells))
    if current:
        initial_rows.append(current)

    merged: list[list[tuple[OCRLine, list[str]]]] = []
    previous_gap = None
    for row in initial_rows:
        if not merged:
            merged.append(row)
            previous_gap = None
            continue

        gap = row[0][0].cy - merged[-1][-1][0].cy
        if _should_merge_row(merged[-1], row, gap):
            merged[-1].extend(row)
        else:
            merged.append(row)
        previous_gap = gap

    del previous_gap
    return merged


def _non_empty_cols(cells: list[str]) -> set[int]:
    return {idx for idx, value in enumerate(cells) if _normalize_text(value)}


def _should_merge_row(
    previous: list[tuple[OCRLine, list[str]]],
    current: list[tuple[OCRLine, list[str]]],
    gap: float,
) -> bool:
    previous_cells = _merge_row_cells(previous)
    current_cells = _merge_row_cells(current)
    previous_cols = _non_empty_cols(previous_cells)
    current_cols = _non_empty_cols(current_cells)

    if 0 not in current_cols:
        return True
    if gap >= 50.0:
        return False
    if len(current_cols) <= 3:
        return True
    if previous_cols and current_cols.issubset(previous_cols):
        return True

    current_first = _strip_markup_breaks(current_cells[0])
    if current_first and len(current_first) <= 24:
        return True
    return False


def _merge_row_cells(row: list[tuple[OCRLine, list[str]]]) -> list[str]:
    width = max(len(cells) for _, cells in row)
    merged = ["" for _ in range(width)]
    for _, cells in row:
        for idx, value in enumerate(cells):
            cleaned = _normalize_text(value)
            if not cleaned:
                continue
            if merged[idx]:
                merged[idx] = f"{merged[idx]}<br>{cleaned}"
            else:
                merged[idx] = cleaned
    return merged


def _rows_to_matrix(
    rows: list[list[tuple[OCRLine, list[str]]]],
    width: int,
    *,
    total_words: int,
) -> tuple[list[list[str]], float]:
    matrix: list[list[str]] = []
    assigned_words = 0
    for row in rows:
        merged = _merge_row_cells(row)
        merged.extend([""] * (width - len(merged)))
        matrix.append(merged[:width])
        assigned_words += sum(len(line.words) for line, _ in row)

    coverage = assigned_words / max(total_words, 1)
    return matrix, coverage


def _trim_empty_edges(matrix: list[list[str]]) -> list[list[str]]:
    trimmed = [row[:] for row in matrix if any(_normalize_text(cell) for cell in row)]
    if not trimmed:
        return []

    # Drop fully empty columns at the table edges only.
    while trimmed and trimmed[0] and all(not _normalize_text(row[0]) for row in trimmed):
        for row in trimmed:
            row.pop(0)
    while trimmed and trimmed[0] and all(not _normalize_text(row[-1]) for row in trimmed):
        for row in trimmed:
            row.pop()
    return trimmed


def _matrix_to_markdown(matrix: list[list[str]]) -> str | None:
    if len(matrix) < 2:
        return None
    width = max(len(row) for row in matrix)
    if width < 2:
        return None

    normalized_rows: list[list[str]] = []
    for row in matrix:
        normalized = [_normalize_text(cell) for cell in row]
        normalized.extend([""] * (width - len(normalized)))
        normalized_rows.append(normalized)

    header = normalized_rows[0]
    body = normalized_rows[1:]
    if sum(bool(cell) for cell in header) < 2:
        return None
    if not any(any(cell for cell in row) for row in body):
        return None

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _html_escape_cell(value: str) -> str:
    parts = [html.escape(part, quote=False) for part in value.split("<br>")]
    return "<br/>".join(parts)


def _matrix_to_html(matrix: list[list[str]]) -> str | None:
    if len(matrix) < 2:
        return None
    width = max(len(row) for row in matrix)
    if width < 2:
        return None

    header = matrix[0]
    body = matrix[1:]
    if sum(bool(_normalize_text(cell)) for cell in header) < 2:
        return None

    header_cells = "".join(f"<th>{_html_escape_cell(_normalize_text(cell))}</th>" for cell in header)
    body_rows = []
    for row in body:
        cells = row + [""] * (width - len(row))
        body_rows.append("<tr>" + "".join(f"<td>{_html_escape_cell(_normalize_text(cell))}</td>" for cell in cells) + "</tr>")
    return "<table><thead><tr>" + header_cells + "</tr></thead><tbody>" + "".join(body_rows) + "</tbody></table>"


def _line_count(cell: str) -> int:
    cleaned = _normalize_text(cell)
    if not cleaned:
        return 0
    return cleaned.count("<br>") + 1


def _compute_metrics(matrix: list[list[str]], *, coverage: float, markdown: str) -> ExtractionMetrics:
    num_rows = len(matrix)
    num_cols = max(len(row) for row in matrix) if matrix else 0
    header_non_empty = sum(bool(_normalize_text(value)) for value in matrix[0]) if matrix else 0
    first_body_non_empty = sum(bool(_normalize_text(value)) for value in matrix[1]) if len(matrix) > 1 else 0
    last_body_non_empty = sum(bool(_normalize_text(value)) for value in matrix[-1]) if len(matrix) > 1 else 0
    line_counts = [_line_count(cell) for row in matrix for cell in row if _normalize_text(cell)]
    average_cell_line_count = float(sum(line_counts) / len(line_counts)) if line_counts else 0.0
    max_cell_line_count = max(line_counts) if line_counts else 0
    markdown_quality = float(_table_markdown_quality(markdown))
    return ExtractionMetrics(
        num_rows=num_rows,
        num_cols=num_cols,
        token_coverage=round(float(coverage), 4),
        header_non_empty=header_non_empty,
        first_body_non_empty=first_body_non_empty,
        last_body_non_empty=last_body_non_empty,
        average_cell_line_count=round(average_cell_line_count, 4),
        max_cell_line_count=max_cell_line_count,
        markdown_quality=round(markdown_quality, 4),
    )


def _quality_gate(metrics: ExtractionMetrics) -> str | None:
    if metrics.num_cols < 2:
        return "too_few_columns"
    if metrics.num_rows < 2:
        return "too_few_rows"
    if metrics.header_non_empty < 2:
        return "weak_header"
    if metrics.first_body_non_empty < max(2, metrics.num_cols // 3):
        return "weak_first_body_row"
    if metrics.last_body_non_empty < max(2, metrics.num_cols // 3):
        return "weak_last_body_row"
    if metrics.token_coverage < 0.75:
        return "low_token_coverage"
    if metrics.markdown_quality < 0.25:
        return "low_markdown_quality"
    if metrics.max_cell_line_count > 8:
        return "collapsed_multiline_cells"
    return None


def _resolve_existing_image_path(value: str | None, *, document_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return path
    candidate = document_dir / value
    if candidate.is_file():
        return candidate
    fallback = document_dir / "tables" / path.name
    if fallback.is_file():
        return fallback
    return None


def _deterministic_image_assignments(
    *,
    document_dir: Path,
    tables: list[tuple[int, dict[str, Any]]],
    extractor: TableImageExtractor,
) -> tuple[dict[int, Path], dict[int, str]]:
    assignments: dict[int, Path] = {}
    reasons: dict[int, str] = {}
    used_images: set[Path] = set()

    for index, table in tables:
        resolved = _resolve_existing_image_path(table.get("image_path"), document_dir=document_dir)
        if resolved is not None:
            assignments[index] = resolved
            used_images.add(resolved.resolve())

    tables_dir = document_dir / "tables"
    unassigned_images = []
    if tables_dir.exists():
        for path in sorted(tables_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            if path.resolve() not in used_images:
                unassigned_images.append(path)

    missing = [(index, table) for index, table in tables if index not in assignments]
    if not missing:
        return assignments, reasons

    if len(missing) == 1 and len(unassigned_images) == 1:
        assignments[missing[0][0]] = unassigned_images[0]
        return assignments, reasons

    if unassigned_images:
        caption_matches: dict[int, list[Path]] = {}
        for index, table in missing:
            caption_key = _normalize_caption_key(table.get("caption"))
            if not caption_key:
                continue
            for image_path in unassigned_images:
                visible_caption = extractor.quick_visible_caption(image_path)
                visible_key = _normalize_caption_key(visible_caption)
                if visible_key and (caption_key in visible_key or visible_key in caption_key):
                    caption_matches.setdefault(index, []).append(image_path)

        used_caption_images: set[Path] = set()
        for index, matched in caption_matches.items():
            unique = [path for path in matched if path not in used_caption_images]
            if len(unique) == 1:
                assignments[index] = unique[0]
                used_caption_images.add(unique[0])

    for index, _ in missing:
        if index not in assignments:
            reasons[index] = "no_deterministic_image_assignment"
    return assignments, reasons


def _rebuild_table_text(record: dict[str, Any], markdown: str) -> str:
    if not _is_placeholder_table_text(record.get("text")):
        return str(record.get("text") or "")
    parts = [str(record.get("caption") or "").strip(), markdown.strip()]
    return "\n\n".join(part for part in parts if part)


def _markdown_file_href(path: Path) -> str:
    return quote(str(path), safe="/-._~")


def _render_markdown_version_file(
    *,
    table_ordinal: int,
    page_num: int,
    caption: str | None,
    image_path: Path | None,
    current_markdown: str | None,
    regenerated_markdown: str | None,
    current_status: str | None,
    regenerated_result: TableImageExtractionResult | None,
) -> str:
    title = caption or f"Table {table_ordinal:03d}"
    lines = [
        f"# {title}",
        "",
        f"- table_ordinal: `{table_ordinal:03d}`",
        f"- page_num: `{page_num}`",
        f"- current_status: `{current_status or ''}`",
    ]

    if regenerated_result is not None:
        lines.append(f"- regenerated_review_required: `{str(not regenerated_result.accepted).lower()}`")
        lines.append(f"- regenerated_reason: `{regenerated_result.review_reason or ''}`")
        if regenerated_result.confidence is not None:
            lines.append(f"- regenerated_confidence: `{regenerated_result.confidence}`")
    if image_path is not None:
        href = _markdown_file_href(image_path)
        lines.extend(
            [
                f"- image_path: `{image_path}`",
                "",
                "## Table Image",
                "",
                f"[Open image]({href})",
                "",
                f"![Table image]({href})",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Table Image",
                "",
                "_No deterministic table image available._",
            ]
        )

    current = str(current_markdown or "").strip()
    regenerated = str(regenerated_markdown or "").strip()

    lines.extend(
        [
            "",
            "## Current Markdown",
            "",
        ]
    )
    if current:
        lines.extend(["```md", current, "```"])
    else:
        lines.append("_No current markdown stored._")

    lines.extend(
        [
            "",
            "## Regenerated Markdown V2",
            "",
        ]
    )
    if regenerated:
        lines.extend(["```md", regenerated, "```"])
    else:
        lines.append("_No regenerated markdown available._")

    lines.extend(["", "## Diff", ""])
    if current and regenerated and current != regenerated:
        diff = "\n".join(
            difflib.unified_diff(
                current.splitlines(),
                regenerated.splitlines(),
                fromfile="current",
                tofile="regenerated_v2",
                lineterm="",
            )
        )
        lines.extend(["```diff", diff, "```"])
    elif current and regenerated:
        lines.append("_No difference between current markdown and regenerated v2._")
    else:
        lines.append("_Diff unavailable because one version is missing._")

    lines.append("")
    return "\n".join(lines)


def backfill_document(
    document_dir: Path,
    *,
    extractor: TableImageExtractor | None = None,
    dry_run: bool = False,
    output_filename: str = "parsed_elements.enriched.json",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    extractor = extractor or LocalOCRTableImageExtractor()
    parsed_path = document_dir / "parsed_elements.json"
    records = json.loads(parsed_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{parsed_path} must contain a JSON list.")

    source_id = document_dir.parent.name
    entry_id = document_dir.name
    enriched = json.loads(json.dumps(records))
    tables = [
        (index, record)
        for index, record in enumerate(enriched)
        if isinstance(record, dict) and record.get("element_type") == "table"
    ]
    assignments, unresolved_reasons = _deterministic_image_assignments(
        document_dir=document_dir,
        tables=tables,
        extractor=extractor,
    )

    review_rows: list[dict[str, Any]] = []
    summary = {
        "source_id": source_id,
        "entry_id": entry_id,
        "document_dir": str(document_dir),
        "num_tables": len(tables),
        "num_image_backed_tables": len(assignments),
        "num_successful_updates": 0,
        "num_kept_existing": 0,
        "num_review_required": 0,
    }

    for ordinal, (index, record) in enumerate(tables, start=1):
        metadata = dict(record.get("metadata") or {})
        image_path = assignments.get(index)

        if image_path is None:
            reason = unresolved_reasons.get(index, "missing_image_path")
            metadata["table_backfill"] = {
                "method": "agent_image_curated",
                "engine": "local_ocr_grid_v1",
                "review_required": True,
                "reason": reason,
            }
            record["metadata"] = metadata
            summary["num_review_required"] += 1
            review_rows.append(
                {
                    "source_id": source_id,
                    "entry_id": entry_id,
                    "table_ordinal": ordinal,
                    "page_num": int(record.get("page_num") or 1),
                    "reason": reason,
                    "image_path": None,
                }
            )
            continue

        result = extractor.extract(image_path, caption=record.get("caption"))
        if not result.accepted:
            metadata["table_backfill"] = {
                "method": "agent_image_curated",
                "engine": "local_ocr_grid_v1",
                "source_image_path": str(image_path),
                "review_required": True,
                "reason": result.review_reason or "unaccepted_result",
                "confidence": result.confidence,
            }
            record["metadata"] = metadata
            summary["num_review_required"] += 1
            review_rows.append(
                {
                    "source_id": source_id,
                    "entry_id": entry_id,
                    "table_ordinal": ordinal,
                    "page_num": int(record.get("page_num") or 1),
                    "reason": result.review_reason or "unaccepted_result",
                    "image_path": str(image_path),
                }
            )
            continue

        existing_markdown = str(record.get("table_markdown") or "")
        generated_score = _table_markdown_quality(result.markdown)
        existing_score = _table_markdown_quality(existing_markdown) if existing_markdown.strip() else -1.0

        if existing_markdown.strip() and existing_score >= generated_score:
            metadata["table_backfill"] = {
                "method": "agent_image_curated",
                "engine": "local_ocr_grid_v1",
                "source_image_path": str(image_path),
                "review_required": False,
                "action": "kept_existing",
                "generated_markdown_score": round(float(generated_score), 4),
                "existing_markdown_score": round(float(existing_score), 4),
                "confidence": result.confidence,
            }
            record["metadata"] = metadata
            summary["num_kept_existing"] += 1
            continue

        record["table_markdown"] = result.markdown
        record["table_html"] = result.html
        if not record.get("caption") and result.caption:
            record["caption"] = result.caption
        record["table_extraction_status"] = "agent_image_curated"
        record["table_extraction_confidence"] = result.confidence
        record["image_path"] = str(image_path)
        record["text"] = _rebuild_table_text(record, result.markdown)
        metadata["table_backfill"] = {
            "method": "agent_image_curated",
            "engine": "local_ocr_grid_v1",
            "source_image_path": str(image_path),
            "review_required": False,
            "confidence": result.confidence,
            "metrics": result.metrics.__dict__ if result.metrics is not None else None,
        }
        record["metadata"] = metadata
        summary["num_successful_updates"] += 1

    if not dry_run:
        _write_json(document_dir / output_filename, enriched)
    return summary, review_rows


def run_table_image_backfill(
    *,
    root: Path = SOURCE_DATA_ROOT,
    sources: tuple[str, ...] = DEFAULT_SOURCE_ORDER,
    dry_run: bool = False,
    entry_id: str | None = None,
    limit: int | None = None,
    output_filename: str = "parsed_elements.enriched.json",
) -> dict[str, Any]:
    extractor = LocalOCRTableImageExtractor()
    manifest: dict[str, Any] = {
        "root": str(root),
        "sources": list(sources),
        "dry_run": dry_run,
        "documents": [],
        "totals": {
            "documents": 0,
            "tables": 0,
            "image_backed_tables": 0,
            "successful_updates": 0,
            "kept_existing": 0,
            "review_required": 0,
        },
    }
    review_rows: list[dict[str, Any]] = []
    processed = 0

    for source in sources:
        source_root = root / source
        if not source_root.exists():
            continue
        for document_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
            if entry_id is not None and document_dir.name != entry_id:
                continue
            parsed_path = document_dir / "parsed_elements.json"
            if not parsed_path.exists():
                continue
            summary, document_review = backfill_document(
                document_dir,
                extractor=extractor,
                dry_run=dry_run,
                output_filename=output_filename,
            )
            manifest["documents"].append(summary)
            review_rows.extend(document_review)
            manifest["totals"]["documents"] += 1
            manifest["totals"]["tables"] += summary["num_tables"]
            manifest["totals"]["image_backed_tables"] += summary["num_image_backed_tables"]
            manifest["totals"]["successful_updates"] += summary["num_successful_updates"]
            manifest["totals"]["kept_existing"] += summary["num_kept_existing"]
            manifest["totals"]["review_required"] += summary["num_review_required"]
            processed += 1
            if limit is not None and processed >= limit:
                break
        if limit is not None and processed >= limit:
            break

    if not dry_run:
        _write_json(root / "table_backfill_manifest.json", manifest)
        _write_jsonl(root / "table_backfill_review.jsonl", review_rows)
    else:
        manifest["review_rows"] = review_rows
    return manifest


def export_markdown_versions_document(
    document_dir: Path,
    *,
    extractor: TableImageExtractor | None = None,
    input_filename: str = "parsed_elements.enriched.json",
    output_dirname: str = "tables_md_agent_v2",
) -> dict[str, Any]:
    extractor = extractor or LocalOCRTableImageExtractor()
    input_path = document_dir / input_filename
    if not input_path.exists():
        input_path = document_dir / "parsed_elements.json"

    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{input_path} must contain a JSON list.")

    tables = [
        (index, record)
        for index, record in enumerate(records)
        if isinstance(record, dict) and record.get("element_type") == "table"
    ]
    assignments, unresolved = _deterministic_image_assignments(
        document_dir=document_dir,
        tables=tables,
        extractor=extractor,
    )

    output_dir = document_dir / output_dirname
    rendered = 0
    regenerated = 0
    unresolved_count = 0

    for ordinal, (index, record) in enumerate(tables, start=1):
        image_path = assignments.get(index)
        result: TableImageExtractionResult | None = None
        regenerated_markdown = None
        if image_path is not None:
            result = extractor.extract(image_path, caption=record.get("caption"))
            regenerated_markdown = result.markdown
            if regenerated_markdown:
                regenerated += 1
        else:
            unresolved_count += 1

        markdown_content = _render_markdown_version_file(
            table_ordinal=ordinal,
            page_num=int(record.get("page_num") or 1),
            caption=record.get("caption"),
            image_path=image_path,
            current_markdown=record.get("table_markdown"),
            regenerated_markdown=regenerated_markdown,
            current_status=record.get("table_extraction_status"),
            regenerated_result=result if result is not None else TableImageExtractionResult(
                markdown=None,
                html=None,
                caption=record.get("caption"),
                confidence=None,
                metrics=None,
                review_reason=unresolved.get(index, "no_deterministic_image_assignment"),
                source_image_path=str(image_path) if image_path is not None else "",
            ),
        )
        output_path = output_dir / f"table_{ordinal:03d}_p{int(record.get('page_num') or 1):03d}.md"
        _write_text(output_path, markdown_content)
        rendered += 1

    return {
        "document_dir": str(document_dir),
        "input_filename": input_path.name,
        "output_dir": str(output_dir),
        "num_tables": len(tables),
        "num_rendered_files": rendered,
        "num_regenerated_markdown": regenerated,
        "num_unresolved_images": unresolved_count,
    }


def export_markdown_versions(
    *,
    root: Path = SOURCE_DATA_ROOT,
    sources: tuple[str, ...] = DEFAULT_SOURCE_ORDER,
    input_filename: str = "parsed_elements.enriched.json",
    output_dirname: str = "tables_md_agent_v2",
    entry_id: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    extractor = LocalOCRTableImageExtractor()
    processed = 0
    documents: list[dict[str, Any]] = []
    totals = {
        "documents": 0,
        "tables": 0,
        "rendered_files": 0,
        "regenerated_markdown": 0,
        "unresolved_images": 0,
    }

    for source in sources:
        source_root = root / source
        if not source_root.exists():
            continue
        for document_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
            if entry_id is not None and document_dir.name != entry_id:
                continue
            if not (document_dir / input_filename).exists() and not (document_dir / "parsed_elements.json").exists():
                continue
            summary = export_markdown_versions_document(
                document_dir,
                extractor=extractor,
                input_filename=input_filename,
                output_dirname=output_dirname,
            )
            documents.append(summary)
            totals["documents"] += 1
            totals["tables"] += summary["num_tables"]
            totals["rendered_files"] += summary["num_rendered_files"]
            totals["regenerated_markdown"] += summary["num_regenerated_markdown"]
            totals["unresolved_images"] += summary["num_unresolved_images"]
            processed += 1
            if limit is not None and processed >= limit:
                break
        if limit is not None and processed >= limit:
            break

    manifest = {
        "root": str(root),
        "sources": list(sources),
        "input_filename": input_filename,
        "output_dirname": output_dirname,
        "documents": documents,
        "totals": totals,
    }
    _write_json(root / "table_markdown_versions_manifest.json", manifest)
    return manifest
