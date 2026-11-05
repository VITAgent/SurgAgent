"""v1 guideline ingest -- Stage 1: Layout-aware PDF parsing via Docling.

Official stage 1 of the v1 guideline pipeline:

    **parse_pdf (stage 1)** -> chunk -> purge -> qc -> embed -> index

Parses a single surgical guideline PDF into a deterministic list[ParsedElement]
in document order. Docling (DocLayNet + TableFormer, MIT-licensed) is required;
there is no fallback parser for guideline PDFs.

Input:  one content.pdf path, optional output_dir for extracted images.
Output: list[ParsedElement] ordered by document position.

Non-goals:
    - No sentence splitting or chunking (that is stage 2, chunk.py).
    - No breadcrumb or heading-stack reconstruction.
    - No embedding, indexing, or retrieval logic.
    - No generic PDF fallback path -- Docling must be installed.

Usage:
    elements = parse_document(Path("guideline.pdf"))
    for el in elements:
        print(el.element_type, el.heading_level, el.text[:80])
"""

from __future__ import annotations

import copy
import io
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from surgagent.knowledge_base.ingest._paths import DATA_ROOT

_log = logging.getLogger(__name__)

DOCLING_RUNTIME_ROOT = DATA_ROOT / "cache" / "docling"
DOCLING_ARTIFACTS_ROOT = DOCLING_RUNTIME_ROOT / "artifacts"
DOCLING_READY_MARKER = DOCLING_ARTIFACTS_ROOT / ".surgagent_docling_ready"


@dataclass
class ParsedElement:
    """A single typed element extracted from a PDF by the layout parser."""

    element_type: str  # "heading" | "text" | "table" | "figure" | "list" | "formula"
    text: str  # cleaned text content (or Markdown for tables)
    heading_level: int | None = None  # 1-3 for headings, None otherwise
    table_markdown: str | None = None  # Markdown serialisation for tables
    caption: str | None = None  # verbatim caption for figures/tables
    image_path: str | None = None  # extracted figure/table image file path
    context_before: str = ""  # ~200 chars of text before (figures/tables)
    context_after: str = ""  # ~200 chars of text after (figures/tables)
    table_extraction_status: str | None = None  # "docling_text" | "docling_text_weak" | "image_backed_only"
    table_extraction_confidence: float | None = None  # markdown QC score
    table_html: str | None = None  # HTML serialisation preserving colspan/rowspan
    page_num: int = 1  # 1-based page number
    bbox: tuple[float, ...] | None = None  # bounding box on page (optional)


_TABLE_WHITESPACE_RE = re.compile(r"\s+")
_UNRESOLVED_DOC_REF_RE = re.compile(r"(?:cref=|#/(?:texts|captions|body|tables)/)")
_TABLE_CAPTION_START_RE = re.compile(
    r"^(?:table|tab\.?)\s*(?:[A-Z]\s*)?\d+[A-Za-z]?(?:\s*[:.\-)]|\s+)",
    re.IGNORECASE,
)
_FIGURE_CAPTION_START_RE = re.compile(
    r"^(?:figure|fig\.?)\s*(?:[A-Z]\s*)?\d+[A-Za-z]?(?:\s*[:.\-)]|\s+)",
    re.IGNORECASE,
)
_CAPTION_LEADING_TOKEN_RE = re.compile(r"^(?:table|tab\.?|figure|fig\.?)\b", re.IGNORECASE)

# Heading noise filters
# 1. Navigation/URL patterns introduced by web crawling (e.g. "// Log in (https://...)")
_HEADING_NAV_RE = re.compile(r"https?://|//\s*\w|log\s*in|sign\s*in", re.IGNORECASE)
# 2. Front-matter labels that Docling misclassifies as section headings.
#    These are metadata, not content sections useful for retrieval.
_HEADING_FRONTMATTER = frozenset({
    "authors", "author", "affiliations", "affiliation",
    "keywords", "keyword", "correspondence", "corresponding author",
    "acknowledgments", "acknowledgements", "funding", "conflicts of interest",
    "conflict of interest", "disclosures", "disclosure",
    "supplementary material", "supplementary materials",
    "supporting information", "data availability",
})


def _is_noise_heading(text: str) -> bool:
    """Return True if a SECTION_HEADER element is crawler/metadata noise.

    Three heuristics (standard in doc-AI pipelines, e.g. Unstructured, GROBID):
    1. Contains navigation/URL patterns from web-crawled HTML wrappers.
    2. Matches known front-matter labels that are not content sections.
    3. Ends with a colon — metadata labels, not section titles.
    """
    if not text:
        return True
    if _HEADING_NAV_RE.search(text):
        return True
    normalized = text.lower().rstrip(":").strip()
    if normalized in _HEADING_FRONTMATTER:
        return True
    # Bare colon-suffix: "Affiliations:", "Contact:", etc.
    if text.endswith(":") and len(text) < 60:
        return True
    return False


def _normalize_text(text: str) -> str:
    """Collapse noisy whitespace while preserving semantic content."""
    return _TABLE_WHITESPACE_RE.sub(" ", text.replace("\u00a0", " ")).strip()


def _clean_extracted_caption(caption: str | None) -> str | None:
    """Drop unresolved Docling references and normalize usable captions."""
    if not caption:
        return None

    cleaned = _normalize_text(caption)
    if not cleaned:
        return None
    if _UNRESOLVED_DOC_REF_RE.search(cleaned):
        return None
    return cleaned


def configure_docling_runtime_env() -> dict[str, str]:
    """Pin Docling/HF runtime caches to repo-local writable directories."""
    env_paths = {
        "XDG_CACHE_HOME": DOCLING_RUNTIME_ROOT / "xdg-cache",
        "HF_HOME": DOCLING_RUNTIME_ROOT / "hf-home",
        "HUGGINGFACE_HUB_CACHE": DOCLING_RUNTIME_ROOT / "hf-home" / "hub",
        "MPLCONFIGDIR": DOCLING_RUNTIME_ROOT / "mpl-cache",
    }
    for env_name, path in env_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_name, str(path))
    return {env_name: os.environ[env_name] for env_name in env_paths}


def _docling_required_model_dirs(*, include_ocr: bool) -> list[str]:
    from docling.datamodel.pipeline_options import LayoutOptions
    from docling.models.stages.table_structure.table_structure_model import TableStructureModel

    required = [
        str(LayoutOptions().model_spec.model_repo_folder),
        str(TableStructureModel._model_repo_folder),
    ]
    if include_ocr:
        from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel

        required.append(str(RapidOcrModel._model_repo_folder))
    return required


def has_docling_artifacts(*, include_ocr: bool) -> bool:
    """Return True when the repo-local Docling artifacts cache is usable."""
    if not DOCLING_ARTIFACTS_ROOT.exists():
        return False
    try:
        required_dirs = _docling_required_model_dirs(include_ocr=include_ocr)
    except Exception:
        return DOCLING_READY_MARKER.exists()
    return all((DOCLING_ARTIFACTS_ROOT / dirname).exists() for dirname in required_dirs)


def get_docling_artifacts_path(*, include_ocr: bool) -> Path | None:
    """Return the local Docling artifacts root when it is ready."""
    configure_docling_runtime_env()
    if has_docling_artifacts(include_ocr=include_ocr):
        DOCLING_ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
        return DOCLING_ARTIFACTS_ROOT
    return None


def ensure_docling_artifacts(
    *,
    include_ocr: bool,
    force: bool = False,
    progress: bool = False,
) -> Path:
    """Pre-download the Docling models needed by guideline parsing."""
    configure_docling_runtime_env()
    DOCLING_ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    if has_docling_artifacts(include_ocr=include_ocr):
        return DOCLING_ARTIFACTS_ROOT

    try:
        from docling.utils.model_downloader import download_models
    except ImportError as exc:
        raise ImportError(
            "Docling is required for layout-aware PDF parsing. "
            "Install it with: pip install 'surgagent[kb-ingest]' "
            "or: pip install docling>=2.0"
        ) from exc

    download_models(
        output_dir=DOCLING_ARTIFACTS_ROOT,
        force=force,
        progress=progress,
        with_layout=True,
        with_tableformer=True,
        with_tableformer_v2=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_smolvlm=False,
        with_granitedocling=False,
        with_granitedocling_mlx=False,
        with_smoldocling=False,
        with_smoldocling_mlx=False,
        with_granite_vision=False,
        with_granite_chart_extraction=False,
        with_rapidocr=include_ocr,
        with_easyocr=False,
    )
    if not has_docling_artifacts(include_ocr=include_ocr):
        raise RuntimeError(
            f"Docling artifacts are incomplete under {DOCLING_ARTIFACTS_ROOT} "
            f"(include_ocr={include_ocr})."
        )
    DOCLING_READY_MARKER.write_text(
        f"ready=1\ninclude_ocr={'1' if include_ocr else '0'}\n",
        encoding="utf-8",
    )
    return DOCLING_ARTIFACTS_ROOT


def _x_overlap_ratio(
    left_a: float,
    right_a: float,
    left_b: float,
    right_b: float,
) -> float:
    overlap = max(0.0, min(right_a, right_b) - max(left_a, left_b))
    width = max(min(right_a - left_a, right_b - left_b), 1.0)
    return overlap / width


def _infer_caption_from_lines(
    lines: list[tuple[str, tuple[float, float, float, float]]],
    target_bbox: tuple[float, float, float, float] | None,
    *,
    kind: str = "table",
    max_distance: float = 120.0,
) -> str | None:
    """Infer a caption by locating caption-like lines near an element bbox."""
    if not lines or target_bbox is None:
        return None

    pattern = _TABLE_CAPTION_START_RE if kind == "table" else _FIGURE_CAPTION_START_RE
    target_left, target_top, target_right, target_bottom = target_bbox
    candidates: list[tuple[float, int, str]] = []

    for idx, (text, (left, top, right, bottom)) in enumerate(lines):
        cleaned = _normalize_text(text)
        if not cleaned or not pattern.match(cleaned):
            continue
        if _x_overlap_ratio(left, right, target_left, target_right) < 0.2:
            continue

        placement = "overlap"
        if bottom <= target_top:
            distance = target_top - bottom
            placement = "above"
        elif top >= target_bottom:
            distance = top - target_bottom
            placement = "below"
        else:
            distance = 0.0

        if distance > max_distance:
            continue

        # Tables are usually captioned above; lightly penalize below-candidates.
        placement_penalty = 15.0 if (kind == "table" and placement == "below") else 0.0
        candidates.append((distance + placement_penalty, idx, placement))

    if not candidates:
        return None

    _, start_idx, placement = min(candidates, key=lambda entry: entry[0])
    start_text, start_bbox = lines[start_idx]
    parts = [_normalize_text(start_text)]
    prev_left, prev_top, prev_right, prev_bottom = start_bbox
    line_height = max(prev_bottom - prev_top, 8.0)

    for idx in range(start_idx + 1, len(lines)):
        text, (left, top, right, bottom) = lines[idx]
        cleaned = _normalize_text(text)
        if not cleaned:
            break
        if _CAPTION_LEADING_TOKEN_RE.match(cleaned):
            break
        if _x_overlap_ratio(left, right, prev_left, prev_right) < 0.2:
            break
        if top - prev_bottom > max(line_height * 1.8, 10.0):
            break
        if placement == "above" and bottom >= target_top:
            break
        if placement == "below" and top <= target_bottom:
            continue

        parts.append(cleaned)
        prev_left, prev_top, prev_right, prev_bottom = left, top, right, bottom
        line_height = max(prev_bottom - prev_top, line_height)

    caption = _normalize_text(" ".join(parts))
    return caption or None


def _extract_page_text_lines(
    pdf_path: Path,
    page_num: int,
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Extract normalized text lines with bboxes from a PDF page."""
    try:
        import fitz
    except ImportError:
        return []

    try:
        with fitz.open(str(pdf_path)) as pdf_doc:
            if page_num < 1 or page_num > len(pdf_doc):
                return []
            page = pdf_doc[page_num - 1]
            page_dict = page.get_text("dict")
    except Exception:
        return []

    lines: list[tuple[str, tuple[float, float, float, float]]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = _normalize_text("".join((span.get("text") or "") for span in spans))
            if not text:
                continue
            bbox = line.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            left, top, right, bottom = bbox
            lines.append((text, (float(left), float(top), float(right), float(bottom))))

    lines.sort(key=lambda item: (item[1][1], item[1][0]))
    return lines


def _pdf_has_text_layer(
    pdf_path: Path,
    *,
    sample_pages: int = 3,
) -> bool | None:
    """Return whether a PDF appears to contain an embedded text layer."""
    try:
        import fitz
    except ImportError:
        return None

    try:
        with fitz.open(str(pdf_path)) as pdf_doc:
            if len(pdf_doc) == 0:
                return None
            max_pages = min(max(sample_pages, 1), len(pdf_doc))
            for idx in range(max_pages):
                page_text = (pdf_doc[idx].get_text("text") or "").strip()
                if re.search(r"[A-Za-z0-9]", page_text):
                    return True
    except Exception:
        return None
    return False


def pdf_needs_ocr(pdf_path: str | Path) -> bool:
    """Return True when a PDF likely needs OCR for guideline parsing."""
    has_text_layer = _pdf_has_text_layer(Path(pdf_path))
    return has_text_layer is not True


def _infer_caption_from_pdf_text(
    pdf_path: Path,
    page_num: int,
    bbox: tuple[float, ...] | None,
    *,
    kind: str = "table",
) -> str | None:
    """Infer caption from nearby PDF text lines when parser captions are missing."""
    if bbox is None or len(bbox) < 4:
        return None
    target_bbox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    lines = _extract_page_text_lines(pdf_path, page_num)
    inferred = _infer_caption_from_lines(lines, target_bbox, kind=kind)
    return _clean_extracted_caption(inferred)


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_separator_row(row: list[str]) -> bool:
    return bool(row) and all(cell and set(cell) <= {"-", ":", " "} for cell in row)


def _table_markdown_quality(markdown: str | None) -> float:
    """Score markdown quality for diagnostic ranking.

    Higher is better.  Strongly negative scores (< -1) indicate truly
    empty or unparseable tables.  Scores near zero indicate imperfect
    but present content.  Used for candidate selection and debug
    inspection, not as a hard acceptance gate.
    """
    if not markdown:
        return -1.0

    lines = [line for line in markdown.splitlines() if line.strip()]
    rows = [_split_markdown_row(line) for line in lines]
    rows = [row for row in rows if row]
    if len(rows) < 2:
        return -1.0

    separator_index = next((i for i, row in enumerate(rows) if _is_separator_row(row)), -1)
    if separator_index <= 0:
        return -0.5

    data_rows = [row for i, row in enumerate(rows) if i != separator_index]
    if not data_rows:
        return -0.5

    col_counts = [len(row) for row in data_rows]
    if not col_counts:
        return -0.5

    expected_cols = max(col_counts)
    if expected_cols == 0:
        return -0.5

    flattened = [cell for row in data_rows for cell in row]
    non_empty = [_normalize_text(cell) for cell in flattened if _normalize_text(cell)]
    non_empty_ratio = len(non_empty) / max(len(flattened), 1)
    unique_ratio = len(set(non_empty)) / max(len(non_empty), 1)

    # --- Penalties (relaxed: used for ranking, not as kill switches) ---

    # Repeated header: light penalty for low-diversity headers.
    repeated_header_penalty = 0.0
    header_row = [_normalize_text(cell) for cell in data_rows[0]]
    if header_row and len(set(cell for cell in header_row if cell)) <= max(1, len(header_row) // 3):
        repeated_header_penalty = 0.8
    header_non_empty = [cell for cell in header_row if cell]
    if len(header_non_empty) > 1 and len(set(header_non_empty)) == 1:
        # Identical text across all header columns -- likely a merged row
        # misinterpreted as a header.  Penalize but do not obliterate:
        # the body rows may still carry useful data.
        repeated_header_penalty += 3.0

    # Ragged rows: halved impact (common in real guideline tables with
    # merged cells that pdfplumber or Docling cannot perfectly reconstruct).
    ragged_penalty = (
        sum(abs(expected_cols - cols) for cols in col_counts)
        / max(len(col_counts), 1)
        * 0.5
    )

    # Lexical duplication: reduced multiplier and wider tolerance band
    # before penalty kicks in (many guideline tables legitimately repeat
    # category labels like "Yes/No" or grade levels across rows).
    lexical_dup_penalty = max(0.0, (1.0 - unique_ratio) - 0.3) * 4.0

    return (
        non_empty_ratio * 6.0
        + unique_ratio * 3.0
        - repeated_header_penalty
        - ragged_penalty
        - lexical_dup_penalty
    )


def _serialize_table_markdown(rows: list[list[str]], header_rows: int = 1) -> str | None:
    """Serialize a dense cell grid into GitHub-flavored markdown."""
    if not rows:
        return None

    width = max(len(row) for row in rows)
    if width == 0:
        return None

    normalized_rows: list[list[str]] = []
    for row in rows:
        normalized = [_normalize_text(cell) for cell in row]
        normalized.extend([""] * (width - len(normalized)))
        normalized_rows.append(normalized)

    if not any(any(cell for cell in row) for row in normalized_rows):
        return None

    # Some PDF table crops include the caption as a full-width first row. Keep
    # the caption separately and let the first true header row start the table.
    if len(normalized_rows) > 1:
        first_non_empty = [cell for cell in normalized_rows[0] if cell]
        if len(first_non_empty) == 1 and first_non_empty[0].lower().startswith("table "):
            normalized_rows = normalized_rows[1:]
            if not normalized_rows:
                return None

    num_header_rows = min(max(header_rows, 1), len(normalized_rows))

    if num_header_rows == 1:
        header = normalized_rows[0]
    else:
        # Flatten multi-row headers column-by-column using " / " as a level
        # separator (e.g. "Treatment / Drug A"), matching LlamaIndex convention.
        header_parts = normalized_rows[:num_header_rows]
        header = []
        for col_idx in range(width):
            col_values = [r[col_idx] for r in header_parts if r[col_idx]]
            # Deduplicate consecutive identical values from span propagation.
            deduped = [v for i, v in enumerate(col_values) if i == 0 or v != col_values[i - 1]]
            header.append(" / ".join(deduped) if deduped else "")

    body = normalized_rows[num_header_rows:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _serialize_table_html(
    table_cells: list[Any],
    num_rows: int,
    num_cols: int,
    header_rows: int,
) -> str | None:
    """Serialize Docling table cells to HTML preserving colspan/rowspan.

    Mirrors Unstructured's ``text_as_html`` field: the HTML representation is
    kept alongside the markdown so downstream code can choose the format that
    best suits its purpose (plain retrieval vs. structure-aware LLM prompts).
    """
    if num_rows <= 0 or num_cols <= 0 or not table_cells:
        return None

    # Index origin-cell data by (row_start, col_start) so the render loop can
    # look up each grid position in O(1).
    cell_map: dict[tuple[int, int], tuple[str, int, int, bool]] = {}
    for cell in table_cells:
        r0 = max(int(getattr(cell, "start_row_offset_idx", 0)), 0)
        r1 = min(int(getattr(cell, "end_row_offset_idx", r0)), num_rows - 1)
        c0 = max(int(getattr(cell, "start_col_offset_idx", 0)), 0)
        c1 = min(int(getattr(cell, "end_col_offset_idx", c0)), num_cols - 1)
        if r0 >= num_rows or c0 >= num_cols:
            continue
        text = _normalize_text(getattr(cell, "text", "") or "")
        is_header = bool(getattr(cell, "column_header", False))
        cell_map[(r0, c0)] = (text, r1 - r0 + 1, c1 - c0 + 1, is_header)

    # Positions already covered by a rowspan from a previous row.
    occupied: set[tuple[int, int]] = set()
    thead_rows: list[str] = []
    tbody_rows: list[str] = []

    for r in range(num_rows):
        row_parts: list[str] = []
        for c in range(num_cols):
            if (r, c) in occupied:
                continue
            if (r, c) in cell_map:
                text, rowspan, colspan, is_header = cell_map[(r, c)]
                # Mark all cells covered by this span so they are skipped.
                for sr in range(r, r + rowspan):
                    for sc in range(c, c + colspan):
                        if sr != r or sc != c:
                            occupied.add((sr, sc))
                tag = "th" if (is_header or r < header_rows) else "td"
                attrs = ""
                if rowspan > 1:
                    attrs += f' rowspan="{rowspan}"'
                if colspan > 1:
                    attrs += f' colspan="{colspan}"'
                row_parts.append(f"<{tag}{attrs}>{text}</{tag}>")
            else:
                # Cell absent from Docling output; emit an empty placeholder.
                tag = "th" if r < header_rows else "td"
                row_parts.append(f"<{tag}></{tag}>")

        if row_parts:
            row_html = "<tr>" + "".join(row_parts) + "</tr>"
            if r < header_rows:
                thead_rows.append(row_html)
            else:
                tbody_rows.append(row_html)

    if not thead_rows and not tbody_rows:
        return None

    parts = ["<table>"]
    if thead_rows:
        parts.append("<thead>")
        parts.extend(thead_rows)
        parts.append("</thead>")
    if tbody_rows:
        parts.append("<tbody>")
        parts.extend(tbody_rows)
        parts.append("</tbody>")
    parts.append("</table>")
    return "".join(parts)


def _table_cells_to_grid(
    table_cells: list[Any],
    num_rows: int,
    num_cols: int,
) -> tuple[list[list[str]], int]:
    """Convert Docling table cells to a simple row/column grid."""
    if num_rows <= 0 or num_cols <= 0:
        return [], 1

    grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    header_rows = 0

    for cell in table_cells:
        row_start = max(int(getattr(cell, "start_row_offset_idx", 0)), 0)
        row_end = min(int(getattr(cell, "end_row_offset_idx", row_start)), num_rows - 1)
        col_start = max(int(getattr(cell, "start_col_offset_idx", 0)), 0)
        col_end = min(int(getattr(cell, "end_col_offset_idx", col_start)), num_cols - 1)
        text = _normalize_text(getattr(cell, "text", "") or "")

        if getattr(cell, "column_header", False):
            header_rows = max(header_rows, row_end + 1)

        if row_start >= num_rows or col_start >= num_cols:
            continue

        # Propagate text to every spanned position (mirrors HTML colspan/rowspan).
        # This ensures markdown headers of spanning columns carry the header text
        # rather than leaving sibling cells blank.
        for r in range(row_start, row_end + 1):
            for c in range(col_start, col_end + 1):
                if not grid[r][c]:
                    grid[r][c] = text

    if header_rows == 0:
        header_rows = 1
    return grid, header_rows


def _extract_companion_html_tables(pdf_path: Path) -> list[tuple[str | None, str]]:
    """Parse sibling HTML tables when the crawler saved machine-readable markup."""
    html_path = pdf_path.with_name("content.html")
    if not html_path.exists():
        return []

    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []

    soup = BeautifulSoup(html_path.read_text(errors="ignore"), "lxml")
    extracted: list[tuple[str | None, str]] = []
    for table in soup.find_all("table"):
        rows: list[list[str]] = []
        header_rows = 0
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"])
            if not cells:
                continue
            row = [_normalize_text(cell.get_text(" ", strip=True)) for cell in cells]
            if any(cell for cell in row):
                rows.append(row)
                if tr.find_all("th"):
                    header_rows += 1

        markdown = _serialize_table_markdown(rows, header_rows=max(header_rows, 1))
        if not markdown:
            continue

        caption_tag = table.find("caption")
        caption = _normalize_text(caption_tag.get_text(" ", strip=True)) if caption_tag else None
        extracted.append((caption or None, markdown))
    return extracted


def _render_pdf_crop(
    pdf_path: Path,
    page_num: int,
    bbox: tuple[float, float, float, float] | None,
    *,
    scale: float = 4.0,
) -> Any | None:
    """Render a high-resolution crop from the original PDF for an item bbox."""
    if bbox is None:
        return None

    try:
        import fitz
        from PIL import Image
    except ImportError:
        return None

    left, top, right, bottom = bbox
    if right <= left or bottom <= top:
        return None

    try:
        with fitz.open(str(pdf_path)) as pdf_doc:
            page = pdf_doc[page_num - 1]
            pix = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale),
                clip=fitz.Rect(left, top, right, bottom),
            )
            return Image.open(io.BytesIO(pix.tobytes("png"))).copy()
    except Exception:
        return None


def _extract_item_image(
    item: Any,
    doc: Any,
    page_obj: Any | None,
    pdf_path: Path,
    page_num: int,
    bbox: tuple[float, float, float, float] | None,
    *,
    prefer_pdf_crop: bool = False,
) -> Any | None:
    """Extract a visual crop for a figure/table item."""
    if prefer_pdf_crop:
        crop = _render_pdf_crop(pdf_path, page_num, bbox, scale=5.0)
        if crop is not None:
            return crop

    try:
        if hasattr(item, "get_image"):
            crop = item.get_image(doc)
            if crop is not None:
                return crop
    except Exception:
        pass

    try:
        img = getattr(item, "image", None)
        if img is not None and hasattr(img, "pil_image") and img.pil_image is not None:
            return img.pil_image
    except Exception:
        pass

    crop = _render_pdf_crop(pdf_path, page_num, bbox, scale=5.0)
    if crop is not None:
        return crop

    if page_obj is None:
        return None

    backend_bbox = getattr(getattr(item, "prov", [None])[0], "bbox", None)
    if backend_bbox is None:
        return None
    try:
        return page_obj.get_image(scale=3.0, cropbox=backend_bbox)
    except Exception:
        return None


def _fill_table_cells_from_backend(table_cells: list[Any], page_obj: Any | None) -> None:
    """Backfill empty table cells from the page backend text layer."""
    if page_obj is None:
        return

    backend = getattr(page_obj, "_backend", None)
    if backend is None or not hasattr(backend, "get_text_in_rect"):
        return

    for cell in table_cells:
        if _normalize_text(getattr(cell, "text", "") or ""):
            continue
        bbox = getattr(cell, "bbox", None)
        if bbox is None:
            continue
        try:
            text = backend.get_text_in_rect(bbox)
        except Exception:
            continue
        cleaned = _normalize_text(text)
        if cleaned:
            cell.text = cleaned


def _build_table_representations_from_structure(
    item: Any,
    page_obj: Any | None,
) -> tuple[str | None, str | None]:
    """Build markdown and HTML from table structure and recovered cell text.

    Returns ``(markdown, html)``. HTML preserves colspan/rowspan structure
    (mirrors Unstructured's ``text_as_html``); markdown is the plain-retrieval
    representation used for chunking.
    """
    table_data = getattr(item, "data", None)
    if table_data is None:
        return None, None
    num_rows = int(getattr(table_data, "num_rows", 0) or 0)
    num_cols = int(getattr(table_data, "num_cols", 0) or 0)
    table_cells = list(copy.deepcopy(getattr(table_data, "table_cells", []) or []))
    if num_rows <= 0 or num_cols <= 0 or not table_cells:
        return None, None

    _fill_table_cells_from_backend(table_cells, page_obj)

    rows, header_rows = _table_cells_to_grid(table_cells, num_rows=num_rows, num_cols=num_cols)
    markdown = _serialize_table_markdown(rows, header_rows=header_rows)
    html = _serialize_table_html(table_cells, num_rows=num_rows, num_cols=num_cols, header_rows=header_rows)
    return markdown, html


def _build_table_markdown_from_structure(
    item: Any,
    doc: Any,
    page_obj: Any | None,
    pdf_path: Path,
) -> str | None:
    """Backward-compatible wrapper returning only table markdown."""
    del doc, pdf_path
    markdown, _ = _build_table_representations_from_structure(item, page_obj)
    return markdown



def _build_table_plain_text(
    markdown: str | None,
    caption: str | None,
) -> str:
    """Build a deterministic plain-text summary for retrieval.

    Ensures every retained table has usable text even when markdown is
    imperfect.  Combines caption, header cells, and flattened cell content.
    """
    parts: list[str] = []
    if caption:
        parts.append(caption)

    if not markdown:
        return " ; ".join(parts) if parts else "(table image)"

    lines = [line for line in markdown.splitlines() if line.strip()]
    rows = [_split_markdown_row(line) for line in lines]
    rows = [row for row in rows if row and not _is_separator_row(row)]

    if rows:
        header_cells = [cell for cell in rows[0] if cell.strip()]
        if header_cells:
            parts.append("Headers: " + " | ".join(header_cells))
        for row in rows[1:6]:
            cells = [cell for cell in row if cell.strip()]
            if cells:
                parts.append(" | ".join(cells))
        remaining = len(rows) - 6
        if remaining > 0:
            parts.append(f"(+{remaining} more rows)")

    return " ; ".join(parts) if parts else "(table image)"


def _extract_table_representations(
    item: Any,
    doc: Any,
    page_obj: Any | None,
    table_index: int = 0,
) -> tuple[str | None, str | None, float, str]:
    """Extract table markdown and HTML from Docling output only.

    v1 policy: Docling is the single structured source for guideline tables.
    No pdfplumber, no companion-HTML markdown candidates, no hard quality
    gate.  The quality score is kept as a diagnostic field for inspection
    and debugging but never used to reject Docling output.

    Returns ``(markdown, html, score, status)`` where *status* is one of:

    * ``"docling_text"``        -- Docling produced usable markdown
    * ``"docling_text_weak"``   -- Docling produced markdown but quality is low
    * ``"image_backed_only"``   -- no text extracted (empty / unparseable)
    """
    # -- Docling candidates: direct export and structure-reconstructed --
    candidates: list[tuple[str, float, str | None]] = []

    direct_md = None
    if hasattr(item, "export_to_markdown"):
        try:
            direct_md = item.export_to_markdown(doc=doc)
        except TypeError:
            direct_md = item.export_to_markdown()
    candidates.append(("docling_direct", _table_markdown_quality(direct_md), direct_md))

    structured_md, structured_html = _build_table_representations_from_structure(
        item, page_obj
    )
    candidates.append(("docling_structure", _table_markdown_quality(structured_md), structured_md))

    best_source, best_score, best_markdown = max(candidates, key=lambda c: c[1])

    # -- Status: no hard gate.  Keep markdown whenever Docling produced any. --
    # score <= -1.0 means truly empty / no rows at all.
    if best_markdown and best_markdown.strip() and best_score > -1.0:
        status = "docling_text" if best_score >= 0.0 else "docling_text_weak"
    else:
        status = "image_backed_only"
        best_markdown = None

    # -- Diagnostic logging (enable with DEBUG level) --
    _log.debug(
        "Table %d: %s | selected=%s score=%.2f status=%s",
        table_index + 1,
        [(n, f"{s:.2f}") for n, s, _ in candidates],
        best_source,
        best_score,
        status,
    )

    return best_markdown, structured_html, best_score, status


def _extract_figure_context(
    elements: list[ParsedElement],
    figure_idx: int,
    char_window: int = 200,
) -> tuple[str, str]:
    """Gather surrounding text context for a figure element."""
    before_parts: list[str] = []
    after_parts: list[str] = []

    # Look backwards for text context
    total_before = 0
    for i in range(figure_idx - 1, -1, -1):
        el = elements[i]
        if el.element_type in ("text", "list"):
            before_parts.insert(0, el.text)
            total_before += len(el.text)
            if total_before >= char_window:
                break

    # Look forwards for text context
    total_after = 0
    for i in range(figure_idx + 1, len(elements)):
        el = elements[i]
        if el.element_type in ("text", "list"):
            after_parts.append(el.text)
            total_after += len(el.text)
            if total_after >= char_window:
                break

    context_before = " ".join(before_parts)
    context_after = " ".join(after_parts)
    # Trim to window size
    if len(context_before) > char_window:
        context_before = context_before[-char_window:]
    if len(context_after) > char_window:
        context_after = context_after[:char_window]

    return context_before, context_after


def _get_page_num(item: Any) -> int:
    """Extract 1-based page number from a Docling document item."""
    prov = getattr(item, "prov", None)
    if prov and len(prov) > 0:
        first_prov = prov[0]
        page_no = getattr(first_prov, "page_no", None)
        if page_no is not None:
            return int(page_no)
    return 1


def _get_bbox(item: Any) -> tuple[float, ...] | None:
    """Extract bounding box from a Docling document item."""
    prov = getattr(item, "prov", None)
    if prov and len(prov) > 0:
        first_prov = prov[0]
        bbox = getattr(first_prov, "bbox", None)
        if bbox is not None:
            coords = (
                getattr(bbox, "l", 0),
                getattr(bbox, "t", 0),
                getattr(bbox, "r", 0),
                getattr(bbox, "b", 0),
            )
            return coords
    return None


def _extract_caption(item: Any) -> str | None:
    """Extract caption text from a Docling table or picture item."""
    # caption_text is a method in Docling >=2.0
    caption_text_fn = getattr(item, "caption_text", None)
    if callable(caption_text_fn):
        try:
            result = caption_text_fn(doc=None)
            if result and isinstance(result, str) and result.strip():
                return result.strip()
        except Exception:
            pass

    # Fall back to captions list
    captions = getattr(item, "captions", None)
    if captions:
        parts = []
        for cap in captions:
            t = getattr(cap, "text", None) or str(cap)
            if t and t.strip():
                parts.append(t.strip())
        if parts:
            return " ".join(parts)

    return None


def _is_noise_figure(
    item: Any,
    pil_img: Any | None,
    caption: str | None,
    bbox: tuple[float, ...] | None,
    page_num: int,
    total_pages: int,
) -> bool:
    """Return True if this PICTURE element is likely noise (logo, icon, divider).

    Thresholds are taken from GROBID's Document.java (the de-facto standard for
    scientific-document figure filtering) and Docling's area-fraction gate:

    1. Hard pixel floor (GROBID isValidBitmapGraphicObject):
       width < 50 OR height < 50  →  icon / rule / button
       pixel area < 1 000         →  too small to be meaningful
    2. Page-relative area gates (Docling + GROBID):
       area < 1 % of page         →  always noise
       area > 60 % of page        →  decorative background / full-bleed scan
    3. Standalone (no caption) stricter floor (GROBID badStandaloneFigure):
       area < 2 % of page         →  likely decorative without supporting caption
    4. Caption noise keywords: web-crawling artefacts.
    """
    # 1. Hard pixel floor from PIL image dimensions
    if pil_img is not None:
        try:
            w, h = pil_img.size
            if w < 50 or h < 50:
                return True
            if w * h < 1_000:
                return True
        except Exception:
            pass

    # 2 & 3. Bbox area checks (Docling coords are in PDF points; letter ≈ 612×792)
    if bbox is not None and len(bbox) >= 4:
        bw = abs(bbox[2] - bbox[0])
        bh = abs(bbox[3] - bbox[1])
        area = bw * bh
        page_area = 612.0 * 792.0

        area_frac = area / page_area
        if area_frac < 0.01:           # < 1 % of page → always noise
            return True
        if area_frac > 0.60:           # > 60 % of page → decorative background
            return True
        if area_frac < 0.02 and not caption:   # < 2 % + no caption → decorative
            return True

    # 4. Caption noise keywords (web-crawling artefacts)
    if caption:
        noise_keywords = ("print", "pdf", "download", "share", "logo", "icon")
        if any(kw in caption.lower() for kw in noise_keywords):
            return True

    return False


def _infer_heading_level(item: Any, level: int) -> int:
    """Map Docling nesting level to a heading level (1-3)."""
    return min(max(level, 1), 3)


def parse_document(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
) -> list[ParsedElement]:
    """Parse a guideline PDF into typed elements (v1 Stage 1).

    Backend selection (checked in order):

    1. **MinerU server** -- when ``MINERU_SERVER_URL`` is set in the
       environment.  The PDF is sent to the remote server via HTTP and the
       response is converted to ParsedElement objects locally.  Start the
       server with ``scripts/start_mineru_server.py``; open the SSH tunnel
       to aranuka before setting the variable::

           ssh -L 8881:localhost:8881 -p 54321 ra74xew@aranuka.plai.ifi.lmu.de
           export MINERU_SERVER_URL=http://localhost:8881

    2. **Local Docling** -- when ``MINERU_SERVER_URL`` is not set.  Requires
       ``pip install docling``.  Raises ``ImportError`` if not installed.

    Parameters
    ----------
    pdf_path : path to content.pdf
    output_dir : optional directory for extracted figure/table images.
        If provided, figures are saved under ``output_dir/figures`` and tables
        under ``output_dir/tables``.

    Returns
    -------
    list[ParsedElement] in document order, where each element has:
        element_type  -- one of heading, text, table, figure, list, formula
        text          -- cleaned text content
        heading_level -- 1-3 for headings (None otherwise)
        caption       -- for tables/figures when available
        image_path    -- for tables/figures when output_dir is provided
        context_before / context_after -- surrounding text for tables/figures
        table_markdown / table_html / table_extraction_status /
            table_extraction_confidence -- for table elements
        page_num      -- 1-based page number
        bbox          -- bounding box when available

    Raises
    ------
    ImportError
        If ``docling`` is not installed.
    FileNotFoundError
        If *pdf_path* does not exist.

    Non-goals
    ---------
    No sentence splitting, no breadcrumb reconstruction, no retrieval logic,
    no KnowledgeUnit conversion, no generic PDF fallback path.
    """
    # ------------------------------------------------------------------
    # Backend: MinerU server (preferred when MINERU_SERVER_URL is set)
    # ------------------------------------------------------------------
    if os.environ.get("MINERU_SERVER_URL"):
        from surgagent.knowledge_base.ingest.mineru_client import (  # noqa: PLC0415
            parse_via_mineru_server,
        )
        return parse_via_mineru_server(pdf_path, output_dir=output_dir)

    # ------------------------------------------------------------------
    # Backend: local Docling (default when no server URL is configured)
    # ------------------------------------------------------------------
    configure_docling_runtime_env()
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import ConversionStatus
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions
        from docling_core.types.doc import DocItemLabel
    except ImportError as exc:
        raise ImportError(
            "Docling is required for layout-aware PDF parsing. "
            "Install it with: pip install 'surgagent[kb-ingest]' "
            "or: pip install docling>=2.0"
        ) from exc

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # do_cell_matching=False: let TableFormer own the cell content rather than
    # trying to match detected bboxes against the PDF text layer. The matching
    # algorithm can fail on complex spanning tables and return None from
    # export_to_markdown(). Cell text is backfilled from the text layer
    # separately via _fill_table_cells_from_backend when cells are empty.
    pipeline_options = PdfPipelineOptions()
    pipeline_options.document_timeout = 120.0
    pipeline_options.do_ocr = pdf_needs_ocr(pdf_path)
    pipeline_options.force_backend_text = not pipeline_options.do_ocr
    pipeline_options.table_structure_options = TableStructureOptions(do_cell_matching=False)
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = output_dir is not None
    local_artifacts = get_docling_artifacts_path(include_ocr=pipeline_options.do_ocr)
    if local_artifacts is not None:
        pipeline_options.artifacts_path = str(local_artifacts)
    # Render at 2x scale (144 DPI) for ML layout and table detection.
    # Text content from digital PDFs is read from the vector layer and is
    # always lossless regardless of this setting.
    pipeline_options.images_scale = 2.0

    converter = DocumentConverter(
        format_options={"pdf": PdfFormatOption(pipeline_options=pipeline_options)},
    )
    result = converter.convert(str(pdf_path), raises_on_error=False)
    status = getattr(result, "status", None)
    if status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
        errors = []
        for error in getattr(result, "errors", []) or []:
            message = getattr(error, "error_message", None) or str(error)
            if message:
                errors.append(str(message))
        detail = "; ".join(errors) if errors else str(status or "unknown failure")
        raise RuntimeError(f"Docling conversion failed for {pdf_path.name}: {detail}")
    if status == ConversionStatus.PARTIAL_SUCCESS:
        _log.warning("Docling returned PARTIAL_SUCCESS for %s", pdf_path.name)
    doc = result.document
    pages_by_no = {page.page_no: page for page in getattr(result, "pages", [])}
    html_tables = _extract_companion_html_tables(pdf_path)

    # Prepare visual asset output directories
    figures_dir = None
    tables_dir = None
    if output_dir is not None:
        figures_dir = Path(output_dir) / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        tables_dir = Path(output_dir) / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

    elements: list[ParsedElement] = []
    figure_counter = 0
    noise_counter = 0
    table_counter = 0

    # Get total pages for noise detection
    total_pages = getattr(doc, "num_pages", None)
    if total_pages is None:
        try:
            total_pages = len(list(doc.pages))
        except Exception:
            total_pages = 1

    for item, level in doc.iterate_items():
        label = item.label
        page_num = _get_page_num(item)
        bbox = _get_bbox(item)
        page_obj = pages_by_no.get(page_num)

        if label == DocItemLabel.TITLE:
            text = (item.text or "").strip()
            if _is_noise_heading(text):
                continue
            elements.append(ParsedElement(
                element_type="heading",
                text=text,
                heading_level=1,
                page_num=page_num,
                bbox=bbox,
            ))

        elif label == DocItemLabel.SECTION_HEADER:
            text = (item.text or "").strip()
            if _is_noise_heading(text):
                continue
            elements.append(ParsedElement(
                element_type="heading",
                text=text,
                heading_level=_infer_heading_level(item, level),
                page_num=page_num,
                bbox=bbox,
            ))

        elif label == DocItemLabel.TABLE:
            # v1 policy: Docling is the single structured source.  Always
            # preserve the visual crop; keep Docling text best-effort.
            caption = _clean_extracted_caption(_extract_caption(item))
            if not caption:
                caption = _infer_caption_from_pdf_text(
                    pdf_path,
                    page_num,
                    bbox,
                    kind="table",
                )
            if not caption and table_counter < len(html_tables):
                caption = _clean_extracted_caption(html_tables[table_counter][0])

            table_md, table_html, table_score, table_status = _extract_table_representations(
                item=item,
                doc=doc,
                page_obj=page_obj,
                table_index=table_counter,
            )

            # Deterministic plain-text for retrieval: ensures every retained
            # table has usable text even when markdown is imperfect.
            retrieval_text = _build_table_plain_text(table_md, caption)

            image_path_str = None
            if tables_dir is not None:
                table_img = _extract_item_image(
                    item,
                    doc,
                    page_obj,
                    pdf_path,
                    page_num,
                    bbox,
                    prefer_pdf_crop=True,
                )
                if table_img is not None:
                    table_path = tables_dir / f"table_{table_counter + 1:03d}.png"
                    try:
                        table_img.save(str(table_path))
                        image_path_str = str(table_path)
                    except Exception:
                        pass

            elements.append(ParsedElement(
                element_type="table",
                text=retrieval_text,
                table_markdown=table_md,
                table_html=table_html,
                caption=caption,
                image_path=image_path_str,
                table_extraction_status=table_status,
                table_extraction_confidence=table_score,
                page_num=page_num,
                bbox=bbox,
            ))
            table_counter += 1

        elif label == DocItemLabel.PICTURE:
            # PictureItem has no .text — use caption instead.
            # Caption cascade mirrors the table path: Docling first, then
            # bbox-based inference from nearby PDF text lines.
            caption = _clean_extracted_caption(_extract_caption(item))
            if not caption:
                caption = _infer_caption_from_pdf_text(
                    pdf_path,
                    page_num,
                    bbox,
                    kind="figure",
                )

            # Try to get PIL image for noise detection + export
            pil_img = _extract_item_image(
                item,
                doc,
                page_obj,
                pdf_path,
                page_num,
                bbox,
            )

            # Filter out noise: logos, icons, buttons, decorative images
            if _is_noise_figure(item, pil_img, caption, bbox, page_num, total_pages):
                noise_counter += 1
                continue

            figure_counter += 1
            image_path_str = None
            if figures_dir is not None and pil_img is not None:
                fig_filename = f"fig_{figure_counter:03d}.png"
                fig_path = figures_dir / fig_filename
                try:
                    pil_img.save(str(fig_path))
                    image_path_str = str(fig_path)
                except Exception:
                    pass

            elements.append(ParsedElement(
                element_type="figure",
                text=caption or "",
                caption=caption,
                image_path=image_path_str,
                page_num=page_num,
                bbox=bbox,
            ))

        elif label == DocItemLabel.LIST_ITEM:
            text = (item.text or "").strip()
            elements.append(ParsedElement(
                element_type="list",
                text=text,
                page_num=page_num,
                bbox=bbox,
            ))

        elif label == DocItemLabel.FORMULA:
            text = (getattr(item, "text", None) or "").strip()
            elements.append(ParsedElement(
                element_type="formula",
                text=text,
                page_num=page_num,
                bbox=bbox,
            ))

        else:
            # PARAGRAPH, TEXT, CAPTION, FOOTNOTE, etc.
            text = (getattr(item, "text", None) or "").strip()
            if text:
                elements.append(ParsedElement(
                    element_type="text",
                    text=text,
                    page_num=page_num,
                    bbox=bbox,
                ))

    # Second pass: fill in local text context for visual elements.
    for idx, el in enumerate(elements):
        if el.element_type in {"figure", "table"}:
            before, after = _extract_figure_context(elements, idx)
            el.context_before = before
            el.context_after = after

    if noise_counter:
        print(f"  Filtered {noise_counter} noise figures (logos, icons, buttons)")

    return elements
