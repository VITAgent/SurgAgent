from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("docling_core", reason="needs the kb-ingest extra")

from docling_core.types.doc import BoundingBox, CoordOrigin, TableCell  # noqa: E402

from surgagent.knowledge_base.ingest.chunk import _heading_anchored_chunks
from surgagent.knowledge_base.ingest.parse_pdf import (
    _build_table_markdown_from_structure,
    _extract_companion_html_tables,
    _extract_table_representations,
    _infer_caption_from_lines,
    _table_markdown_quality,
    ParsedElement,
)


class _FakeBackend:
    def __init__(self, mapping: dict[tuple[float, float, float, float], str]) -> None:
        self._mapping = mapping

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        key = (bbox.l, bbox.t, bbox.r, bbox.b)
        return self._mapping.get(key, "")


def _bbox(l: float, t: float, r: float, b: float) -> BoundingBox:
    return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)


def test_build_table_markdown_backfills_empty_cells_from_backend() -> None:
    cells = [
        TableCell(
            bbox=_bbox(0, 0, 10, 10),
            start_row_offset_idx=0,
            end_row_offset_idx=0,
            start_col_offset_idx=0,
            end_col_offset_idx=0,
            text="",
            column_header=True,
        ),
        TableCell(
            bbox=_bbox(10, 0, 20, 10),
            start_row_offset_idx=0,
            end_row_offset_idx=0,
            start_col_offset_idx=1,
            end_col_offset_idx=1,
            text="",
            column_header=True,
        ),
        TableCell(
            bbox=_bbox(0, 10, 10, 20),
            start_row_offset_idx=1,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=0,
            text="",
        ),
        TableCell(
            bbox=_bbox(10, 10, 20, 20),
            start_row_offset_idx=1,
            end_row_offset_idx=1,
            start_col_offset_idx=1,
            end_col_offset_idx=1,
            text="",
        ),
    ]
    item = SimpleNamespace(
        data=SimpleNamespace(num_rows=2, num_cols=2, table_cells=cells),
    )
    backend = _FakeBackend(
        {
            (0.0, 0.0, 10.0, 10.0): "Study",
            (10.0, 0.0, 20.0, 10.0): "Country",
            (0.0, 10.0, 10.0, 20.0): "Bhayani",
            (10.0, 10.0, 20.0, 20.0): "USA",
        }
    )
    page = SimpleNamespace(_backend=backend)

    markdown = _build_table_markdown_from_structure(
        item,
        doc=None,
        page_obj=page,
        pdf_path=Path("dummy.pdf"),
    )

    assert markdown == (
        "| Study | Country |\n"
        "| --- | --- |\n"
        "| Bhayani | USA |"
    )


def test_table_markdown_quality_ranks_clean_over_garbage() -> None:
    """Quality scoring is diagnostic only -- no threshold gating in v1."""
    clean = (
        "| Study | Country | Sample size |\n"
        "| --- | --- | --- |\n"
        "| Bhayani | USA | 37 |\n"
        "| Caldaro | Italy | 9 |"
    )
    garbage = (
        "| 64 2009-2014 Italy None LHM POEM | 64 2009-2014 Italy None LHM POEM |\n"
        "| --- | --- |\n"
        "| 2012-2015 Italy | None |"
    )

    # Ranking still works: clean scores higher than garbage.
    assert _table_markdown_quality(clean) > _table_markdown_quality(garbage)
    # Both are positive (both have parseable structure).
    assert _table_markdown_quality(clean) > 0
    assert _table_markdown_quality(garbage) > -1.0


def test_extract_companion_html_tables_reads_real_html_tables(tmp_path: Path) -> None:
    pdf_path = tmp_path / "content.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    (tmp_path / "content.html").write_text(
        """
        <html>
          <body>
            <table>
              <caption>Table 1. Included studies</caption>
              <tr><th>Study</th><th>Country</th></tr>
              <tr><td>Bhayani</td><td>USA</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    tables = _extract_companion_html_tables(pdf_path)

    assert len(tables) == 1
    caption, markdown = tables[0]
    assert caption == "Table 1. Included studies"
    assert "| Study | Country |" in markdown


def test_image_backed_only_tables_chunk_to_caption_and_context() -> None:
    elements = [
        ParsedElement(element_type="heading", text="Results", heading_level=1, page_num=1),
        ParsedElement(element_type="text", text="This paragraph introduces the outcome table.", page_num=1),
        ParsedElement(
            element_type="table",
            text="(table image)",
            caption="Table 1. Included studies",
            image_path="/tmp/table_001.png",
            context_before="Patients were stratified by intervention.",
            context_after="The cohorts were then compared at follow-up.",
            table_extraction_status="image_backed_only",
            page_num=2,
        ),
    ]

    chunks = _heading_anchored_chunks(elements)
    table_chunk = next(chunk for chunk in chunks if chunk["element_type"] == "table")

    assert "Table 1. Included studies" in table_chunk["text"]
    assert "Patients were stratified by intervention." in table_chunk["text"]
    assert "The cohorts were then compared at follow-up." in table_chunk["text"]
    assert table_chunk["caption"] == "Table 1. Included studies"
    assert table_chunk["table_caption"] == "Table 1. Included studies"
    assert table_chunk["image_path"] == "/tmp/table_001.png"
    assert table_chunk["table_extraction_status"] == "image_backed_only"


def test_figure_chunks_keep_canonical_caption_field() -> None:
    elements = [
        ParsedElement(element_type="heading", text="Discussion", heading_level=1, page_num=1),
        ParsedElement(
            element_type="figure",
            text="",
            caption="Figure 3. Safety overview",
            context_before="The next figure summarises the results.",
            context_after="The authors discuss the implications below.",
            image_path="/tmp/figure_003.png",
            page_num=2,
        ),
    ]

    chunks = _heading_anchored_chunks(elements)
    figure_chunk = next(chunk for chunk in chunks if chunk["element_type"] == "figure")

    assert figure_chunk["caption"] == "Figure 3. Safety overview"
    assert figure_chunk["table_caption"] is None
    assert "Figure 3. Safety overview" in figure_chunk["text"]


def test_infer_caption_from_lines_handles_multiline_table_caption() -> None:
    lines = [
        ("Introduction", (40.0, 110.0, 200.0, 120.0)),
        ("Table 2. Outcomes by cohort", (60.0, 170.0, 300.0, 182.0)),
        ("at 90-day follow-up", (60.0, 184.0, 250.0, 196.0)),
        ("Unrelated heading", (340.0, 170.0, 460.0, 182.0)),
    ]
    table_bbox = (50.0, 200.0, 450.0, 340.0)

    caption = _infer_caption_from_lines(lines, table_bbox, kind="table")

    assert caption == "Table 2. Outcomes by cohort at 90-day follow-up"


def test_extract_table_representations_docling_only() -> None:
    """v1: Docling is the single structured source; no pdfplumber."""

    clean_md = (
        "| Study | Country |\n"
        "| --- | --- |\n"
        "| Bhayani | USA |"
    )

    class _Item:
        data = None

        @staticmethod
        def export_to_markdown(doc: object | None = None) -> str:
            del doc
            return clean_md

    markdown, table_html, score, status = _extract_table_representations(
        item=_Item(),
        doc=None,
        page_obj=None,
        table_index=0,
    )

    assert markdown == clean_md
    assert status == "docling_text"
    assert score > 0


def test_extract_table_representations_empty_becomes_image_backed() -> None:
    """When Docling produces no text, status is image_backed_only."""

    class _EmptyItem:
        data = None

        @staticmethod
        def export_to_markdown(doc: object | None = None) -> str:
            del doc
            return ""

    markdown, table_html, score, status = _extract_table_representations(
        item=_EmptyItem(),
        doc=None,
        page_obj=None,
    )

    assert markdown is None
    assert status == "image_backed_only"
