from __future__ import annotations

from pathlib import Path

from PIL import Image

from surgagent.knowledge_base.ingest.embed import (
    _build_embedding_text,
    _is_visual_image_candidate,
)


def test_caption_first_table_embedding_uses_caption_and_headers() -> None:
    item = {
        "element_type": "table",
        "title": "Safe Cholecystectomy Guideline",
        "section_heading": "Results",
        "table_caption": "Table 2. Outcomes by group",
        "table_markdown": (
            "| Group | LOS |\n"
            "| --- | --- |\n"
            "| A | 2 |\n"
            "| B | 3 |"
        ),
        "text": "Table 2. Outcomes by group\n\n| Group | LOS | ...",
    }

    text = _build_embedding_text(item, table_text_mode="caption-first")

    assert "Table caption: Table 2. Outcomes by group" in text
    assert "Columns: Group, LOS" in text
    assert "Section: Results" in text


def test_caption_first_table_embedding_falls_back_without_caption() -> None:
    item = {
        "element_type": "table",
        "text": "baseline characteristics by cohort",
    }

    text = _build_embedding_text(item, table_text_mode="caption-first")

    assert text == "baseline characteristics by cohort"


def test_caption_first_table_embedding_uses_canonical_caption_field() -> None:
    item = {
        "element_type": "table",
        "caption": "Table 7. Operative outcomes",
        "table_markdown": (
            "| Group | Time |\n"
            "| --- | --- |\n"
            "| A | 32 |\n"
            "| B | 28 |"
        ),
        "text": "",
    }

    text = _build_embedding_text(item, table_text_mode="caption-first")

    assert "Table caption: Table 7. Operative outcomes" in text
    assert "Columns: Group, Time" in text


def test_legacy_table_embedding_keeps_raw_text() -> None:
    item = {
        "element_type": "table",
        "table_caption": "Table 1. Example",
        "text": "raw table chunk text",
    }

    text = _build_embedding_text(item, table_text_mode="legacy")

    assert text == "raw table chunk text"


def test_figure_embedding_uses_caption_section_and_mentions() -> None:
    item = {
        "element_type": "figure",
        "title": "Safe Cholecystectomy Guideline",
        "section_heading": "Critical View of Safety",
        "caption": "Figure 3. Operative setup",
        "mentions": ["Figure 3 illustrates safe exposure before clipping."],
        "text": "Figure 3. Operative setup\nContext around the figure.",
    }

    text = _build_embedding_text(item, table_text_mode="caption-first")

    assert "Document: Safe Cholecystectomy Guideline" in text
    assert "Section: Critical View of Safety" in text
    assert "Figure caption: Figure 3. Operative setup" in text
    assert "Referenced as: Figure 3 illustrates safe exposure before clipping." in text


def test_visual_image_candidate_accepts_tables_without_caption(tmp_path: Path) -> None:
    image_path = tmp_path / "small_table.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(image_path)

    assert _is_visual_image_candidate({"element_type": "table"}, image_path)


def test_visual_image_candidate_filters_uncaptioned_or_tiny_figures(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny_figure.png"
    big = tmp_path / "big_figure.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(tiny)
    Image.new("RGB", (160, 120), (255, 255, 255)).save(big)

    assert not _is_visual_image_candidate(
        {"element_type": "figure", "caption": "Figure 1. Good caption"},
        tiny,
    )
    assert not _is_visual_image_candidate(
        {"element_type": "figure", "caption": "Operative setup"},
        big,
    )
    assert _is_visual_image_candidate(
        {"element_type": "figure", "caption": "Figure 1. Good caption"},
        big,
    )
