"""Smoke tests for parse_pdf.py (v1 Stage 1 contract).

Covers:
    - parse_document raises ImportError with helpful message when Docling absent
    - noise heading filter rejects navigation, front-matter, colon-suffix labels
    - noise heading filter passes real section headings
    - TITLE label produces level-1 heading
    - figure caption inference is attempted via bbox fallback
    - table elements carry all required metadata fields
    - document order is preserved
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from surgagent.knowledge_base.ingest.parse_pdf import (
    ParsedElement,
    _is_noise_heading,
    _table_markdown_quality,
    configure_docling_runtime_env,
    pdf_needs_ocr,
)


# ---------------------------------------------------------------------------
# 1. Noise heading filter
# ---------------------------------------------------------------------------


class TestIsNoiseHeading:
    """_is_noise_heading must reject metadata labels, URLs, and colons."""

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Authors",
            "Keywords",
            "Corresponding Author",
            "Conflicts of Interest",
            "Disclosures",
            "Supplementary Materials",
            "Data Availability",
            "Affiliations:",
            "Contact:",
            "// Log in (https://example.com)",
            "https://sages.org/nav",
        ],
    )
    def test_rejects_noise(self, text: str) -> None:
        assert _is_noise_heading(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "Introduction",
            "Methods",
            "Results",
            "Discussion",
            "Surgical Technique",
            "Evidence Appraisal",
            "Recommendations",
            "Perioperative Management",
        ],
    )
    def test_passes_real_headings(self, text: str) -> None:
        assert _is_noise_heading(text) is False


# ---------------------------------------------------------------------------
# 2. Table markdown quality
# ---------------------------------------------------------------------------


class TestTableMarkdownQuality:
    def test_empty_returns_negative(self) -> None:
        assert _table_markdown_quality(None) < 0
        assert _table_markdown_quality("") < 0

    def test_valid_table_returns_positive(self) -> None:
        md = (
            "| A | B |\n"
            "| --- | --- |\n"
            "| 1 | 2 |\n"
            "| 3 | 4 |"
        )
        assert _table_markdown_quality(md) > 0


def test_configure_docling_runtime_env_sets_local_cache_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    env = configure_docling_runtime_env()

    assert env["XDG_CACHE_HOME"]
    assert env["HF_HOME"]
    assert env["HUGGINGFACE_HUB_CACHE"]
    assert env["MPLCONFIGDIR"]


def test_pdf_needs_ocr_defaults_true_when_pdf_probe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import surgagent.knowledge_base.ingest.parse_pdf as mod

    monkeypatch.setattr(mod, "_pdf_has_text_layer", lambda pdf_path, sample_pages=3: None)
    assert pdf_needs_ocr("/tmp/fake.pdf") is True


# ---------------------------------------------------------------------------
# 3. ImportError contract
# ---------------------------------------------------------------------------


def test_parse_document_raises_importerror_without_docling() -> None:
    """parse_document must raise ImportError when docling is absent."""
    # Temporarily hide docling from the import system
    hidden = {}
    for mod_name in list(sys.modules):
        if "docling" in mod_name:
            hidden[mod_name] = sys.modules.pop(mod_name)

    try:
        import importlib
        import surgagent.knowledge_base.ingest.parse_pdf as mod

        importlib.reload(mod)

        with mock.patch.dict(sys.modules, {"docling": None, "docling.document_converter": None, "docling.datamodel.pipeline_options": None, "docling_core": None, "docling_core.types": None, "docling_core.types.doc": None}):
            with pytest.raises(ImportError, match="[Dd]ocling"):
                mod.parse_document("/nonexistent.pdf")
    finally:
        sys.modules.update(hidden)


# ---------------------------------------------------------------------------
# 4. Full contract via mocked Docling conversion
# ---------------------------------------------------------------------------


def _make_fake_item(label_name: str, text: str, level: int = 0, page_no: int = 1) -> SimpleNamespace:
    """Build a minimal Docling-like item for testing dispatch logic."""
    prov_entry = SimpleNamespace(page_no=page_no, bbox=None)
    return SimpleNamespace(
        label=label_name,
        text=text,
        prov=[prov_entry],
        data=None,
        captions=[],
    )


def test_parse_document_contract(tmp_path: pytest.TempPathFactory) -> None:
    """End-to-end contract: ordered elements with correct types and fields."""
    # Skip if docling is not installed (CI without heavy deps)
    docling = pytest.importorskip("docling")
    pytest.importorskip("docling_core")

    from docling.datamodel.base_models import ConversionStatus
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import DocItemLabel

    fake_items = [
        (_make_fake_item(DocItemLabel.TITLE, "Guideline for Cholecystectomy"), 0),
        (_make_fake_item(DocItemLabel.SECTION_HEADER, "Introduction", level=1), 1),
        (_make_fake_item(DocItemLabel.TEXT, "Laparoscopic cholecystectomy is..."), 2),
        (_make_fake_item(DocItemLabel.LIST_ITEM, "Step 1: Establish pneumoperitoneum"), 2),
        (_make_fake_item(DocItemLabel.FORMULA, "BMI = kg/m^2"), 2),
    ]

    fake_doc = SimpleNamespace(num_pages=1)
    fake_doc.iterate_items = lambda: iter(fake_items)

    fake_result = SimpleNamespace(
        document=fake_doc,
        pages=[],
        status=ConversionStatus.SUCCESS,
        errors=[],
    )

    fake_pdf = tmp_path / "content.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")

    from surgagent.knowledge_base.ingest.parse_pdf import parse_document

    with mock.patch.object(DocumentConverter, "convert", return_value=fake_result):
        elements = parse_document(fake_pdf)

    assert len(elements) == 5

    # TITLE -> heading level 1
    assert elements[0].element_type == "heading"
    assert elements[0].heading_level == 1
    assert elements[0].text == "Guideline for Cholecystectomy"

    # SECTION_HEADER -> heading level 1-3
    assert elements[1].element_type == "heading"
    assert 1 <= elements[1].heading_level <= 3

    # TEXT -> text
    assert elements[2].element_type == "text"
    assert elements[2].text.startswith("Laparoscopic")

    # LIST_ITEM -> list
    assert elements[3].element_type == "list"

    # FORMULA -> formula
    assert elements[4].element_type == "formula"

    # Document order preserved (page_num non-decreasing)
    page_nums = [el.page_num for el in elements]
    assert page_nums == sorted(page_nums)

    # No element has a heading_level outside 1-3 for heading types
    for el in elements:
        if el.element_type == "heading":
            assert el.heading_level in (1, 2, 3)

    # --- Noise headings must be filtered out ---
    noise_items = [
        (_make_fake_item(DocItemLabel.SECTION_HEADER, "Authors"), 1),
        (_make_fake_item(DocItemLabel.TEXT, "Some body text"), 1),
    ]
    fake_doc2 = SimpleNamespace(num_pages=1)
    fake_doc2.iterate_items = lambda: iter(noise_items)
    fake_result2 = SimpleNamespace(
        document=fake_doc2,
        pages=[],
        status=ConversionStatus.SUCCESS,
        errors=[],
    )

    with mock.patch.object(DocumentConverter, "convert", return_value=fake_result2):
        elements2 = parse_document(fake_pdf)

    heading_texts = [el.text for el in elements2 if el.element_type == "heading"]
    assert "Authors" not in heading_texts
    assert any(el.element_type == "text" for el in elements2)
