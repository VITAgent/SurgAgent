from __future__ import annotations

import json
from pathlib import Path

from surgagent.knowledge_base.ingest.table_image_backfill import (
    TableImageExtractionResult,
    backfill_document,
    export_markdown_versions_document,
    run_table_image_backfill,
)


class _StubExtractor:
    def __init__(self, mapping: dict[str, TableImageExtractionResult], caption_map: dict[str, str] | None = None) -> None:
        self._mapping = mapping
        self._caption_map = caption_map or {}

    def extract(self, image_path: Path, *, caption: str | None = None) -> TableImageExtractionResult:
        return self._mapping[image_path.name]

    def quick_visible_caption(self, image_path: Path) -> str | None:
        return self._caption_map.get(image_path.name)


def _write_json(path: Path, payload: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_backfill_document_accepts_successful_stub_result(tmp_path: Path) -> None:
    document_dir = tmp_path / "sages_guidelines" / "DOC001"
    tables_dir = document_dir / "tables"
    tables_dir.mkdir(parents=True)
    image_path = tables_dir / "table_a.jpg"
    image_path.write_bytes(b"stub")
    _write_json(
        document_dir / "parsed_elements.json",
        [
            {
                "element_type": "table",
                "text": "(table image)",
                "caption": None,
                "page_num": 4,
                "image_path": str(image_path),
                "table_markdown": None,
                "table_html": None,
                "metadata": {},
            }
        ],
    )

    extractor = _StubExtractor(
        {
            "table_a.jpg": TableImageExtractionResult(
                markdown="| A | B |\n| --- | --- |\n| 1 | 2 |",
                html="<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
                caption="Table 1. Example",
                confidence=0.91,
                metrics=None,
                review_reason=None,
                source_image_path=str(image_path),
            )
        }
    )

    summary, review_rows = backfill_document(document_dir, extractor=extractor)

    assert summary["num_successful_updates"] == 1
    assert review_rows == []

    enriched = json.loads((document_dir / "parsed_elements.enriched.json").read_text(encoding="utf-8"))
    record = enriched[0]
    assert record["table_markdown"].startswith("| A | B |")
    assert record["table_html"].startswith("<table>")
    assert record["caption"] == "Table 1. Example"
    assert record["table_extraction_status"] == "agent_image_curated"
    assert record["metadata"]["table_backfill"]["review_required"] is False
    assert record["metadata"]["table_backfill"]["source_image_path"] == str(image_path)


def test_backfill_document_keeps_existing_when_generated_markdown_is_not_better(tmp_path: Path) -> None:
    document_dir = tmp_path / "statpearls" / "NBK0001"
    tables_dir = document_dir / "tables"
    tables_dir.mkdir(parents=True)
    image_path = tables_dir / "table_existing.jpg"
    image_path.write_bytes(b"stub")
    existing_markdown = "| Study | Country |\n| --- | --- |\n| Bhayani | USA |"
    _write_json(
        document_dir / "parsed_elements.json",
        [
            {
                "element_type": "table",
                "text": "old text",
                "caption": "Table 2. Existing",
                "page_num": 2,
                "image_path": str(image_path),
                "table_markdown": existing_markdown,
                "table_html": "<table></table>",
                "metadata": {},
            }
        ],
    )

    extractor = _StubExtractor(
        {
            "table_existing.jpg": TableImageExtractionResult(
                markdown="| Bad |\n| --- |\n| row |",
                html="<table><thead><tr><th>Bad</th></tr></thead><tbody><tr><td>row</td></tr></tbody></table>",
                caption="Table 2. Existing",
                confidence=0.41,
                metrics=None,
                review_reason=None,
                source_image_path=str(image_path),
            )
        }
    )

    summary, review_rows = backfill_document(document_dir, extractor=extractor)

    assert summary["num_kept_existing"] == 1
    assert review_rows == []

    enriched = json.loads((document_dir / "parsed_elements.enriched.json").read_text(encoding="utf-8"))
    record = enriched[0]
    assert record["table_markdown"] == existing_markdown
    assert record["metadata"]["table_backfill"]["action"] == "kept_existing"


def test_backfill_document_marks_review_when_no_deterministic_image_assignment_exists(tmp_path: Path) -> None:
    document_dir = tmp_path / "wses_guidelines" / "DOC002"
    tables_dir = document_dir / "tables"
    tables_dir.mkdir(parents=True)
    _write_json(
        document_dir / "parsed_elements.json",
        [
            {
                "element_type": "table",
                "text": "(table image)",
                "caption": None,
                "page_num": 8,
                "image_path": None,
                "table_markdown": None,
                "table_html": None,
                "metadata": {},
            }
        ],
    )

    summary, review_rows = backfill_document(document_dir, extractor=_StubExtractor({}))

    assert summary["num_review_required"] == 1
    assert review_rows[0]["reason"] == "no_deterministic_image_assignment"

    enriched = json.loads((document_dir / "parsed_elements.enriched.json").read_text(encoding="utf-8"))
    record = enriched[0]
    assert record["metadata"]["table_backfill"]["review_required"] is True
    assert record["metadata"]["table_backfill"]["reason"] == "no_deterministic_image_assignment"


def test_run_table_image_backfill_writes_manifest_and_review_file(tmp_path: Path) -> None:
    document_dir = tmp_path / "tg18_guidelines" / "DOC003"
    tables_dir = document_dir / "tables"
    tables_dir.mkdir(parents=True)
    image_path = tables_dir / "table_only.jpg"
    image_path.write_bytes(b"stub")
    _write_json(
        document_dir / "parsed_elements.json",
        [
            {
                "element_type": "table",
                "text": "(table image)",
                "caption": None,
                "page_num": 3,
                "image_path": str(image_path),
                "table_markdown": None,
                "table_html": None,
                "metadata": {},
            }
        ],
    )

    extractor = _StubExtractor(
        {
            "table_only.jpg": TableImageExtractionResult(
                markdown="| Col |\n| --- |\n| Value |",
                html="<table><thead><tr><th>Col</th></tr></thead><tbody><tr><td>Value</td></tr></tbody></table>",
                caption=None,
                confidence=0.82,
                metrics=None,
                review_reason="weak_header",
                source_image_path=str(image_path),
            )
        }
    )

    from surgagent.knowledge_base.ingest import table_image_backfill as mod

    original = mod.LocalOCRTableImageExtractor
    mod.LocalOCRTableImageExtractor = lambda: extractor
    try:
        manifest = run_table_image_backfill(root=tmp_path, sources=("tg18_guidelines",))
    finally:
        mod.LocalOCRTableImageExtractor = original

    assert manifest["totals"]["documents"] == 1
    assert manifest["totals"]["review_required"] == 1
    assert (tmp_path / "table_backfill_manifest.json").exists()
    review_lines = (tmp_path / "table_backfill_review.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(review_lines) == 1


def test_export_markdown_versions_document_writes_image_link_and_both_versions(tmp_path: Path) -> None:
    document_dir = tmp_path / "sages_guidelines" / "DOC004"
    tables_dir = document_dir / "tables"
    tables_dir.mkdir(parents=True)
    image_path = tables_dir / "table_diff.jpg"
    image_path.write_bytes(b"stub")
    _write_json(
        document_dir / "parsed_elements.enriched.json",
        [
            {
                "element_type": "table",
                "text": "table text",
                "caption": "Table 4. Comparison",
                "page_num": 9,
                "image_path": str(image_path),
                "table_markdown": "| Old | Value |\n| --- | --- |\n| A | 1 |",
                "table_html": "<table></table>",
                "table_extraction_status": "agent_image_curated",
                "metadata": {},
            }
        ],
    )
    extractor = _StubExtractor(
        {
            "table_diff.jpg": TableImageExtractionResult(
                markdown="| New | Value |\n| --- | --- |\n| A | 2 |",
                html="<table><thead><tr><th>New</th><th>Value</th></tr></thead><tbody><tr><td>A</td><td>2</td></tr></tbody></table>",
                caption="Table 4. Comparison",
                confidence=0.77,
                metrics=None,
                review_reason=None,
                source_image_path=str(image_path),
            )
        }
    )

    summary = export_markdown_versions_document(document_dir, extractor=extractor)

    assert summary["num_rendered_files"] == 1
    output_path = document_dir / "tables_md_agent_v2" / "table_001_p009.md"
    content = output_path.read_text(encoding="utf-8")
    assert "## Table Image" in content
    assert "[Open image](" in content
    assert "## Current Markdown" in content
    assert "| Old | Value |" in content
    assert "## Regenerated Markdown V2" in content
    assert "| New | Value |" in content
    assert "```diff" in content
