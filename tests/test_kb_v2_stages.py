from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from surgagent.knowledge_base.ingest._paths import kb_v2_stage_dir
from surgagent.knowledge_base.ingest.index import (
    DEFAULT_COLLECTION,
    _to_payload,
    build_index,
    default_index_dir,
)
from surgagent.knowledge_base.ingest.staged_pipeline import (
    ClassifiedSource,
    TypedElement,
    _assign_document_caption_index,
    _apply_visual_metadata_to_chunk_items,
    _statpearls_html_to_typed_elements,
    classify_sources,
    run_stage1_classification,
    run_stage2_layout,
    run_stage3_visual_handling,
)
from surgagent.knowledge_base.surgknow import VECTOR_IMAGE


@pytest.fixture(autouse=True)
def _isolate_kb_v2_stage_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import surgagent.knowledge_base.ingest._paths as paths_mod

    root = tmp_path / "derived" / "kb_v2"
    patched = {
        "stage1": root / "stage1_classified",
        "stage2": root / "stage2_layout",
        "stage3": root / "stage3_elements",
        "stage4": root / "stage4_chunks",
        "stage5": root / "stage5_embeddings",
        "output": root / "output" / "index",
    }
    monkeypatch.setattr(paths_mod, "KB_V2_STAGE_DIRS", patched)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_case_library_is_not_in_default_sources() -> None:
    from surgagent.knowledge_base.ingest.staged_pipeline import DEFAULT_SOURCE_SELECTION

    assert "cholect50_case_library" not in DEFAULT_SOURCE_SELECTION


def test_classify_sources_detects_statpearls_pdf_first_and_case_library(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    statpearls_dir = sources_root / "statpearls" / "NBKTEST001"
    statpearls_dir.mkdir(parents=True)
    (statpearls_dir / "content.pdf").write_bytes(b"%PDF-1.4")
    (statpearls_dir / "printable.html").write_text("<html><body><h2>Overview</h2></body></html>", encoding="utf-8")
    (statpearls_dir / "raw.html").write_text("<html><body><h2>Overview</h2></body></html>", encoding="utf-8")
    _write_json(
        statpearls_dir / "article_record.json",
        {
            "title": "StatPearls Example",
            "source_id": "statpearls",
            "license": "CC BY 4.0",
            "procedure": ["cholecystectomy"],
        },
    )

    cholect50_root = tmp_path / "cholect50"
    # Evaluation splits exist on disk but must never be classified.
    for held_out in ("val", "test"):
        _write_jsonl(
            cholect50_root / held_out / "triplet_detection.jsonl",
            [{"id": f"cholect50-triplet_detection-{held_out}-VID02-000001", "answer": []}],
        )
    _write_jsonl(
        cholect50_root / "train" / "triplet_detection.jsonl",
        [
            {
                "id": "cholect50-triplet_detection-train-VID01-000001",
                "answer": ["<grasper, grasp, gallbladder>"],
                "context": {
                    "surgery_type": "laparoscopic cholecystectomy",
                    "phase_hint": "preparation",
                    "video_id": "VID01",
                },
                "metadata": {
                    "dataset": "cholect50",
                    "task": "triplet_detection",
                    "split": "train",
                    "video_id": "VID01",
                    "frame_id": 1,
                },
                "media": [{"kind": "image", "path": "cholect50/videos/VID01/000001.png"}],
            }
        ],
    )

    classified = classify_sources(
        selected_sources=["statpearls", "cholect50_case_library"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=cholect50_root,
    )

    statpearls = next(item for item in classified if item.source_family == "statpearls")
    case_sources = [item for item in classified if item.source_family == "case_library"]
    assert [item.entry_id for item in case_sources] == ["triplet_detection_train"]
    case_source = case_sources[0]

    assert statpearls.ingest_route == "statpearls_pdf_first"
    assert "pdf" in statpearls.input_assets
    assert "printable_html" in statpearls.input_assets
    assert case_source.ingest_route == "case_library"
    assert case_source.source_id == "cholect50_case_library"


def test_classify_sources_detects_open_manual_as_own_category(tmp_path: Path) -> None:
    source_data_root = tmp_path / "source_data"
    entry_dir = source_data_root / "open_manual_surgery_hybrid" / "midline-abdominal-incision"
    entry_dir.mkdir(parents=True)
    (entry_dir / "content.pdf").write_bytes(b"%PDF-1.4")
    (entry_dir / "parsed_elements.json").write_text(
        json.dumps([{"element_type": "text", "text": "Open manual body.", "page_num": 1}]),
        encoding="utf-8",
    )
    _write_json(
        entry_dir / "article_record.json",
        {
            "entry_id": "midline-abdominal-incision",
            "title": "Midline Abdominal Incision",
            "source_id": "open_manual_surgery",
            "source_family": "open_manual",
            "document_type": "Open Manual of Surgery",
            "license": "CC BY-NC 3.0 / VUMC Open Manual reuse terms",
            "source_url": "https://example.test/open-manual/midline",
        },
    )

    classified = classify_sources(
        selected_sources=["open_manual_surgery"],
        sources_root=tmp_path / "sources",
        source_data_root=source_data_root,
        cholect50_root=tmp_path / "cholect50",
    )

    assert len(classified) == 1
    source = classified[0]
    assert source.source_family == "open_manual"
    assert source.source_id == "open_manual_surgery"
    assert source.ingest_route == "mineru_parsed"
    assert source.document_type == "Open Manual of Surgery"
    assert source.metadata["source_url"] == "https://example.test/open-manual/midline"


def test_statpearls_html_elements_extract_visual_captions(tmp_path: Path) -> None:
    html_path = tmp_path / "printable.html"
    html_path.write_text(
        """
        <html>
          <body>
            <h2>Overview</h2>
            <p>Text body for the article.</p>
            <table>
              <caption>Table 1. Baseline characteristics</caption>
              <tr><th>Group</th><th>N</th></tr>
              <tr><td>A</td><td>10</td></tr>
            </table>
            <figure>
              <img src="fig1.png" alt="Figure 1. Operative setup" />
              <figcaption>Figure 1. Operative setup</figcaption>
            </figure>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    source = ClassifiedSource(
        source_family="statpearls",
        source_id="statpearls",
        entry_id="NBKTESTHTML",
        input_assets={"printable_html": str(html_path)},
        ingest_route="statpearls_html_only",
        title="HTML-only StatPearls",
        document_type="StatPearls",
        procedure=["cholecystectomy"],
        license="CC BY 4.0",
    )

    elements = _statpearls_html_to_typed_elements(source, html_path)
    table = next(element for element in elements if element.element_type == "table")
    figure = next(element for element in elements if element.element_type == "figure")

    assert table.caption == "Table 1. Baseline characteristics"
    assert table.table_markdown is not None
    assert figure.caption == "Figure 1. Operative setup"


def test_stage2_layout_supports_statpearls_html_only_fallback(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    entry_dir = sources_root / "statpearls" / "NBKTESTHTMLONLY"
    entry_dir.mkdir(parents=True)
    (entry_dir / "raw.html").write_text(
        """
        <html>
          <body>
            <h2>Background</h2>
            <p>Clean section text for fallback.</p>
            <table>
              <caption>Table 1. HTML fallback table</caption>
              <tr><th>Arm</th><th>N</th></tr>
              <tr><td>A</td><td>12</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    _write_json(
        entry_dir / "article_record.json",
        {
            "title": "HTML-only article",
            "source_id": "statpearls",
            "license": "CC BY 4.0",
            "procedure": ["cholecystectomy"],
        },
    )

    classified_path, _ = run_stage1_classification(
        selected_sources=["statpearls"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=tmp_path / "cholect50",
    )
    run_stage2_layout(classified_path=classified_path)

    typed_path = kb_v2_stage_dir("stage2") / "statpearls" / "NBKTESTHTMLONLY" / "typed_elements.jsonl"
    rows = [
        json.loads(line)
        for line in typed_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert any(row["element_type"] == "heading" for row in rows)
    assert any(row["element_type"] == "text" for row in rows)
    document_md = kb_v2_stage_dir("stage2") / "statpearls" / "NBKTESTHTMLONLY" / "document.md"
    table_md = kb_v2_stage_dir("stage2") / "statpearls" / "NBKTESTHTMLONLY" / "tables_md" / "table_001_p001.md"
    assert document_md.exists()
    assert table_md.exists()
    document_text = document_md.read_text(encoding="utf-8")
    table_text = table_md.read_text(encoding="utf-8")
    assert "Table 1. HTML fallback table" in document_text
    assert "Table 1. HTML fallback table" in table_text
    assert "| Arm | N |" in table_text


def test_stage3_visual_handling_writes_markdown_debug_artifacts(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    entry_dir = sources_root / "statpearls" / "NBKTESTSTAGE3MD"
    entry_dir.mkdir(parents=True)
    (entry_dir / "printable.html").write_text(
        """
        <html>
          <body>
            <h2>Overview</h2>
            <p>Intro before the visual.</p>
            <table>
              <caption>Table 2. Managed outcomes</caption>
              <tr><th>Outcome</th><th>Rate</th></tr>
              <tr><td>Success</td><td>90%</td></tr>
            </table>
            <p>Discussion after the table.</p>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    _write_json(
        entry_dir / "article_record.json",
        {
            "title": "Stage 3 markdown article",
            "source_id": "statpearls",
            "license": "CC BY 4.0",
            "procedure": ["cholecystectomy"],
        },
    )

    classified_path, _ = run_stage1_classification(
        selected_sources=["statpearls"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=tmp_path / "cholect50",
    )
    run_stage2_layout(classified_path=classified_path)
    run_stage3_visual_handling(classified_path=classified_path)

    stage3_dir = kb_v2_stage_dir("stage3") / "statpearls" / "NBKTESTSTAGE3MD"
    document_md = stage3_dir / "document.md"
    table_md = stage3_dir / "tables_md" / "table_001_p001.md"
    qc_summary = json.loads((stage3_dir / "qc_summary.json").read_text(encoding="utf-8"))

    assert document_md.exists()
    assert table_md.exists()
    assert qc_summary["document_markdown_path"] == str(document_md)
    assert qc_summary["num_table_markdown_files"] == 1
    document_text = document_md.read_text(encoding="utf-8")
    table_text = table_md.read_text(encoding="utf-8")
    assert "Table 2. Managed outcomes" in document_text
    assert "## Table Markdown" in table_text
    assert "| Outcome | Rate |" in table_text


def test_document_caption_index_assigns_nearby_missing_table_caption() -> None:
    elements = [
        TypedElement(
            element_type="text",
            text="Table 1. Steering group members and topic allocations",
            caption=None,
            page_num=2,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="table",
            text="Headers: Team and topic | Experts | Residents",
            caption=None,
            page_num=3,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| Team and topic | Experts | Residents |\n| --- | --- | --- |",
        ),
        TypedElement(
            element_type="table",
            text="Headers: Project leads | EAES | SAGES",
            caption=None,
            page_num=3,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| Project leads | EAES | SAGES |\n| --- | --- | --- |",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["document_caption_candidates"] == 1
    assert stats["table_captions_assigned_from_document_index"] == 2
    assert elements[1].caption == "Table 1. Steering group members and topic allocations"
    assert elements[2].caption == "Table 1. Steering group members and topic allocations"
    assert elements[1].metadata["caption_source"] == "document_caption_index"


def test_document_caption_index_deduplicates_repeated_caption_blocks() -> None:
    elements = [
        TypedElement(
            element_type="text",
            text="Table 1. Steering group members and topic allocations",
            caption=None,
            page_num=2,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="text",
            text="Table 1. Steering group members and topic allocations",
            caption=None,
            page_num=2,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="table",
            text="Headers: Team and topic | Experts | Residents",
            caption=None,
            page_num=3,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| Team and topic | Experts | Residents |\n| --- | --- | --- |",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["document_caption_candidates"] == 1
    assert elements[2].caption == "Table 1. Steering group members and topic allocations"


def test_document_caption_index_recovers_table_caption_from_own_markdown() -> None:
    elements = [
        TypedElement(
            element_type="text",
            text="TABLE 24.2 National Institute for Health and Care Excellence discharge criteria.",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="books",
            source_id="books",
        ),
        TypedElement(
            element_type="table",
            text="| TABLE 24.1 Head injury classification using the Glasgow Coma Scale score. | |\n| --- | --- |",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="books",
            source_id="books",
            table_markdown="| TABLE 24.1 Head injury classification using the Glasgow Coma Scale score. | |\n| --- | --- |",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["table_captions_recovered_from_self_text"] == 1
    assert (
        elements[1].caption
        == "TABLE 24.1 Head injury classification using the Glasgow Coma Scale score."
    )
    assert elements[1].metadata["caption_source"] == "table_self_text"


def test_document_caption_index_does_not_overwrite_existing_caption() -> None:
    elements = [
        TypedElement(
            element_type="text",
            text="Table 2. Detached caption",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="table",
            text="Existing table text",
            caption="Table 3. Existing caption",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| A | B |\n| --- | --- |",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["captions_assigned_from_document_index"] == 0
    assert elements[1].caption == "Table 3. Existing caption"
    assert "caption_source" not in elements[1].metadata


def test_document_caption_index_rejects_narrative_table_references() -> None:
    elements = [
        TypedElement(
            element_type="text",
            text="Table 28.11 outlines some indications for operative stabilisation.",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="table",
            text="Headers: Table 6. Outcomes from large series",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| Insertion Technique | Outcome |\n| --- | --- |",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["document_caption_candidates"] == 0
    assert stats["captions_assigned_from_document_index"] == 0
    assert elements[1].caption is None


def test_document_caption_index_stores_narrative_table_reference_as_mention() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="| TABLE 28.11 Indications for surgery in limb trauma. | |\n| --- | --- |",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="books",
            source_id="books",
            table_markdown="| TABLE 28.11 Indications for surgery in limb trauma. | |\n| --- | --- |",
        ),
        TypedElement(
            element_type="text",
            text="Table 28.11 outlines some indications for operative stabilisation.",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="books",
            source_id="books",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["table_captions_recovered_from_self_text"] == 1
    assert stats["document_caption_candidates"] == 0
    assert stats["tables_with_mentions_from_document"] == 1
    assert elements[0].caption == "TABLE 28.11 Indications for surgery in limb trauma."
    assert elements[0].metadata["mentions"] == [
        "Table 28.11 outlines some indications for operative stabilisation."
    ]
    assert elements[0].metadata["description"] == (
        "TABLE 28.11 Indications for surgery in limb trauma. "
        "Table 28.11 outlines some indications for operative stabilisation."
    )
    assert (
        elements[0].metadata["description_source"]
        == "caption_and_document_table_reference"
    )


def test_document_caption_index_normalizes_tab_abbreviation_for_mentions() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="table body",
            caption="Table 2. Postoperative complication rates",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
        TypedElement(
            element_type="text",
            text="Tab 2 summarizes postoperative complications after treatment.",
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["tables_with_mentions_from_document"] == 1
    assert elements[0].metadata["mentions"] == [
        "Tab 2 summarizes postoperative complications after treatment."
    ]


def test_document_caption_index_counts_only_new_mentions_assigned() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="table body",
            caption="Table 4. Antibiotic choices",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            metadata={
                "mentions": [
                    "Table 4 summarizes antibiotic choices for treatment."
                ]
            },
        ),
        TypedElement(
            element_type="text",
            text=(
                "Table 4 summarizes antibiotic choices for treatment. "
                "Table 4 also reports dosing considerations for complicated infection."
            ),
            caption=None,
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["tables_with_mentions_from_document"] == 1
    assert stats["table_mentions_assigned_from_document"] == 1
    assert elements[0].metadata["mentions"] == [
        "Table 4 summarizes antibiotic choices for treatment.",
        "Table 4 also reports dosing considerations for complicated infection.",
    ]


def test_document_caption_index_sets_caption_only_table_description() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="table body",
            caption="Table 2. Criteria for operative management",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["table_descriptions_from_caption_or_mentions"] == 1
    assert elements[0].metadata["description"] == (
        "Table 2. Criteria for operative management"
    )
    assert elements[0].metadata["description_source"] == "caption"


def test_stage4_visual_metadata_carries_mentions_to_items() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="table text",
            caption="Table 1. Outcomes",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            metadata={
                "caption_source": "document_caption_index",
                "caption_label": "table 1",
                "mentions": ["Table 1 shows the outcomes used for grading."],
                "description": (
                    "Table 1. Outcomes "
                    "Table 1 shows the outcomes used for grading."
                ),
                "description_source": "caption_and_document_table_reference",
            },
        )
    ]
    items = [{"element_type": "table", "caption": "Table 1. Outcomes"}]

    _apply_visual_metadata_to_chunk_items(elements, items)

    assert items[0]["caption_source"] == "document_caption_index"
    assert items[0]["caption_label"] == "table 1"
    assert items[0]["mentions"] == ["Table 1 shows the outcomes used for grading."]
    assert items[0]["description"] == (
        "Table 1. Outcomes Table 1 shows the outcomes used for grading."
    )
    assert items[0]["description_source"] == "caption_and_document_table_reference"


def test_stage4_visual_metadata_strips_mentions_and_labels_figure_fallback() -> None:
    elements = [
        TypedElement(
            element_type="figure",
            text="figure text",
            caption="Figure 2. Operative setup",
            page_num=1,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            metadata={
                "mentions": ["  Figure 2 shows the operative setup.  "],
            },
        )
    ]
    items = [{"element_type": "figure", "caption": "Figure 2. Operative setup"}]

    _apply_visual_metadata_to_chunk_items(elements, items)

    assert items[0]["mentions"] == ["Figure 2 shows the operative setup."]
    assert items[0]["description"] == "Figure 2 shows the operative setup."
    assert items[0]["description_source"] == "document_figure_reference"


def test_stage4_visual_metadata_matches_by_visual_type_not_zip_order() -> None:
    elements = [
        TypedElement(
            element_type="figure",
            text="",
            caption=None,
            page_num=5,
            entry_id="entry",
            source_family="statpearls",
            source_id="statpearls",
        ),
        TypedElement(
            element_type="table",
            text="table text",
            caption="Tongue Musculature and Nerve Supply",
            page_num=7,
            entry_id="entry",
            source_family="statpearls",
            source_id="statpearls",
            metadata={
                "description": "Tongue Musculature and Nerve Supply",
                "description_source": "caption",
            },
        ),
        TypedElement(
            element_type="figure",
            text="",
            caption=None,
            page_num=8,
            entry_id="entry",
            source_family="statpearls",
            source_id="statpearls",
        ),
    ]
    items = [
        {"element_type": "figure", "page_num": 7, "caption": None},
        {
            "element_type": "table",
            "page_num": 7,
            "caption": "Tongue Musculature and Nerve Supply",
        },
        {"element_type": "figure", "page_num": 8, "caption": None},
    ]

    _apply_visual_metadata_to_chunk_items(elements, items)

    assert items[0].get("description") is None
    assert items[1]["description"] == "Tongue Musculature and Nerve Supply"
    assert items[1]["description_source"] == "caption"
    assert items[2].get("description") is None


def test_stage4_visual_metadata_skips_poor_visual_match() -> None:
    elements = [
        TypedElement(
            element_type="table",
            text="table text",
            caption="Table 1. Correct table",
            page_num=2,
            entry_id="entry",
            source_family="guidelines",
            source_id="sages_guidelines",
            table_markdown="| Correct | Table |\n| --- | --- |",
            metadata={
                "description": "Table 1. Correct table",
                "description_source": "caption",
            },
        )
    ]
    items = [
        {
            "element_type": "table",
            "page_num": 9,
            "caption": "Table 9. Different table",
            "table_markdown": "| Different | Table |\n| --- | --- |",
        }
    ]

    _apply_visual_metadata_to_chunk_items(elements, items)

    assert items[0].get("description") is None


def test_document_caption_index_assigns_nearby_missing_figure_caption() -> None:
    elements = [
        TypedElement(
            element_type="figure",
            text="",
            caption=None,
            page_num=4,
            entry_id="entry",
            source_family="guidelines",
            source_id="tg18_guidelines",
        ),
        TypedElement(
            element_type="text",
            text="Fig. 1 Forest plot analysis of technical success rate of ENBD versus EBS",
            caption=None,
            page_num=4,
            entry_id="entry",
            source_family="guidelines",
            source_id="tg18_guidelines",
        ),
    ]

    stats = _assign_document_caption_index(elements)

    assert stats["figure_captions_assigned_from_document_index"] == 1
    assert (
        elements[0].caption
        == "Fig. 1 Forest plot analysis of technical success rate of ENBD versus EBS"
    )
    assert elements[0].text.startswith("Fig. 1 Forest plot")


def test_stage2_layout_runs_docling_preflight_for_guideline_pdfs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import surgagent.knowledge_base.ingest.staged_pipeline as mod
    from surgagent.knowledge_base.ingest.parse_pdf import ParsedElement

    sources_root = tmp_path / "sources"
    entry_dir = sources_root / "sages_guidelines" / "SAGESPREWARM001"
    entry_dir.mkdir(parents=True)
    (entry_dir / "content.pdf").write_bytes(b"%PDF-1.4")
    _write_json(
        entry_dir / "article_record.json",
        {
            "title": "SAGES preflight sample",
            "source_id": "sages_guidelines",
            "license": "society",
            "procedure": ["cholecystectomy"],
        },
    )

    classified_path, _ = run_stage1_classification(
        selected_sources=["sages_guidelines"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=tmp_path / "cholect50",
    )

    calls: list[bool] = []

    monkeypatch.setattr(mod, "pdf_needs_ocr", lambda pdf_path: False)
    monkeypatch.setattr(
        mod,
        "ensure_docling_artifacts",
        lambda *, include_ocr, force=False, progress=False: calls.append(include_ocr) or (tmp_path / "docling-artifacts"),
    )
    monkeypatch.setattr(
        mod,
        "parse_document",
        lambda pdf_path, output_dir=None: [
            ParsedElement(
                element_type="text",
                text="Guideline body text",
                page_num=1,
            )
        ],
    )

    _, manifest_path = run_stage2_layout(classified_path=classified_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert calls == [False]
    assert manifest["docling_preflight"]["status"] == "ready"
    assert manifest["docling_preflight"]["include_ocr"] is False


def test_stage1_resume_is_invalidated_when_selected_sources_change(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    sages_entry = sources_root / "sages_guidelines" / "SAGES001"
    sages_entry.mkdir(parents=True)
    (sages_entry / "content.pdf").write_bytes(b"%PDF-1.4")
    _write_json(sages_entry / "article_record.json", {"title": "SAGES sample", "source_id": "sages_guidelines"})

    tg18_entry = sources_root / "tg18_guidelines" / "TG18001"
    tg18_entry.mkdir(parents=True)
    (tg18_entry / "content.pdf").write_bytes(b"%PDF-1.4")
    _write_json(tg18_entry / "article_record.json", {"title": "TG18 sample", "source_id": "tg18_guidelines"})

    classified_path, manifest_path = run_stage1_classification(
        selected_sources=["sages_guidelines"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=tmp_path / "cholect50",
        resume=False,
    )
    first_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_rows = [
        json.loads(line)
        for line in classified_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert first_manifest["selected_sources"] == ["sages_guidelines"]
    assert [row["source_id"] for row in first_rows] == ["sages_guidelines"]

    classified_path, manifest_path = run_stage1_classification(
        selected_sources=["tg18_guidelines"],
        sources_root=sources_root,
        source_data_root=tmp_path / "source_data",
        cholect50_root=tmp_path / "cholect50",
        resume=True,
    )
    second_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    second_rows = [
        json.loads(line)
        for line in classified_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert second_manifest["selected_sources"] == ["tg18_guidelines"]
    assert [row["source_id"] for row in second_rows] == ["tg18_guidelines"]


def test_build_index_persists_canonical_caption_and_retrieval_metadata(tmp_path: Path) -> None:
    derived = tmp_path / "derived" / "guidelines"
    items = [
        {
            "item_id": "doccap__ch0001",
            "entry_id": "doccap",
            "source_id": "sages_guidelines",
            "document_type": "Guideline",
            "title": "Caption guideline",
            "year": 2025,
            "page_num": 4,
            "total_pages": 8,
            "section_heading": "RESULTS",
            "section_path": ["RESULTS"],
            "section_level": 1,
            "procedure": ["cholecystectomy"],
            "knowledge_type": "declarative",
            "element_type": "figure",
            "caption": "Figure 4. Operative setup",
            "caption_source": "document_caption_index",
            "caption_label": "figure 4",
            "description": "Figure 4. Operative setup is referenced by the results.",
            "description_source": "caption_and_document_figure_reference",
            "mentions": ["The setup is shown in Figure 4."],
            "image_path": "/tmp/figure_004.png",
            "text": "Figure 4. Operative setup\nContext around the figure.",
        }
    ]
    _write_jsonl(derived / "page_items.jsonl", items)
    (derived / "item_ids.json").write_text(json.dumps([items[0]["item_id"]]), encoding="utf-8")
    np.save(str(derived / "embeddings.npy"), np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
    (derived / "image_item_ids.json").write_text(
        json.dumps([items[0]["item_id"]]), encoding="utf-8"
    )
    np.save(
        str(derived / "image_embeddings.npy"),
        np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    manifest = build_index(data_root=tmp_path)
    assert manifest["num_records"] == 1
    assert manifest["num_image_embeddings"] == 1
    assert manifest["image_embedding_dim"] == 3

    tokens_path = default_index_dir(tmp_path) / "bm25_tokens.json"
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    assert items[0]["item_id"] in tokens

    from qdrant_client import QdrantClient

    qdrant_path = default_index_dir(tmp_path) / "qdrant"
    client = QdrantClient(path=str(qdrant_path))
    try:
        scroll, _ = client.scroll(
            collection_name=DEFAULT_COLLECTION, limit=5, with_payload=True
        )
        assert scroll, "expected at least one point in collection"
        payload = scroll[0].payload or {}
        assert payload.get("caption") == "Figure 4. Operative setup"
        assert payload.get("caption_source") == "document_caption_index"
        assert payload.get("caption_label") == "figure 4"
        assert payload.get("description") == (
            "Figure 4. Operative setup is referenced by the results."
        )
        assert payload.get("description_source") == "caption_and_document_figure_reference"
        assert payload.get("mentions") == ["The setup is shown in Figure 4."]
        assert payload.get("image_embedding_ready") is True
        assert payload.get("entities") == []
        assert payload.get("related_chunk_ids") == []
        info = client.get_collection(DEFAULT_COLLECTION)
        vectors = info.config.params.vectors
        vector_keys = vectors.keys() if hasattr(vectors, "keys") else []
        assert VECTOR_IMAGE in vector_keys
    finally:
        client.close()


def test_payload_preserves_missing_description_as_none_and_strips_mentions() -> None:
    payload = _to_payload(
        {
            "item_id": "doccap__ch0001",
            "entry_id": "doccap",
            "source_id": "sages_guidelines",
            "element_type": "table",
            "caption": "Table 1. Outcomes",
            "mentions": ["  Table 1 reports the outcomes.  "],
            "description": "",
            "text": "table text",
        }
    )

    assert payload["description"] is None
    assert payload["mentions"] == ["Table 1 reports the outcomes."]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"image_embeddings_path": "image_embeddings.npy"},
            "image_embeddings_path and image_item_ids_path",
        ),
        (
            {"table_image_item_ids_path": "table_image_item_ids.json"},
            "table_image_embeddings_path and table_image_item_ids_path",
        ),
    ],
)
def test_build_index_rejects_partial_image_sidecar_overrides(
    tmp_path: Path, kwargs: dict[str, str], expected: str
) -> None:
    derived = tmp_path / "derived" / "guidelines"
    item_id = "doc__ch0001"
    _write_jsonl(
        derived / "page_items.jsonl",
        [
            {
                "item_id": item_id,
                "source_id": "sages_guidelines",
                "title": "Guideline",
                "text": "Aligned text chunk.",
            }
        ],
    )
    (derived / "item_ids.json").write_text(json.dumps([item_id]), encoding="utf-8")
    np.save(str(derived / "embeddings.npy"), np.asarray([[1.0, 0.0]], dtype=np.float32))

    resolved_kwargs = {key: derived / value for key, value in kwargs.items()}
    with pytest.raises(ValueError, match=expected):
        build_index(data_root=tmp_path, **resolved_kwargs)


def test_build_index_keeps_clip_chunks_with_identical_text(tmp_path: Path) -> None:
    """A full rebuild must keep the same clips an incremental append keeps.

    Distinct tutorial / case clips can share a caption or template sentence;
    only repeated document text is deduplicated.
    """
    derived = tmp_path / "derived" / "guidelines"
    shared_doc = "The critical view of safety has three criteria that must all be met."
    shared_clip = "During cholecystectomy, the following surgical instruments are visible: grasper."
    items = [
        {"item_id": "book__a", "source_id": "books", "source_type": "textbook", "text": shared_doc},
        {"item_id": "book__b", "source_id": "books", "source_type": "textbook", "text": shared_doc},
        {"item_id": "tut__a", "source_id": "tutorial_video", "source_type": "tutorial_video", "text": shared_clip},
        {"item_id": "tut__b", "source_id": "tutorial_video", "source_type": "tutorial_video", "text": shared_clip},
        {"item_id": "case__a", "source_id": "case_record", "source_type": "case_record", "text": shared_clip},
        {"item_id": "case__b", "source_id": "case_record", "source_type": "case_record", "text": shared_clip},
    ]
    _write_jsonl(derived / "page_items.jsonl", items)
    (derived / "item_ids.json").write_text(
        json.dumps([item["item_id"] for item in items]), encoding="utf-8"
    )
    np.save(str(derived / "embeddings.npy"), np.eye(len(items), 3, dtype=np.float32) + 0.1)

    manifest = build_index(data_root=tmp_path)

    tokens = json.loads((default_index_dir(tmp_path) / "bm25_tokens.json").read_text(encoding="utf-8"))
    assert manifest["num_records"] == 5
    assert sorted(tokens) == ["book__a", "case__a", "case__b", "tut__a", "tut__b"]
