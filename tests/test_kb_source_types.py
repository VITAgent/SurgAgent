"""Every indexed text chunk must carry a source_type that retrieve() can select."""

from __future__ import annotations

import pytest

from envs.surgagentgym.tools.retrieve import SOURCE_TYPES
from surgagent.knowledge_base.ingest.chunk import build_items_from_parsed_elements
from surgagent.knowledge_base.ingest.parse_pdf import ParsedElement
from surgagent.knowledge_base.ingest.purge import infer_source_type
from surgagent.knowledge_base.surgknow import SourceType

_BODY = (
    "The critical view of safety requires clearing the hepatocystic triangle, "
    "separating the lower gallbladder from the cystic plate and seeing two "
    "structures entering the gallbladder."
)


def _elements() -> list[ParsedElement]:
    return [
        ParsedElement(element_type="heading", text="Critical view of safety", heading_level=2),
        ParsedElement(element_type="text", text=_BODY),
    ]


# (source_id, source_family, document_type, expected source_type), mirroring
# the records staged_pipeline.classify_sources builds for each text source.
_TEXT_SOURCES = [
    ("sages_guidelines", "guideline", "Guideline", "guideline"),
    ("tg18_guidelines", "guideline", "Guideline", "guideline"),
    ("wses_guidelines", "guideline", "Guideline", "guideline"),
    ("statpearls", "statpearls", "StatPearls", "textbook"),
    ("books", "textbook", "Textbook", "textbook"),
    ("open_manual_surgery", "open_manual", "Open Manual of Surgery", "textbook"),
]


@pytest.mark.parametrize(
    ("source_id", "source_family", "document_type", "expected"), _TEXT_SOURCES
)
def test_text_source_chunks_are_retrievable(
    source_id: str, source_family: str, document_type: str, expected: str
) -> None:
    items = build_items_from_parsed_elements(
        _elements(),
        source_id=source_id,
        entry_id="entry-1",
        record={
            "document_type": document_type,
            "source_family": source_family,
            "title": "Example document",
        },
    )

    assert items
    assert {item["source_type"] for item in items} == {expected}
    assert expected in SOURCE_TYPES


@pytest.mark.parametrize(
    "document_type", ["Clinical practice guideline handbook", "Case-based atlas", ""]
)
def test_book_source_type_does_not_depend_on_free_text_metadata(document_type: str) -> None:
    items = build_items_from_parsed_elements(
        _elements(),
        source_id="books",
        entry_id="entry-1",
        record={"document_type": document_type, "source_family": "textbook"},
    )

    assert {item["source_type"] for item in items} == {"textbook"}


def test_unknown_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown knowledge-base source"):
        build_items_from_parsed_elements(
            _elements(),
            source_id="my_notes",
            entry_id="entry-1",
            record={"document_type": "Guideline"},
        )


def test_purge_fallback_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match="Unknown knowledge-base source"):
        infer_source_type({"source_id": "my_notes", "document_type": "Guideline"})


def test_open_manual_keeps_its_own_provenance() -> None:
    items = build_items_from_parsed_elements(
        _elements(),
        source_id="open_manual_surgery",
        entry_id="midline-abdominal-incision",
        record={
            "document_type": "Open Manual of Surgery",
            "source_family": "open_manual",
            "title": "Midline abdominal incision",
        },
    )

    assert all(item["source_id"] == "open_manual_surgery" for item in items)
    assert all(item["source_type"] == "textbook" for item in items)


def test_purge_fallback_classifies_open_manual_as_textbook() -> None:
    record = {"source_id": "open_manual_surgery", "document_type": "Open Manual of Surgery"}
    assert infer_source_type(record) == "textbook"


def test_source_type_enum_matches_retrieve_tool() -> None:
    assert {member.value for member in SourceType} == set(SOURCE_TYPES)
