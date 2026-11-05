"""Issue #10 tests for KB schema, retrieval, and management behavior."""

from __future__ import annotations

import dataclasses
from typing import Any

from surgagent.knowledge_base.pilot.build_pilot import generate_synthetic_units
from surgagent.knowledge_base.surgknow import (
    Granularity,
    KnowledgeBase,
    KnowledgeType,
    KnowledgeUnit,
    Modality,
    SourceType,
    TextContent,
    make_unit_id,
)


def _field_names(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def _new_unit(
    *,
    summary: str,
    keywords: list[str],
    source_type: SourceType = SourceType.GUIDELINE,
    modality: Modality = Modality.TEXT,
    knowledge_type: KnowledgeType = KnowledgeType.DECLARATIVE,
    granularity: Granularity = Granularity.PARAGRAPH,
    procedure: list[str] | None = None,
    phase: list[str] | None = None,
    parent_id: str | None = None,
    content: Any | None = None,
) -> KnowledgeUnit:
    return KnowledgeUnit(
        id=make_unit_id(),
        source_type=source_type,
        modality=modality,
        knowledge_type=knowledge_type,
        procedure=procedure or ["cholecystectomy"],
        phase=phase or [],
        granularity=granularity,
        parent_id=parent_id,
        summary=summary,
        content=content,
        keywords=keywords,
    )


def test_schema_fields():
    assert _field_names(KnowledgeUnit) == [
        "id",
        "source_type",
        "modality",
        "knowledge_type",
        "procedure",
        "phase",
        "granularity",
        "parent_id",
        "child_ids",
        "summary",
        "content",
        "embedding",
        "image_embedding",
        "keywords",
    ]


def test_search_returns_relevant():
    kb = KnowledgeBase(config={"units": generate_synthetic_units(min_per_source=55), "alpha": 0.7})
    results = kb.search("trocar placement", filters={"procedure": "cholecystectomy"}, top_k=5)
    assert results
    assert all("cholecystectomy" in u.procedure for u in results)
    assert getattr(results[0], "relevance_score", 0.0) > 0.0


def test_filter_by_source_type():
    kb = KnowledgeBase(config={"units": generate_synthetic_units(min_per_source=10), "alpha": 0.7})
    results = kb.search(
        "trocar",
        filters={"source_type": SourceType.GUIDELINE},
        top_k=10,
    )
    assert results
    assert all(u.source_type == SourceType.GUIDELINE for u in results)


def test_get_returns_full_content():
    units = generate_synthetic_units(min_per_source=8)
    kb = KnowledgeBase(config={"units": units, "alpha": 0.7})
    search_results = kb.search("trocar placement", top_k=3, return_level="summary")
    assert search_results
    assert all(u.content is None for u in search_results)

    fetched = kb.get(search_results[0].id)
    assert fetched.content is not None


def test_hierarchy_navigation():
    parent = _new_unit(
        summary="Parent unit for dissection strategy.",
        keywords=["dissection", "strategy"],
    )
    child = _new_unit(
        summary="Child unit describing trocar adjustment.",
        keywords=["trocar", "adjustment"],
        parent_id=parent.id,
    )
    kb = KnowledgeBase(config={"units": []})
    kb.add(parent)
    kb.add(child)

    got_parent = kb.get_parent(child.id)
    assert got_parent is not None
    assert got_parent.id == parent.id

    children = kb.get_children(parent.id, depth=1)
    assert len(children) == 1
    assert children[0].id == child.id


def test_bm25_keyword_match():
    target = _new_unit(
        summary="This unit focuses on trocar placement safety.",
        keywords=["trocar", "placement", "safety"],
        content=TextContent(raw="Trocar placement details."),
    )
    distractor_one = _new_unit(
        summary="This unit is about postoperative nausea.",
        keywords=["postoperative", "nausea"],
        content=TextContent(raw="Unrelated to trocar."),
    )
    distractor_two = _new_unit(
        summary="This unit discusses camera fog management.",
        keywords=["camera", "fog", "visibility"],
        content=TextContent(raw="Lens cleaning and anti-fog strategy."),
    )
    kb = KnowledgeBase(config={"units": [target, distractor_one, distractor_two], "alpha": 0.0})
    results = kb.search("trocar placement", top_k=3, return_level="summary")
    assert len(results) == 3
    assert results[0].id == target.id
    assert getattr(results[0], "relevance_score", 0.0) >= getattr(results[1], "relevance_score", 0.0)


def test_add_and_reindex():
    kb = KnowledgeBase(config={"units": []})
    baseline = kb.search("robotic stapler", top_k=3)
    assert baseline == []

    new_unit = _new_unit(
        summary="Robotic stapler placement in cholecystectomy context.",
        keywords=["robotic", "stapler", "placement"],
        source_type=SourceType.TEXTBOOK,
        modality=Modality.TEXT,
        knowledge_type=KnowledgeType.DECLARATIVE,
        granularity=Granularity.SECTION,
        content=TextContent(raw="Robotic stapler guidance text."),
    )
    kb.add(new_unit)
    kb.reindex(scope="all")

    results = kb.search("robotic stapler", top_k=5, return_level="summary")
    assert results
    assert any(unit.id == new_unit.id for unit in results)
