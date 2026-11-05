"""Tests for the unified ``retrieve()`` tool (issues #46, #88, follow-up).

Covers:

* Tool schema: name, required vs optional parameters, ``knowledge_type``
  and ``source_type`` enum surfaces.
* Input validation: empty query, unknown ``knowledge_type``, unknown
  ``source_type``, missing KB.
* Dispatch to ``QdrantKnowledgeBase.retrieve()``: query + source_type
  are forwarded; ``knowledge_type`` is **not** forwarded (pure
  observable per advisor decision on issue #108).
* Narrative output and observable logging in ``ToolResult.metadata``
  on success and on gated failure.
* Tool-side condition gating via ``allowed_knowledge_types``.
* Env wiring: ``RetrieveTool`` is registered when ``enable_retrieve``
  is true in the condition config, and absent otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

import envs  # noqa: F401  -- triggers gym registration
import surgagent  # noqa: F401

from envs.surgagentgym.tools.retrieve import (
    KNOWLEDGE_TYPES,
    SOURCE_TYPES,
    RetrieveTool,
)
from surgagent.knowledge_base.qdrant_kb import RetrievalResult


# ─── Fakes ──────────────────────────────────────────────────────────────


class _FakeKB:
    """Minimal stub honoring the ``KnowledgeBase.retrieve()`` contract."""

    def __init__(self, results: list[RetrievalResult] | None = None) -> None:
        self._results = list(results or [])
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        source_type: str | None = None,
        video_frames: int | None = 4,
        knowledge_type: str | None = None,
        constraints: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append(
            {
                "query": query,
                "source_type": source_type,
                "knowledge_type": knowledge_type,
                "video_frames": video_frames,
                "constraints": (
                    dict(constraints) if isinstance(constraints, dict) else constraints
                ),
                "top_k": top_k,
            }
        )
        return list(self._results)


def _sample_result(unit_id: str = "u-1", source_type: str = "guideline") -> RetrievalResult:
    return RetrievalResult(
        unit_id=unit_id,
        text="Raw chunk text.",
        summary="One-line summary.",
        score=0.83,
        source_type=source_type,
        publication_date="2021-04-01",
        procedure=["cholecystectomy"],
        phase=["3"],
        knowledge_type="procedural",
        metadata={"title": "SAGES CVS primer", "page_num": 7},
    )


# ─── Schema ─────────────────────────────────────────────────────────────


class TestSchema:
    def test_tool_schema_exposes_expected_parameters(self) -> None:
        tool = RetrieveTool()
        schema = tool.tool_schema

        assert schema.name == "retrieve"
        names = [p.name for p in schema.parameters]
        assert names == ["query", "knowledge_type", "source_type"]

        required_names = {p.name for p in schema.parameters if p.required}
        assert required_names == {"query", "knowledge_type", "source_type"}

    def test_knowledge_type_enum_matches_taxonomy(self) -> None:
        tool = RetrieveTool()
        kt_param = next(p for p in tool.parameters if p.name == "knowledge_type")
        assert kt_param.enum == list(KNOWLEDGE_TYPES)

    def test_source_type_enum_matches_taxonomy(self) -> None:
        tool = RetrieveTool()
        st_param = next(p for p in tool.parameters if p.name == "source_type")
        assert st_param.enum == list(SOURCE_TYPES)

    def test_json_schema_declares_required_fields(self) -> None:
        tool = RetrieveTool()
        js = tool.tool_schema.to_json_schema()
        assert js["type"] == "object"
        assert set(js["required"]) == {"query", "knowledge_type", "source_type"}
        assert js["properties"]["knowledge_type"]["enum"] == list(KNOWLEDGE_TYPES)
        assert js["properties"]["source_type"]["enum"] == list(SOURCE_TYPES)


# ─── Input validation ──────────────────────────────────────────────────


class TestInputValidation:
    def test_empty_query_returns_failure(self) -> None:
        tool = RetrieveTool(knowledge_base=_FakeKB())
        result = tool.execute(
            query="   ", knowledge_type="declarative", source_type="guideline"
        )
        assert not result.success
        assert "query" in result.error.lower()

    def test_unknown_knowledge_type_returns_failure(self) -> None:
        tool = RetrieveTool(knowledge_base=_FakeKB())
        result = tool.execute(
            query="anatomy of Calot",
            knowledge_type="wisdom",
            source_type="textbook",
        )
        assert not result.success
        assert "knowledge_type" in result.error

    def test_unknown_source_type_returns_failure(self) -> None:
        tool = RetrieveTool(knowledge_base=_FakeKB())
        result = tool.execute(
            query="q", knowledge_type="declarative", source_type="wikipedia"
        )
        assert not result.success
        assert "source_type" in result.error

    def test_missing_kb_returns_failure(self) -> None:
        tool = RetrieveTool(knowledge_base=None)
        result = tool.execute(
            query="x", knowledge_type="declarative", source_type="guideline"
        )
        assert not result.success
        assert "knowledge base" in result.error.lower()


# ─── KB dispatch ───────────────────────────────────────────────────────


class TestDispatch:
    def test_query_and_source_type_are_forwarded_knowledge_type_is_not(self) -> None:
        kb = _FakeKB(results=[_sample_result()])
        tool = RetrieveTool(knowledge_base=kb)

        result = tool.execute(
            query="criteria for Critical View of Safety",
            knowledge_type="procedural",
            source_type="guideline",
        )

        assert result.success
        assert len(kb.calls) == 1
        call = kb.calls[0]
        assert call["query"] == "criteria for Critical View of Safety"
        assert call["source_type"] == "guideline"
        # Advisor decision: knowledge_type must NOT be forwarded to Qdrant.
        assert call["knowledge_type"] is None

    def test_output_is_narrative_string(self) -> None:
        kb = _FakeKB(results=[_sample_result("u-1")])
        tool = RetrieveTool(knowledge_base=kb)
        result = tool.execute(
            query="cvs criteria", knowledge_type="declarative", source_type="guideline"
        )
        assert result.success
        assert isinstance(result.output, str)
        # Narrative should mention the query and source_type.
        assert "cvs criteria" in result.output
        # Should include the chunk text.
        assert "Raw chunk text." in result.output

    def test_empty_results_yield_no_match_narrative(self) -> None:
        kb = _FakeKB(results=[])
        tool = RetrieveTool(knowledge_base=kb)
        result = tool.execute(
            query="q", knowledge_type="declarative", source_type="case_record"
        )
        assert result.success
        assert isinstance(result.output, str)
        assert "no matching chunk" in result.output.lower()

    def test_kb_exception_surfaces_as_tool_error(self) -> None:
        class BrokenKB:
            def retrieve(self, *a: Any, **kw: Any) -> list[RetrievalResult]:
                raise RuntimeError("boom")

        tool = RetrieveTool(knowledge_base=BrokenKB())
        result = tool.execute(
            query="q", knowledge_type="declarative", source_type="guideline"
        )
        assert not result.success
        assert "boom" in result.error
        # Observable still logged even on failure so trajectory analysis
        # can count failed calls by declared knowledge_type / source_type.
        assert result.metadata["observable"]["knowledge_type"] == "declarative"
        assert result.metadata["observable"]["source_type"] == "guideline"


# ─── Observable logging ────────────────────────────────────────────────


class TestObservable:
    def test_success_logs_observable_block(self) -> None:
        kb = _FakeKB(results=[_sample_result()])
        tool = RetrieveTool(knowledge_base=kb)
        result = tool.execute(
            query="q",
            knowledge_type="conditional",
            source_type="textbook",
        )
        obs = result.metadata["observable"]
        assert obs["knowledge_type"] == "conditional"
        assert obs["source_type"] == "textbook"
        assert obs["num_results"] == 1


# ─── Condition gating (#50 plumbing) ───────────────────────────────────


class TestGating:
    def test_allowed_whitelist_permits_known_type(self) -> None:
        kb = _FakeKB(results=[_sample_result()])
        tool = RetrieveTool(
            knowledge_base=kb,
            allowed_knowledge_types=["declarative", "procedural"],
        )
        result = tool.execute(
            query="q", knowledge_type="procedural", source_type="guideline"
        )
        assert result.success
        assert kb.calls, "KB must be invoked when knowledge_type is whitelisted"

    def test_allowed_whitelist_blocks_unknown_type_without_hitting_kb(self) -> None:
        kb = _FakeKB(results=[_sample_result()])
        tool = RetrieveTool(
            knowledge_base=kb,
            allowed_knowledge_types=["declarative"],
        )
        result = tool.execute(
            query="q", knowledge_type="metacognitive", source_type="guideline"
        )
        assert not result.success
        assert "not available" in result.error
        obs = result.metadata["observable"]
        assert obs["gated"] is True
        assert obs["knowledge_type"] == "metacognitive"
        assert obs["allowed_knowledge_types"] == ["declarative"]
        assert kb.calls == [], "Gated call must short-circuit before the KB"

    def test_permissive_default_accepts_all_four_types(self) -> None:
        kb = _FakeKB(results=[_sample_result()])
        tool = RetrieveTool(knowledge_base=kb)
        for kt in KNOWLEDGE_TYPES:
            result = tool.execute(
                query="q", knowledge_type=kt, source_type="guideline"
            )
            assert result.success, f"{kt} should be accepted by default"

    def test_invalid_value_in_whitelist_is_rejected_at_construction(self) -> None:
        with pytest.raises(ValueError):
            RetrieveTool(
                knowledge_base=_FakeKB(),
                allowed_knowledge_types=["declarative", "bogus"],
            )


# ─── Env wiring ────────────────────────────────────────────────────────


class TestEnvWiring:
    # C3 is deliberately absent: it was repurposed from the never-run
    # "extended KB" tier into the open-web condition (perceive + web_search,
    # enable_retrieve: false). C2/C4/C-Full remain the KB ladder.
    @pytest.mark.parametrize("condition", ["C2", "C4", "C-Full"])
    def test_retrieve_is_registered_when_enable_retrieve_true(
        self, condition: str
    ) -> None:
        # ``toolbox_url`` forces a RemoteToolbox and skips local KB init, so
        # the test never opens a real Qdrant handle (which would collide
        # with other tests / workers in local-mode file locking).
        env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition=condition,
            visual_config="V1",
            toolbox_url="http://stub",
        )
        try:
            assert "retrieve" in env._resolved_tool_names()
        finally:
            env.close()

    @pytest.mark.parametrize("condition", ["C0", "C1"])
    def test_retrieve_is_absent_when_enable_retrieve_false(
        self, condition: str
    ) -> None:
        env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition=condition,
            visual_config="V1",
            toolbox_url="http://stub",
        )
        try:
            assert "retrieve" not in env._resolved_tool_names()
        finally:
            env.close()
