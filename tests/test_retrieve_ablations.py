"""Retrieval ablations of the paper are selectable as condition profiles.

Tab. 24/25: SurgWiki-Open, retrieve budget k in {1, 3}, and C2 without the
case_record source. The main condition's tool contract must stay unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import surgagent
from configs import CONDITIONS
from envs.surgagentgym.tools.retrieve import SOURCE_TYPES, RetrieveTool

_CONDITION_DIR = Path(__file__).resolve().parents[1] / "configs" / "conditions"

# SHA-256 of the default retrieve() schema (description + parameters) used in
# the paper's experiments. Any change to the agent-facing contract shows here.
_DEFAULT_SCHEMA_SHA256 = "2148bd81060d0117995551ee9080633bcdffa98720f94e8836a8836c539fccf2"


def _schema_sha(tool: RetrieveTool) -> str:
    schema = tool.tool_schema
    blob = json.dumps(
        {"schema": schema.to_dict(), "json_schema": schema.to_json_schema()},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def test_condition_list_matches_the_profiles_on_disk() -> None:
    on_disk = {path.stem for path in _CONDITION_DIR.glob("*.yaml")}
    assert set(CONDITIONS) == on_disk
    for name in CONDITIONS:
        profile = yaml.safe_load((_CONDITION_DIR / f"{name}.yaml").read_text())
        assert profile["name"] == name


def test_default_tool_contract_is_unchanged() -> None:
    assert _schema_sha(RetrieveTool()) == _DEFAULT_SCHEMA_SHA256


def test_source_ablation_removes_the_source_from_the_contract() -> None:
    tool = RetrieveTool(source_types=["guideline", "textbook", "tutorial_video"])
    source_param = next(p for p in tool.parameters if p.name == "source_type")

    assert source_param.enum == ["guideline", "textbook", "tutorial_video"]
    assert "case_record" not in tool.description
    assert "case_record" not in source_param.description
    assert "for tutorial_video hits, sampled frames are attached" in tool.description

    result = tool.execute(query="q", knowledge_type="declarative", source_type="case_record")
    assert result.success is False and "case_record" in result.error


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        (1, "Budget: up to 1 call per source_type (no global cap). Across calls"),
        (3, "Budget: up to 3 calls per source_type (no global cap). Repeated calls"),
    ],
)
def test_budget_ablation_states_its_budget(budget: int, expected: str) -> None:
    assert expected in RetrieveTool(max_calls_per_source=budget).description


def _env(condition: str):
    return surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition=condition,
        visual_config="V1",
        toolbox_url="http://stub",  # no local KB
    )


def _call(env, query: str, source_type: str = "guideline") -> str | None:
    error = env.retrieve_guard_error(query=query, source_type=source_type)
    if error is None:
        env.record_retrieve_call(query=query, knowledge_type="declarative", source_type=source_type)
    return error


def test_default_condition_keeps_two_calls_per_source() -> None:
    env = _env("C2")
    try:
        assert env.env_config.kb.max_calls_per_source == 2
        assert env.env_config.kb.source_types == SOURCE_TYPES
        assert _call(env, "cvs criteria") is None
        assert _call(env, "cvs scoring rubric") is None
        assert "already called 2/2" in _call(env, "bile duct injury")
    finally:
        env.close()


def test_budget_conditions_enforce_their_budget() -> None:
    env = _env("C2-Budget1")
    try:
        assert _call(env, "cvs criteria") is None
        assert "already called 1/1" in _call(env, "cvs scoring rubric")
    finally:
        env.close()

    env = _env("C2-Budget3")
    try:
        assert _call(env, "cvs criteria") is None
        assert _call(env, "cvs scoring rubric") is None
        # the third query repeats the first one, not the latest
        assert "identical" in _call(env, "CVS criteria")
        assert _call(env, "bile duct injury classification") is None
        assert "already called 3/3" in _call(env, "anything else")
    finally:
        env.close()


def test_no_case_condition_drops_the_source() -> None:
    env = _env("C2-NoCase")
    try:
        assert env.env_config.kb.source_types == ("guideline", "textbook", "tutorial_video")
        for source in env.env_config.kb.source_types:
            for query in ("first question", "second question"):
                assert _call(env, query, source) is None
        env._current_task = object()
        assert env._retrieve_budget_exhausted()
    finally:
        env._current_task = None
        env.close()


def test_open_condition_excludes_books_from_both_passes() -> None:
    pytest.importorskip("qdrant_client")
    from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase, _qdrant_point_id
    from surgagent.knowledge_base.surgknow import _SparseIndex

    profile = yaml.safe_load((_CONDITION_DIR / "C2-Open.yaml").read_text())
    assert profile["retrieval"]["exclude_source_ids"] == ["books"]

    payloads = {
        "book_hit": {"unit_id": "book_hit", "source_type": "textbook", "source_id": "books",
                     "text": "calot triangle anatomy"},
        "statpearls_hit": {"unit_id": "statpearls_hit", "source_type": "textbook",
                           "source_id": "statpearls", "text": "calot triangle borders"},
    }
    for i in range(4):  # unrelated filler keeps the query terms rare (positive BM25 idf)
        payloads[f"filler_{i}"] = {"unit_id": f"filler_{i}", "source_type": "guideline",
                                   "source_id": "sages_guidelines", "text": f"port placement step {i}"}
    seen_filters: list = []

    class _Client:
        def query_points(self, *, query_filter, **kwargs):  # noqa: ANN001, ANN003
            seen_filters.append(query_filter)
            return SimpleNamespace(points=[])

        def scroll(self, *, scroll_filter, offset, **kwargs):  # noqa: ANN001, ANN003
            seen_filters.append(scroll_filter)
            source = scroll_filter.must[0].match.value
            excluded = set(scroll_filter.must_not[0].match.any) if scroll_filter.must_not else set()
            points = [
                SimpleNamespace(id=_qdrant_point_id(uid), payload={"unit_id": uid})
                for uid, p in payloads.items()
                if p["source_type"] == source and p["source_id"] not in excluded
            ]
            return points, None

        def retrieve(self, *, ids, **kwargs):  # noqa: ANN003
            by_point = {_qdrant_point_id(uid): uid for uid in payloads}
            return [SimpleNamespace(id=i, payload=payloads[by_point[i]]) for i in ids if i in by_point]

    kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
    kb._client = _Client()
    kb._encoder = SimpleNamespace(encode_one=lambda text: np.asarray([1.0, 0.0], dtype=np.float32))
    kb.collection_name = "test"
    kb._has_image_vector = False
    kb._record_count = len(payloads)
    order = list(payloads)
    kb._tokens_by_id = {uid: payloads[uid]["text"].split() for uid in order}
    kb._bm25_order = order
    kb._bm25_index_by_id = {uid: i for i, uid in enumerate(order)}
    kb._sparse_index = _SparseIndex([kb._tokens_by_id[uid] for uid in order])
    kb._bm25_rows_by_source = {}
    kb._exclude_source_ids = ("books",)
    kb._prefetch_dense = kb._prefetch_bm25 = 10
    kb._rrf_k, kb._rerank_top_n, kb._retrieval_rerank_enabled = 60, 30, False

    units = kb.search_top1_by_source("calot triangle", source_type="textbook", return_level="full")

    assert [unit.id for unit in units] == ["statpearls_hit"]
    assert seen_filters and all(f.must_not for f in seen_filters)
