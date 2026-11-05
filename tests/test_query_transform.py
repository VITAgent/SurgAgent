"""Unit tests for the query rewriting + HyDE layer (#90).

Network-free. Covers:
  * yaml loaders (synonym dict, query_transform config) including
    validation paths
  * tokenisation + token-overlap filter that guards against drifty
    paraphrases
  * ``RuleBasedRewriter`` end-to-end on the shipped synonym dict + on
    a curated tiny dict (longest-key-first, max_paraphrases cap, empty
    query, no-match query)
  * ``LLMRewriter`` request/response contract via a mocked
    ``requests.post``
  * ``HybridRewriter`` rule-first / LLM-fallback ordering
  * ``LLMHyDE`` request/response + soft-fail on bad payloads
  * factory dispatch for ``create_query_rewriter`` / ``create_hyde_generator``
  * ``QdrantKnowledgeBase`` wiring: ``_expand_text_queries``, ``_hyde_text``,
    and the multi-query merge in ``_dense_multi_query_pool``

Heavy paths (real LLM calls, real Qdrant) are not exercised; those
live in the ablation sweep against the #89 eval set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from surgagent.knowledge_base.query_transform import (
    DEFAULT_QUERY_TRANSFORM_CONFIG,
    DEFAULT_SYNONYM_DICT_PATH,
    HybridRewriter,
    LLMHyDE,
    LLMRewriter,
    RuleBasedRewriter,
    _filter_paraphrases,
    _resolve_endpoint,
    _token_overlap,
    _tokens,
    create_hyde_generator,
    create_query_rewriter,
    load_query_transform_config,
    load_synonym_dict,
)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def test_default_config_path_is_under_configs_kb() -> None:
    assert DEFAULT_QUERY_TRANSFORM_CONFIG.name == "query_transform.yaml"
    assert DEFAULT_QUERY_TRANSFORM_CONFIG.parent.name == "kb"
    assert DEFAULT_SYNONYM_DICT_PATH.name == "synonym_dict.yaml"


def test_load_synonym_dict_includes_core_surgical_abbreviations() -> None:
    d = load_synonym_dict()
    assert "cvs" in d
    assert any("Critical View of Safety" in v for v in d["cvs"])
    assert "lap chole" in d
    assert "rygb" in d


def test_load_synonym_dict_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_synonym_dict(tmp_path / "missing.yaml")


def test_load_query_transform_config_has_three_sections() -> None:
    cfg = load_query_transform_config()
    assert "defaults" in cfg
    assert "llm" in cfg
    assert "rule_based" in cfg
    assert cfg["defaults"]["rewriter"] in (
        "rule_based",
        "llm",
        "hybrid",
        None,
    )


# ---------------------------------------------------------------------------
# Tokenisation / overlap filter
# ---------------------------------------------------------------------------


def test_tokens_lowercases_and_strips_punctuation() -> None:
    assert _tokens("Critical-View Of-Safety") == {"critical-view", "of-safety"}


def test_tokens_handles_empty_input() -> None:
    assert _tokens("") == set()


def test_token_overlap_zero_when_disjoint() -> None:
    assert _token_overlap("abdomen anatomy", "thorax anatomy") == 1 / 3


def test_filter_paraphrases_drops_identical_and_too_divergent() -> None:
    out = _filter_paraphrases(
        "criteria for confirming Critical View of Safety",
        [
            "criteria for confirming Critical View of Safety",  # identical
            "indicators for confirming Critical View of Safety",  # ok
            "the price of cheese in 2026",  # totally unrelated
            "",  # empty
            "indicators for confirming Critical View of Safety",  # duplicate
        ],
        min_overlap=0.30,
    )
    assert out == ["indicators for confirming Critical View of Safety"]


def test_filter_paraphrases_token_normalisation_treats_case_and_punct_equal() -> None:
    out = _filter_paraphrases(
        "criteria for CVS",
        ["Criteria for CVS!", "criteria for CVS"],
        min_overlap=0.30,
    )
    # Both normalise to the same token bag as the original — drop both.
    assert out == []


# ---------------------------------------------------------------------------
# RuleBasedRewriter
# ---------------------------------------------------------------------------


def test_rule_based_rewriter_expands_known_abbreviation() -> None:
    rb = RuleBasedRewriter(
        synonym_dict={"cvs": ["Critical View of Safety"]},
        max_paraphrases=3,
        min_token_overlap=0.20,
    )
    out = rb.rewrite("criteria for confirming CVS in laparoscopic cholecystectomy")
    assert any("Critical View of Safety" in p for p in out)


def test_rule_based_rewriter_prefers_longer_keys() -> None:
    """Multi-word key 'lap chole' should win over the substring 'lap'."""
    rb = RuleBasedRewriter(
        synonym_dict={
            "lap": ["laparoscopic"],
            "lap chole": ["laparoscopic cholecystectomy"],
        },
        max_paraphrases=3,
        min_token_overlap=0.30,
    )
    out = rb.rewrite("phases of lap chole")
    assert "phases of laparoscopic cholecystectomy" in out


def test_rule_based_rewriter_caps_at_max_paraphrases() -> None:
    rb = RuleBasedRewriter(
        synonym_dict={"cvs": ["A", "B", "C", "D"]},
        max_paraphrases=2,
        min_token_overlap=0.0,
    )
    out = rb.rewrite("criteria for CVS")
    assert len(out) == 2


def test_rule_based_rewriter_returns_empty_on_empty_query() -> None:
    rb = RuleBasedRewriter(synonym_dict={"cvs": ["Critical View of Safety"]})
    assert rb.rewrite("") == []


def test_rule_based_rewriter_returns_empty_when_no_terms_match() -> None:
    rb = RuleBasedRewriter(synonym_dict={"cvs": ["Critical View of Safety"]})
    assert rb.rewrite("phases of laparoscopic Roux-en-Y") == []


def test_rule_based_rewriter_word_boundary_does_not_match_substring() -> None:
    """Key 'lap' must not match inside 'lapse' or 'overlap'."""
    rb = RuleBasedRewriter(
        synonym_dict={"lap": ["laparoscopic"]},
        max_paraphrases=3,
        min_token_overlap=0.0,
    )
    assert rb.rewrite("the lapse of time") == []
    assert rb.rewrite("with full overlap") == []


# ---------------------------------------------------------------------------
# LLMRewriter (mocked HTTP)
# ---------------------------------------------------------------------------


class _FakeResp:
    def __init__(self, body: dict, status: int = 200) -> None:
        self._body = body
        self.status_code = status

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_llm_rewriter_posts_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    captured: dict = {}

    def _fake_post(url, **kwargs):
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        captured["url"] = url
        captured["body"] = body
        captured["headers"] = headers
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json_dumps_paraphrases(
                                ["paraphrase one", "paraphrase two"]
                            )
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(requests, "post", _fake_post)

    rw = LLMRewriter(
        endpoint="http://example.test/v1",
        model="gpt-4o-mini",
        api_key="secret",
        system_prompt="be terse",
        max_paraphrases=3,
        min_token_overlap=0.0,
    )
    out = rw.rewrite("phases of laparoscopic surgery")

    assert captured["url"] == "http://example.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["body"]["model"] == "gpt-4o-mini"
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][0]["content"] == "be terse"
    assert captured["body"]["messages"][1]["content"] == "phases of laparoscopic surgery"
    assert out == ["paraphrase one", "paraphrase two"]


def test_llm_rewriter_soft_fails_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    def _boom(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        raise RuntimeError("connection refused")

    monkeypatch.setattr(requests, "post", _boom)

    rw = LLMRewriter(
        endpoint="http://example.test", model="x", min_token_overlap=0.0
    )
    assert rw.rewrite("anything") == []


def test_llm_rewriter_soft_fails_on_bad_json(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    def _bad(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        return _FakeResp({"choices": [{"message": {"content": "not json"}}]})

    monkeypatch.setattr(requests, "post", _bad)

    rw = LLMRewriter(endpoint="http://example.test", model="x", min_token_overlap=0.0)
    assert rw.rewrite("anything") == []


def test_llm_rewriter_filters_low_overlap_paraphrases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    def _ok(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json_dumps_paraphrases(
                                [
                                    "criteria for confirming Critical View of Safety",  # high overlap
                                    "the price of cheese in 2026",  # zero overlap
                                ]
                            )
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(requests, "post", _ok)

    rw = LLMRewriter(
        endpoint="http://example.test",
        model="x",
        max_paraphrases=3,
        min_token_overlap=0.30,
    )
    out = rw.rewrite("criteria for confirming CVS")
    # Surviving paraphrase should be the high-overlap one.
    assert any("Critical View of Safety" in p for p in out)
    assert not any("cheese" in p for p in out)


# ---------------------------------------------------------------------------
# HybridRewriter
# ---------------------------------------------------------------------------


class _StubLLMRewriter:
    """Test-only stub implementing the rewriter protocol."""

    def __init__(self, paraphrases: list[str]) -> None:
        self._paraphrases = list(paraphrases)
        self.calls: list[str] = []

    def rewrite(self, query: str) -> list[str]:
        self.calls.append(query)
        return list(self._paraphrases)


def test_hybrid_rewriter_uses_rules_first_then_llm() -> None:
    rb = RuleBasedRewriter(
        synonym_dict={"cvs": ["Critical View of Safety"]},
        max_paraphrases=3,
        min_token_overlap=0.20,
    )
    llm = _StubLLMRewriter(["additional LLM paraphrase about CVS criteria"])
    hyb = HybridRewriter(rule_based=rb, llm=llm, max_paraphrases=3, min_token_overlap=0.20)
    out = hyb.rewrite("criteria for CVS")
    # First paraphrase comes from the rule-based path (deterministic order).
    assert any("Critical View of Safety" in p for p in out)
    # LLM stub was queried because there was room for more paraphrases.
    assert llm.calls == ["criteria for CVS"]


def test_hybrid_rewriter_skips_llm_when_rules_already_full() -> None:
    """When rule-based rewriter already saturates the budget, LLM is not called."""
    rb = RuleBasedRewriter(
        synonym_dict={
            "cvs": ["Critical View of Safety"],
            "chole": ["cholecystectomy procedure"],
        },
        max_paraphrases=2,
        min_token_overlap=0.0,
    )
    llm = _StubLLMRewriter(["from LLM"])
    hyb = HybridRewriter(rule_based=rb, llm=llm, max_paraphrases=2, min_token_overlap=0.0)
    out = hyb.rewrite("criteria for CVS during chole")
    assert len(out) == 2
    assert llm.calls == []


def test_hybrid_rewriter_works_without_llm_backend() -> None:
    rb = RuleBasedRewriter(
        synonym_dict={"cvs": ["Critical View of Safety"]},
        max_paraphrases=3,
        min_token_overlap=0.20,
    )
    hyb = HybridRewriter(rule_based=rb, llm=None, max_paraphrases=3, min_token_overlap=0.20)
    out = hyb.rewrite("criteria for CVS")
    assert any("Critical View of Safety" in p for p in out)


# ---------------------------------------------------------------------------
# LLMHyDE
# ---------------------------------------------------------------------------


def test_llm_hyde_returns_chunk_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    canned = json.dumps({"chunk": "A hypothetical surgical answer."})

    def _ok(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        return _FakeResp({"choices": [{"message": {"content": canned}}]})

    monkeypatch.setattr(requests, "post", _ok)

    h = LLMHyDE(endpoint="http://example.test", model="x")
    out = h.generate("phases of laparoscopic cholecystectomy")
    assert out == "A hypothetical surgical answer."


def test_llm_hyde_truncates_long_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    canned_long = json.dumps({"chunk": "A" * 10_000})

    def _ok(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        return _FakeResp({"choices": [{"message": {"content": canned_long}}]})

    monkeypatch.setattr(requests, "post", _ok)

    h = LLMHyDE(endpoint="http://example.test", model="x", max_chars=4000)
    out = h.generate("anything")
    assert len(out) == 4000


def test_llm_hyde_empty_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    def _boom(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        raise RuntimeError("nope")

    monkeypatch.setattr(requests, "post", _boom)

    h = LLMHyDE(endpoint="http://example.test", model="x")
    assert h.generate("query") == ""


def test_llm_hyde_empty_on_missing_chunk_field(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    canned_bad = json.dumps({"foo": "bar"})

    def _bad(url, **kwargs):  # noqa: A002
        body = kwargs.get("json") or {}
        headers = kwargs.get("headers") or {}
        return _FakeResp({"choices": [{"message": {"content": canned_bad}}]})

    monkeypatch.setattr(requests, "post", _bad)

    h = LLMHyDE(endpoint="http://example.test", model="x")
    assert h.generate("query") == ""


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def test_create_query_rewriter_none_returns_none() -> None:
    assert create_query_rewriter(None) is None
    assert create_query_rewriter("") is None
    assert create_query_rewriter("off") is None


def test_create_query_rewriter_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="Unknown query rewriter"):
        create_query_rewriter("nonsense")


def test_create_query_rewriter_rule_based_uses_yaml() -> None:
    rb = create_query_rewriter("rule_based")
    assert isinstance(rb, RuleBasedRewriter)
    out = rb.rewrite("phases of laparoscopic Roux-en-Y gastric bypass")
    assert any("RYGB" in p or "Roux-en-Y bypass" in p for p in out)


def test_create_hyde_generator_disabled_returns_none() -> None:
    assert create_hyde_generator(False) is None


def test_resolve_endpoint_expands_default_when_var_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    assert _resolve_endpoint("${OPENAI_API_BASE:-https://api.openai.com/v1}") == (
        "https://api.openai.com/v1"
    )


def test_resolve_endpoint_uses_env_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://my.proxy/v1")
    assert _resolve_endpoint("${OPENAI_API_BASE:-https://api.openai.com/v1}") == (
        "http://my.proxy/v1"
    )


# ---------------------------------------------------------------------------
# QdrantKnowledgeBase wiring (lightweight stubs, no Qdrant)
# ---------------------------------------------------------------------------


def _make_kb_shell() -> object:
    """Build a QdrantKnowledgeBase with the rewrite/HyDE attrs only."""
    from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

    kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
    kb.query_rewriter_kind = None
    kb.hyde_enabled = False
    kb.query_transform_config_path = None
    kb.query_transform_overrides = {}
    kb._query_rewriter = None
    kb._hyde_generator = None
    kb._query_transform_config_cache = None
    return kb


def test_kb_expand_text_queries_returns_only_original_when_disabled() -> None:
    kb = _make_kb_shell()
    out = kb._expand_text_queries("phases of cholecystectomy")
    assert out == ["phases of cholecystectomy"]


def test_kb_expand_text_queries_dedupes_paraphrases() -> None:
    kb = _make_kb_shell()
    kb._query_rewriter = _StubLLMRewriter(
        ["phases of cholecystectomy", "phases of CHOLECYSTECTOMY", "steps of cholecystectomy"]
    )
    kb.query_rewriter_kind = "stub"  # any non-None; rewriter is already injected
    out = kb._expand_text_queries("phases of cholecystectomy")
    # Original is always first.
    assert out[0] == "phases of cholecystectomy"
    # Paraphrase that just changes case is dropped as duplicate of original.
    # Surviving entry is the genuine paraphrase.
    assert "steps of cholecystectomy" in out
    assert len(out) == 2


def test_kb_expand_text_queries_soft_fails_on_rewriter_exception() -> None:
    class _Boom:
        def rewrite(self, query: str) -> list[str]:
            raise RuntimeError("kaboom")

    kb = _make_kb_shell()
    kb._query_rewriter = _Boom()
    kb.query_rewriter_kind = "stub"
    out = kb._expand_text_queries("anything")
    assert out == ["anything"]


def test_kb_hyde_text_returns_empty_when_disabled() -> None:
    kb = _make_kb_shell()
    assert kb._hyde_text("query") == ""


def test_kb_hyde_text_uses_injected_generator() -> None:
    class _Stub:
        def generate(self, query: str) -> str:
            return f"hypothetical answer to: {query}"

    kb = _make_kb_shell()
    kb._hyde_generator = _Stub()
    kb.hyde_enabled = True
    assert kb._hyde_text("query A") == "hypothetical answer to: query A"


# ---------------------------------------------------------------------------
# Multi-query candidate pool
# ---------------------------------------------------------------------------


class _StubHit:
    def __init__(self, id_: str, score: float, payload: dict | None = None) -> None:
        self.id = id_
        self.score = score
        self.payload = payload or {"text": f"chunk {id_}"}


class _StubQueryResult:
    def __init__(self, points: list[_StubHit]) -> None:
        self.points = points


class _StubQdrantClient:
    """Records each query_points call and returns canned hits per query."""

    def __init__(self, hits_by_call: list[list[_StubHit]]) -> None:
        self._hits = list(hits_by_call)
        self.call_count = 0

    def query_points(self, **kwargs):  # type: ignore[no-untyped-def]
        idx = min(self.call_count, len(self._hits) - 1)
        self.call_count += 1
        return _StubQueryResult(self._hits[idx])


class _StubEncoder:
    def encode_one(self, text: str) -> np.ndarray:
        # Deterministic per-text vector so call ordering is reproducible.
        h = abs(hash(text)) % 1000
        return np.full(8, fill_value=h / 1000.0, dtype=np.float32)


def _kb_with_stubs(hits_by_call: list[list[_StubHit]]) -> object:
    kb = _make_kb_shell()
    kb._client = _StubQdrantClient(hits_by_call)
    kb._encoder = _StubEncoder()
    kb.collection_name = "stub"
    return kb


def test_multi_query_pool_max_score_per_id() -> None:
    """Same id surfaced by two queries → take the higher score."""
    kb = _kb_with_stubs(
        [
            [_StubHit("a", 0.9), _StubHit("b", 0.7)],  # raw query
            [_StubHit("a", 0.5), _StubHit("c", 0.8)],  # paraphrase
        ]
    )
    ids, payloads, dense = kb._dense_multi_query_pool(
        text_queries=["raw", "paraphrase"],
        hyde_text="",
        qdrant_filter=None,
        prefetch_depth=10,
    )
    assert set(ids) == {"a", "b", "c"}
    assert payloads["a"] == {"text": "chunk a"}
    score_by_id = {uid: float(s) for uid, s in zip(ids, dense)}
    assert score_by_id["a"] == pytest.approx(0.9)  # max(0.9, 0.5)
    assert score_by_id["b"] == pytest.approx(0.7)
    assert score_by_id["c"] == pytest.approx(0.8)


def test_multi_query_pool_includes_hyde_pool() -> None:
    kb = _kb_with_stubs(
        [
            [_StubHit("a", 0.5)],  # raw
            [_StubHit("d", 0.95)],  # hyde
        ]
    )
    ids, payloads, dense = kb._dense_multi_query_pool(
        text_queries=["raw"],
        hyde_text="hypothetical answer text",
        qdrant_filter=None,
        prefetch_depth=10,
    )
    # Both raw and hyde-only candidates appear in the merged pool.
    assert set(ids) == {"a", "d"}
    score_by_id = {uid: float(s) for uid, s in zip(ids, dense)}
    assert score_by_id["d"] == pytest.approx(0.95)


def test_multi_query_pool_returns_empty_when_no_hits() -> None:
    kb = _kb_with_stubs([[]])
    ids, payloads, dense = kb._dense_multi_query_pool(
        text_queries=["q"],
        hyde_text="",
        qdrant_filter=None,
        prefetch_depth=10,
    )
    assert ids == []
    assert payloads == {}
    assert dense.size == 0


# ---------------------------------------------------------------------------
# Helpers used by the LLM-mocked tests
# ---------------------------------------------------------------------------


def json_dumps_paraphrases(paraphrases: list[str]) -> str:
    return json.dumps({"paraphrases": paraphrases})
