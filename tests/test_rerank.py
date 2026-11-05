"""Unit tests for the cross-encoder reranking layer (#105).

Network-free. We exercise:
  * yaml registry loading + spec validation
  * factory dispatch (local backends + remote HTTP)
  * the ``RemoteHTTPReranker`` request/response contract via a mock
    transport — the embed_server integration is tested against a
    monkeypatched ``requests.post``
  * the ``_doc_text_for_rerank`` helper inside qdrant_kb that picks the
    right text representation for table / figure / text chunks
  * ``QdrantKnowledgeBase`` rerank integration via a fake reranker — we
    verify (a) the toggle is honoured, (b) the rerank window is sized
    correctly, (c) ordering changes match the reranker's verdict, and
    (d) the alpha-blend path mixes rerank and hybrid scores correctly.

Heavy model loading and the actual ``HFCrossEncoderReranker`` /
``JinaRerankerV2`` paths are not exercised here; those depend on
HuggingFace downloads and live in the ablation sweep instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surgagent.knowledge_base.rerank import (
    DEFAULT_REGISTRY_PATH,
    RemoteHTTPReranker,
    RerankerSpec,
    _sigmoid,
    create_reranker,
    load_reranker_registry,
)
from surgagent.knowledge_base.qdrant_kb import _doc_text_for_rerank


# ---------------------------------------------------------------------------
# Registry / spec
# ---------------------------------------------------------------------------


def test_shipped_registry_has_three_candidates() -> None:
    registry = load_reranker_registry()
    assert "bge-reranker-v2-m3" in registry
    assert "jina-reranker-v2" in registry
    assert "ms-marco-minilm" in registry


def test_default_registry_path_is_under_configs_kb() -> None:
    assert DEFAULT_REGISTRY_PATH.name == "reranker_models.yaml"
    assert DEFAULT_REGISTRY_PATH.parent.name == "kb"


def test_bge_reranker_spec_is_apache_and_normalises() -> None:
    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    assert spec.backend == "hf-cross-encoder"
    assert spec.model == "BAAI/bge-reranker-v2-m3"
    assert spec.normalize is True
    assert spec.license == "Apache-2.0"
    assert spec.max_length >= 512


def test_jina_reranker_spec_requires_trust_remote_code() -> None:
    spec = load_reranker_registry()["jina-reranker-v2"]
    assert spec.backend == "jina-reranker-v2"
    assert spec.trust_remote_code is True


def test_ms_marco_spec_is_baseline_short_window() -> None:
    spec = load_reranker_registry()["ms-marco-minilm"]
    assert spec.backend == "hf-cross-encoder"
    assert spec.max_length == 512


def test_spec_from_yaml_rejects_missing_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        RerankerSpec.from_yaml("bad", {"model": "x"})


def test_spec_from_yaml_rejects_missing_model() -> None:
    with pytest.raises(ValueError, match="model"):
        RerankerSpec.from_yaml("bad", {"backend": "hf-cross-encoder"})


def test_spec_from_yaml_passes_unknown_keys_to_extra() -> None:
    spec = RerankerSpec.from_yaml(
        "x",
        {"backend": "hf-cross-encoder", "model": "m", "made_up_field": "value"},
    )
    assert spec.extra == {"made_up_field": "value"}


def test_load_reranker_registry_raises_on_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_reranker_registry(tmp_path / "does-not-exist.yaml")


# ---------------------------------------------------------------------------
# Factory dispatch
# ---------------------------------------------------------------------------


def test_factory_routes_remote_when_endpoint_given() -> None:
    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    rer = create_reranker(spec, remote_endpoint="http://localhost:8080")
    assert isinstance(rer, RemoteHTTPReranker)


def test_factory_rejects_unknown_backend() -> None:
    spec = RerankerSpec(key="x", backend="not-a-real-backend", model="m")
    with pytest.raises(ValueError, match="Unsupported reranker backend"):
        create_reranker(spec)


# ---------------------------------------------------------------------------
# RemoteHTTPReranker contract
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, json_body: dict, status: int = 200) -> None:
        self._body = json_body
        self.status_code = status

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_remote_reranker_posts_to_rerank_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    rer = RemoteHTTPReranker(spec, endpoint_url="http://example.test/")

    captured: dict = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["url"] = url
        captured["payload"] = json
        captured["headers"] = headers
        return _FakeResponse({"scores": [0.9, 0.1, 0.5]})

    monkeypatch.setattr(requests, "post", _fake_post)

    scores = rer.rerank("the query", ["a", "b", "c"])

    assert captured["url"] == "http://example.test/rerank"
    assert captured["payload"]["model_key"] == "bge-reranker-v2-m3"
    assert captured["payload"]["query"] == "the query"
    assert captured["payload"]["docs"] == ["a", "b", "c"]
    assert "Authorization" not in captured["headers"]
    assert isinstance(scores, np.ndarray)
    assert scores.tolist() == [pytest.approx(0.9), pytest.approx(0.1), pytest.approx(0.5)]


def test_remote_reranker_attaches_bearer_when_api_key_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    rer = RemoteHTTPReranker(
        spec, endpoint_url="http://example.test", api_key="secret-token"
    )

    captured: dict = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["headers"] = headers
        return _FakeResponse({"scores": [0.0]})

    monkeypatch.setattr(requests, "post", _fake_post)

    rer.rerank("q", ["d"])

    assert captured["headers"]["Authorization"] == "Bearer secret-token"


def test_remote_reranker_rejects_size_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    rer = RemoteHTTPReranker(spec, endpoint_url="http://example.test")

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        return _FakeResponse({"scores": [0.5]})  # wrong: 1 score for 3 docs

    monkeypatch.setattr(requests, "post", _fake_post)

    with pytest.raises(ValueError, match="returned 1 scores for 3 docs"):
        rer.rerank("q", ["a", "b", "c"])


def test_remote_reranker_short_circuits_empty_docs() -> None:
    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    rer = RemoteHTTPReranker(spec, endpoint_url="http://example.test")
    out = rer.rerank("query", [])
    assert isinstance(out, np.ndarray)
    assert out.size == 0


def test_remote_reranker_requires_endpoint() -> None:
    spec = load_reranker_registry()["bge-reranker-v2-m3"]
    with pytest.raises(ValueError, match="endpoint_url is required"):
        RemoteHTTPReranker(spec, endpoint_url="")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_sigmoid_is_numerically_stable_at_extremes() -> None:
    out = _sigmoid(np.asarray([-1000.0, 0.0, 1000.0], dtype=np.float64))
    assert out[0] == pytest.approx(0.0, abs=1e-30)
    assert out[1] == pytest.approx(0.5)
    assert out[2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _doc_text_for_rerank — the chunk-text picker used inside QdrantKB
# ---------------------------------------------------------------------------


def test_doc_text_picks_text_first_and_prepends_heading() -> None:
    payload = {"text": "main body content", "section_heading": "Lower Limb"}
    assert _doc_text_for_rerank(payload) == "Lower Limb\n\nmain body content"


def test_doc_text_falls_back_to_table_markdown_for_table_chunks() -> None:
    payload = {"text": "", "table_markdown": "| a | b |\n| - | - |"}
    out = _doc_text_for_rerank(payload)
    assert "| a | b |" in out


def test_doc_text_falls_back_to_caption_when_text_and_md_empty() -> None:
    payload = {"caption": "Figure 3.2 anatomic relations"}
    assert _doc_text_for_rerank(payload) == "Figure 3.2 anatomic relations"


def test_doc_text_returns_empty_when_nothing_available() -> None:
    assert _doc_text_for_rerank({}) == ""


def test_doc_text_skips_redundant_heading_prepend_when_already_present() -> None:
    payload = {
        "text": "Lower Limb innervation includes the tibial nerve...",
        "section_heading": "Lower Limb",
    }
    out = _doc_text_for_rerank(payload)
    assert out.lower().count("lower limb") == 1


def test_doc_text_truncates_long_chunks_to_char_limit() -> None:
    big = "X" * 8000
    out = _doc_text_for_rerank({"text": big})
    assert len(out) == 4000


# ---------------------------------------------------------------------------
# QdrantKnowledgeBase rerank wiring (using a tiny stub reranker)
# ---------------------------------------------------------------------------


class _FakeReranker:
    """Test-only reranker that scores docs by their position in a wishlist."""

    def __init__(self, wishlist: list[str]) -> None:
        self.wishlist = wishlist
        self.calls: list[dict] = []
        # match the spec attr the production code reads on warning paths
        self.spec = RerankerSpec(key="fake", backend="hf-cross-encoder", model="fake-model")

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        self.calls.append({"query": query, "docs": list(docs)})
        scores = []
        for doc in docs:
            best = -1
            for i, term in enumerate(self.wishlist):
                if term in doc:
                    if best == -1 or i < best:
                        best = i
            scores.append(1.0 / (1.0 + best) if best >= 0 else 0.0)
        return np.asarray(scores, dtype=np.float32)


def _make_kb_with_fake_reranker() -> object:
    """Build a QdrantKnowledgeBase shell that bypasses Qdrant + sidecar I/O.

    We only need ``_apply_rerank`` and ``_compute_rerank_window`` here, which
    operate on numpy arrays and dicts — no live index required.
    """
    from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

    kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
    # mimic only the attributes the rerank path touches
    kb.rerank_model_key = "fake"
    kb.rerank_remote_endpoint = None
    kb.rerank_remote_api_key = None
    kb.rerank_model_config = None
    kb.rerank_prefetch_top_k = None
    kb.alpha_rerank = None
    kb._reranker = None
    return kb


def test_compute_rerank_window_zero_when_disabled() -> None:
    kb = _make_kb_with_fake_reranker()
    kb.rerank_model_key = None  # disabled
    assert kb._compute_rerank_window(top_k=5) == 0


def test_compute_rerank_window_default_is_top_k_times_multiplier() -> None:
    kb = _make_kb_with_fake_reranker()
    # top_k=5 -> 5*10=50, capped by _PREFETCH_DEPTH=200 (no cap here)
    assert kb._compute_rerank_window(top_k=5) == 50


def test_compute_rerank_window_caps_at_prefetch_depth() -> None:
    kb = _make_kb_with_fake_reranker()
    # top_k=30 * 10 = 300, capped at 200
    assert kb._compute_rerank_window(top_k=30) == 200


def test_compute_rerank_window_honours_explicit_override() -> None:
    kb = _make_kb_with_fake_reranker()
    kb.rerank_prefetch_top_k = 25
    # override is taken even when smaller than top_k*10
    assert kb._compute_rerank_window(top_k=5) == 25


def test_compute_rerank_window_caps_explicit_override_at_prefetch_depth() -> None:
    """An explicit override may not exceed the actual hybrid prefetch depth."""
    kb = _make_kb_with_fake_reranker()
    kb.rerank_prefetch_top_k = 1000  # absurdly high
    assert kb._compute_rerank_window(top_k=5) == 200


def test_compute_rerank_window_floors_explicit_override_to_top_k() -> None:
    """An override smaller than top_k still returns at least top_k entries."""
    kb = _make_kb_with_fake_reranker()
    kb.rerank_prefetch_top_k = 3
    assert kb._compute_rerank_window(top_k=10) == 10


def test_apply_rerank_pure_rerank_changes_top_order() -> None:
    """Reranker pulls a tail-ranked relevant doc to the top."""
    kb = _make_kb_with_fake_reranker()
    kb._reranker = _FakeReranker(wishlist=["calot", "critical view"])

    # 4 candidates: hybrid prefers irrelevant docs, reranker prefers calot.
    ids = ["a", "b", "c", "d"]
    payloads = {
        "a": {"text": "generic anatomy lecture introduction"},
        "b": {"text": "operating-room logistics, no surgical content"},
        "c": {"text": "calot triangle dissection: cystic duct identification..."},
        "d": {"text": "completely unrelated dermatology note"},
    }
    hybrid = np.asarray([0.9, 0.8, 0.5, 0.4], dtype=np.float32)

    scores = kb._apply_rerank("calot triangle criteria", ids, hybrid, payloads, window=4)

    # The relevant chunk (c) should now top the order.
    ranked = np.argsort(scores)[::-1]
    assert ids[ranked[0]] == "c"


def test_apply_rerank_alpha_zero_returns_hybrid_order_within_window() -> None:
    """alpha_rerank=0 keeps the hybrid order for the windowed candidates."""
    kb = _make_kb_with_fake_reranker()
    kb.alpha_rerank = 0.0
    kb._reranker = _FakeReranker(wishlist=["calot"])

    ids = ["a", "b", "c"]
    payloads = {
        "a": {"text": "irrelevant"},
        "b": {"text": "calot triangle dissection"},
        "c": {"text": "another irrelevant note"},
    }
    hybrid = np.asarray([0.9, 0.4, 0.6], dtype=np.float32)
    scores = kb._apply_rerank("calot", ids, hybrid, payloads, window=3)
    ranked = np.argsort(scores)[::-1]
    # alpha=0 → rank by hybrid alone within the window
    assert ids[ranked[0]] == "a"


def test_apply_rerank_pushes_non_window_below_window() -> None:
    """Non-windowed candidates must always rank below windowed ones."""
    kb = _make_kb_with_fake_reranker()
    # ``_FakeReranker(wishlist=[])`` returns all-zero scores so that
    # without a tail sentinel the non-windowed entry could tie its way
    # into the top-K.
    kb._reranker = _FakeReranker(wishlist=[])

    ids = ["a", "b", "c", "d", "e"]
    payloads = {uid: {"text": "x"} for uid in ids}
    # Hybrid prefers d and e. We rerank only the top-3 by hybrid (a, b, c
    # rank lower); after rerank d and e (the two highest hybrid) stay in
    # the top-2 of the rerank window, and a,b,c fall to the tail at -inf.
    # Reorder so the windowed candidates end up at indices 2, 3, 4 to
    # exercise the splice path.
    hybrid = np.asarray([0.1, 0.2, 0.3, 0.9, 0.95], dtype=np.float32)
    scores = kb._apply_rerank("q", ids, hybrid, payloads, window=3)
    # Non-windowed (a, b -- the two lowest by hybrid) get -inf:
    assert scores[0] == -np.inf
    assert scores[1] == -np.inf
    # Windowed (c, d, e) get finite scores:
    assert np.all(np.isfinite(scores[2:]))


def test_apply_rerank_alpha_blend_does_not_let_tail_outrank_window() -> None:
    """In the blended branch, tail must stay strictly below the window.

    Regression for the scale-mismatch bug: if the tail kept its raw
    hybrid score (which can exceed 1.0 because the retrieval prior
    multiplies into it) while the window held [0, 1] blended scores,
    the tail could outrank the window.

    Setup: 4 candidates, ``window=2`` → top-2 by hybrid (a, b) get
    blended into [0, 1]. Tail (c, d) has raw hybrid ``2.5`` which is
    larger than any blended value. Without the -inf sentinel, tail
    would top the final ranking even though it was never reranked.
    """
    kb = _make_kb_with_fake_reranker()
    kb.alpha_rerank = 0.5
    kb._reranker = _FakeReranker(wishlist=["calot"])

    ids = ["a_win_high", "b_win_lower", "c_tail_high_raw", "d_tail_high_raw"]
    payloads = {
        "a_win_high": {"text": "calot triangle dissection"},
        "b_win_lower": {"text": "irrelevant body"},
        "c_tail_high_raw": {"text": "irrelevant tail"},
        "d_tail_high_raw": {"text": "irrelevant tail"},
    }
    hybrid = np.asarray([5.0, 4.0, 2.5, 2.5], dtype=np.float32)
    scores = kb._apply_rerank("calot", ids, hybrid, payloads, window=2)

    # Tail entries (indices 2 and 3) must be at the sentinel.
    assert scores[2] == -np.inf
    assert scores[3] == -np.inf
    # Top hit must be one of the windowed candidates.
    ranked = np.argsort(scores)[::-1]
    assert ids[ranked[0]] in {"a_win_high", "b_win_lower"}


def test_apply_rerank_falls_back_when_reranker_throws() -> None:
    """A failing reranker is logged and we keep the hybrid scores."""

    class _BrokenReranker:
        spec = RerankerSpec(key="broken", backend="hf-cross-encoder", model="x")

        def rerank(self, q, docs):
            raise RuntimeError("kaboom")

    kb = _make_kb_with_fake_reranker()
    kb._reranker = _BrokenReranker()

    ids = ["a", "b"]
    payloads = {"a": {"text": "x"}, "b": {"text": "y"}}
    hybrid = np.asarray([0.9, 0.1], dtype=np.float32)

    scores = kb._apply_rerank("q", ids, hybrid, payloads, window=2)
    # fallback: hybrid scores unchanged
    np.testing.assert_array_equal(scores, hybrid)


def test_apply_rerank_falls_back_on_size_mismatch() -> None:
    """Reranker returning a wrong-sized score vector → fallback."""

    class _BadSizeReranker:
        spec = RerankerSpec(key="badsz", backend="hf-cross-encoder", model="x")

        def rerank(self, q, docs):
            return np.asarray([0.7], dtype=np.float32)  # wrong: 1 vs len(docs)

    kb = _make_kb_with_fake_reranker()
    kb._reranker = _BadSizeReranker()

    ids = ["a", "b"]
    payloads = {"a": {"text": "x"}, "b": {"text": "y"}}
    hybrid = np.asarray([0.9, 0.1], dtype=np.float32)
    scores = kb._apply_rerank("q", ids, hybrid, payloads, window=2)
    np.testing.assert_array_equal(scores, hybrid)


def test_kb_init_rejects_alpha_outside_zero_one() -> None:
    """``alpha_rerank`` must stay within [0, 1] or be None."""
    from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

    # We avoid full ``setup()``; instantiate with a config that triggers
    # the validation branch and assert the ValueError surfaces.
    with pytest.raises(ValueError, match="alpha_rerank"):
        QdrantKnowledgeBase(config={"alpha_rerank": 1.5, "path": "/tmp/no-such"})
