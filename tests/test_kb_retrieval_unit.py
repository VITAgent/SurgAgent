"""Unit tests for the retrieval stack (#89).

Complements the probe-query regression harness at
``surgagent/knowledge_base/eval/harness.py``. Where that harness measures
retrieval *quality* end-to-end against the real Qdrant index, the tests in
this file pin down the *mechanics* that sit under it:

1. Harness metric math (NDCG, recall@k, MRR, per-bucket aggregation).
2. Tokeniser + BM25 sparse scoring over controlled mini-corpora.
3. ``_rescale`` and dense/sparse fusion arithmetic.
4. ``_retrieval_prior`` branching.
5. ``QdrantKnowledgeBase._build_qdrant_filter`` mapping.
6. ``_qdrant_point_id`` determinism and payload -> unit coercion.
7. End-to-end retrieval behaviour on a fake in-memory KB with controlled
   dense vectors and keywords -- the "fake query" behavioural layer.

All tests are deterministic, do not touch the real index, and can run
without the rank-bm25 package (the module falls back to token-overlap).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from surgagent.knowledge_base.eval.harness import (
    _aggregate,
    _evaluate_query,
    _ndcg_single_gold,
)
from surgagent.knowledge_base.qdrant_kb import (
    _qdrant_point_id,
    _retrieval_prior,
    _split_pipe,
    QdrantKnowledgeBase,
)
from surgagent.knowledge_base.surgknow import (
    Granularity,
    KnowledgeBase,
    KnowledgeType,
    KnowledgeUnit,
    Modality,
    SourceType,
    TextContent,
    VECTOR_IMAGE,
    VECTOR_TEXT,
    _DENSE_DIM,
    _rescale,
    _SparseIndex,
    _tokenize,
)


# ---------------------------------------------------------------------------
# Harness metric math
# ---------------------------------------------------------------------------


class TestNDCGSingleGold:
    def test_rank_1_is_1_0(self):
        assert _ndcg_single_gold(1, k=10) == pytest.approx(1.0)

    def test_rank_2_is_log2_inverse(self):
        # DCG = 1 / log2(3)
        assert _ndcg_single_gold(2, k=10) == pytest.approx(1.0 / math.log2(3))

    def test_rank_outside_k_is_zero(self):
        assert _ndcg_single_gold(11, k=10) == 0.0

    def test_rank_none_is_zero(self):
        assert _ndcg_single_gold(None, k=10) == 0.0

    def test_monotonic_decreasing_in_rank(self):
        vals = [_ndcg_single_gold(r, k=10) for r in range(1, 11)]
        assert all(a >= b for a, b in zip(vals, vals[1:]))


class TestAggregate:
    @staticmethod
    def _row(
        *,
        difficulty: str = "easy",
        source_type: str = "guideline",
        rank: int | None = 1,
        hard_negs: int = 0,
        hard_neg_hits: int = 0,
    ) -> dict[str, Any]:
        return {
            "difficulty": difficulty,
            "source_type": source_type,
            "modality": "text",
            "rank": rank,
            "hit@1": int(rank == 1) if rank is not None else 0,
            "hit@5": int(rank is not None and rank <= 5),
            "hit@10": int(rank is not None and rank <= 10),
            "reciprocal_rank": 1.0 / rank if rank is not None else 0.0,
            "ndcg@10": _ndcg_single_gold(rank, k=10),
            "n_hard_neg": hard_negs,
            "hard_neg_in_top10": hard_neg_hits,
        }

    def test_overall_bucket_matches_per_row_averages(self):
        rows = [
            self._row(rank=1),
            self._row(rank=3),
            self._row(rank=None),  # miss
        ]
        out = _aggregate(rows, ())
        assert len(out) == 1
        b = out[0]
        assert b["n_queries"] == 3
        assert b["recall@1"] == pytest.approx(1 / 3, abs=1e-4)
        assert b["recall@5"] == pytest.approx(2 / 3, abs=1e-4)
        assert b["recall@10"] == pytest.approx(2 / 3, abs=1e-4)
        # MRR = (1/1 + 1/3 + 0) / 3
        assert b["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 3.0, abs=1e-4)

    def test_stratified_by_difficulty_splits_rows(self):
        rows = [
            self._row(difficulty="easy", rank=1),
            self._row(difficulty="hard", rank=None),
            self._row(difficulty="hard", rank=None),
        ]
        out = _aggregate(rows, ("difficulty",))
        by = {row["difficulty"]: row for row in out}
        assert by["easy"]["recall@1"] == 1.0
        assert by["hard"]["recall@1"] == 0.0
        assert by["easy"]["n_queries"] == 1
        assert by["hard"]["n_queries"] == 2

    def test_hard_neg_recall_only_reported_when_negs_present(self):
        rows_no_negs = [self._row(rank=1), self._row(rank=2)]
        rows_with_negs = [
            self._row(rank=1, hard_negs=5, hard_neg_hits=4),
            self._row(rank=2, hard_negs=5, hard_neg_hits=5),
        ]
        assert "hard_neg_recall@10" not in _aggregate(rows_no_negs, ())[0]
        got = _aggregate(rows_with_negs, ())[0]
        # (4 + 5) / (5 + 5) = 0.9
        assert got["hard_neg_recall@10"] == pytest.approx(0.9, abs=1e-4)


class TestEvaluateQuery:
    class _StubKB:
        """Stand-in for QdrantKnowledgeBase with deterministic result ids."""

        def __init__(self, ordered_ids: list[str]):
            self._ids = ordered_ids

        def search(self, _query: str, top_k: int):
            class _Hit:
                def __init__(self, uid: str):
                    self.id = uid

            return [_Hit(uid) for uid in self._ids[:top_k]]

    def test_exact_match_at_rank_1(self):
        kb = self._StubKB(["gold", "distractor"])
        query = {
            "query_id": "q1",
            "query": "anything",
            "chunk_id": "gold",
            "difficulty": "easy",
            "source_type": "guideline",
            "source_id": "s1",
            "modality": "text",
            "knowledge_type": "declarative",
            "hard_negative_ids": ["distractor"],
        }
        row = _evaluate_query(kb, query, top_k=5)
        assert row["rank"] == 1
        assert row["hit@1"] == 1
        assert row["reciprocal_rank"] == 1.0
        assert row["hard_neg_in_top10"] == 1

    def test_gold_absent_from_results(self):
        kb = self._StubKB(["a", "b", "c"])
        query = {
            "query_id": "q2",
            "query": "anything",
            "chunk_id": "gold",
            "difficulty": "hard",
            "source_type": "guideline",
            "source_id": "s1",
            "modality": "text",
            "knowledge_type": "declarative",
        }
        row = _evaluate_query(kb, query, top_k=5)
        assert row["rank"] is None
        assert row["hit@1"] == 0
        assert row["hit@10"] == 0
        assert row["reciprocal_rank"] == 0.0
        assert row["ndcg@10"] == 0.0


# ---------------------------------------------------------------------------
# Tokeniser + BM25 sparse scoring
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_lowercases_and_splits_on_nonalnum(self):
        assert _tokenize("Critical View of Safety!") == [
            "critical",
            "view",
            "of",
            "safety",
        ]

    def test_keeps_alphanumeric_tokens(self):
        assert _tokenize("Grade II CVS3 with 50% confidence") == [
            "grade",
            "ii",
            "cvs3",
            "with",
            "50",
            "confidence",
        ]

    def test_no_stopword_filtering(self):
        # Explicit pin: the tokenizer does NOT drop stopwords; downstream
        # BM25 handles IDF weighting. Changing this would silently shift
        # ranking for every query.
        assert "of" in _tokenize("safety of the dissection")

    def test_empty_string_returns_empty_list(self):
        assert _tokenize("") == []
        assert _tokenize("!!! ---") == []


class TestSparseIndex:
    def test_empty_corpus_scores_empty(self):
        idx = _SparseIndex([])
        assert idx.score("anything").shape == (0,)

    def test_query_keyword_ranks_relevant_doc_first(self):
        corpus = [
            _tokenize("critical view of safety during cholecystectomy"),
            _tokenize("gastric bypass and bariatric outcomes"),
            _tokenize("laparoscopic appendectomy complications"),
        ]
        idx = _SparseIndex(corpus)
        scores = idx.score("critical view of safety")
        assert scores.argmax() == 0
        assert scores[0] > scores[1]
        assert scores[0] > scores[2]

    def test_query_with_no_overlap_scores_near_zero(self):
        corpus = [_tokenize("cholecystectomy biliary anatomy")]
        idx = _SparseIndex(corpus)
        scores = idx.score("unrelated cardiac surgery topic")
        # rank-bm25 can produce tiny non-zero from shared IDF denominators;
        # fallback is exact zero. Either way: no overlap means no signal.
        assert scores[0] <= 0.01

    def test_identical_docs_get_identical_scores(self):
        corpus = [
            _tokenize("severity grading tokyo guidelines cholecystitis"),
            _tokenize("severity grading tokyo guidelines cholecystitis"),
        ]
        idx = _SparseIndex(corpus)
        scores = idx.score("tokyo guidelines severity")
        assert scores[0] == pytest.approx(scores[1], abs=1e-6)

    def test_empty_query_tolerated(self):
        corpus = [_tokenize("a b c"), _tokenize("d e f")]
        idx = _SparseIndex(corpus)
        scores = idx.score("")
        assert scores.shape == (2,)


# ---------------------------------------------------------------------------
# _rescale and dense/sparse fusion arithmetic
# ---------------------------------------------------------------------------


class TestRescale:
    def test_empty_passthrough(self):
        out = _rescale(np.array([], dtype=np.float32))
        assert out.shape == (0,)

    def test_maps_to_zero_one(self):
        out = _rescale(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        assert out.min() == pytest.approx(0.0)
        assert out.max() == pytest.approx(1.0)
        assert out[1] == pytest.approx(0.5)

    def test_constant_positive_collapses_to_ones(self):
        # All-equal positive scores indicate "every candidate looked the same"
        # to this retriever -- preserve signal as 1.0 so it still contributes
        # via fusion weighting rather than being silently zeroed.
        out = _rescale(np.array([0.3, 0.3, 0.3], dtype=np.float32))
        assert np.allclose(out, 1.0)

    def test_all_zero_stays_zero(self):
        out = _rescale(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        assert np.allclose(out, 0.0)

    def test_preserves_order(self):
        raw = np.array([-0.2, 0.9, 0.1, 0.5], dtype=np.float32)
        out = _rescale(raw)
        assert np.argsort(out).tolist() == np.argsort(raw).tolist()


class TestFusion:
    @staticmethod
    def _fuse(dense, sparse, alpha: float) -> np.ndarray:
        return alpha * _rescale(np.asarray(dense, dtype=np.float32)) + (
            1.0 - alpha
        ) * _rescale(np.asarray(sparse, dtype=np.float32))

    def test_alpha_1_uses_dense_only(self):
        dense = [0.1, 0.9, 0.5]
        sparse = [5.0, 0.0, 0.0]  # would dominate if mixed
        fused = self._fuse(dense, sparse, alpha=1.0)
        assert fused.argmax() == 1

    def test_alpha_0_uses_sparse_only(self):
        dense = [0.9, 0.1, 0.5]
        sparse = [0.0, 5.0, 0.0]
        fused = self._fuse(dense, sparse, alpha=0.0)
        assert fused.argmax() == 1

    def test_alpha_07_balances_but_dense_dominates(self):
        # Dense strongly prefers idx 0, sparse weakly prefers idx 1.
        # At alpha=0.7, dense should carry the top slot.
        dense = [0.95, 0.10, 0.05]
        sparse = [0.00, 0.20, 0.10]
        fused = self._fuse(dense, sparse, alpha=0.7)
        assert fused.argmax() == 0

    def test_sparse_can_override_when_dense_is_flat(self):
        # Dense thinks everything is equally relevant; sparse has a clear
        # keyword hit. Sparse picks the winner.
        dense = [0.5, 0.5, 0.5]  # constant -> all ones post-rescale
        sparse = [0.0, 0.0, 4.0]
        fused = self._fuse(dense, sparse, alpha=0.7)
        assert fused.argmax() == 2


# ---------------------------------------------------------------------------
# Retrieval priors
# ---------------------------------------------------------------------------


class TestRetrievalPrior:
    def test_plain_payload_is_neutral(self):
        payload = {"section_heading": "Management of Acute Cholecystitis", "text": "Short text."}
        assert _retrieval_prior(payload) == pytest.approx(1.0)

    def test_recommendation_heading_is_boosted(self):
        payload = {"section_heading": "Recommendations", "text": "short"}
        assert _retrieval_prior(payload) > 1.0

    def test_abstract_heading_is_dampened(self):
        payload = {"section_heading": "Abstract", "text": "short"}
        assert _retrieval_prior(payload) < 1.0

    def test_very_long_text_is_dampened(self):
        payload = {"section_heading": "Findings", "text": "x" * 6000}
        assert _retrieval_prior(payload) < 1.0

    def test_reference_section_is_crushed(self):
        payload = {
            "section_heading": "References",
            "text": "1. Smith J. et al. J Surg 2020.",
        }
        # References section -> 0.05 multiplier
        assert _retrieval_prior(payload) <= 0.05 + 1e-6

    def test_minimum_floor_is_001(self):
        payload = {
            "section_heading": "References",
            "text": "x" * 6000,
        }
        # Multiple penalties stacked must not go below the 0.01 floor.
        assert _retrieval_prior(payload) >= 0.01


# ---------------------------------------------------------------------------
# Qdrant filter builder (logic only -- no Qdrant client in play)
# ---------------------------------------------------------------------------


class TestQdrantFilterBuilder:
    @staticmethod
    def _kb_shell() -> QdrantKnowledgeBase:
        """Construct a KB instance without invoking setup()/Qdrant."""
        kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
        return kb

    def test_empty_filters_returns_none(self):
        assert self._kb_shell()._build_qdrant_filter(None) is None
        assert self._kb_shell()._build_qdrant_filter({}) is None

    def test_single_source_type_uses_match_value(self):
        flt = self._kb_shell()._build_qdrant_filter({"source_type": "guideline"})
        assert flt is not None
        assert len(flt.must) == 1
        cond = flt.must[0]
        assert cond.key == "source_type"
        # MatchValue carries `.value`; MatchAny carries `.any`
        assert getattr(cond.match, "value", None) == "guideline"

    def test_pipe_separated_source_types_use_match_any(self):
        flt = self._kb_shell()._build_qdrant_filter(
            {"source_type": "guideline|textbook"}
        )
        cond = flt.must[0]
        assert sorted(getattr(cond.match, "any")) == ["guideline", "textbook"]

    def test_procedure_list_uses_match_any(self):
        flt = self._kb_shell()._build_qdrant_filter(
            {"procedure": ["cholecystectomy", "appendectomy"]}
        )
        cond = flt.must[0]
        assert cond.key == "procedure"
        assert sorted(getattr(cond.match, "any")) == [
            "appendectomy",
            "cholecystectomy",
        ]

    @pytest.mark.xfail(
        reason=(
            "Latent bug: _build_qdrant_filter passes str(value) into "
            "qmodels.Range(gte=...), but qdrant-client 1.x validates Range "
            "as numeric and rejects ISO date strings. The feature is "
            "effectively unreachable today; fix is out of #89 scope."
        ),
        strict=True,
    )
    def test_publication_date_range_maps_to_range_condition(self):
        flt = self._kb_shell()._build_qdrant_filter(
            {"publication_date_from": "2018-01-01"}
        )
        cond = flt.must[0]
        assert cond.key == "publication_date"
        assert cond.range.gte == "2018-01-01"

    def test_multiple_filters_are_all_AND_combined(self):
        flt = self._kb_shell()._build_qdrant_filter(
            {"source_type": "guideline", "procedure": "cholecystectomy"}
        )
        assert len(flt.must) == 2
        keys = {c.key for c in flt.must}
        assert keys == {"source_type", "procedure"}

    def test_unknown_filter_key_is_silently_ignored(self):
        # Keeps the caller side permissive; an unknown key shouldn't crash
        # retrieval -- it should just be dropped.
        flt = self._kb_shell()._build_qdrant_filter({"totally_made_up": "x"})
        assert flt is None


class TestSplitPipe:
    def test_none_returns_empty(self):
        assert _split_pipe(None) == []

    def test_single_string_becomes_singleton(self):
        assert _split_pipe("guideline") == ["guideline"]

    def test_pipe_splits(self):
        assert _split_pipe("a|b|c") == ["a", "b", "c"]

    def test_list_is_stringified(self):
        assert _split_pipe(["a", "b"]) == ["a", "b"]

    def test_whitespace_only_is_dropped(self):
        assert _split_pipe("   ") == []


# ---------------------------------------------------------------------------
# Qdrant dense candidate pooling
# ---------------------------------------------------------------------------


class TestQdrantDensePool:
    class _Hit:
        def __init__(self, uid: str, score: float):
            self.id = uid
            self.score = score
            self.payload = {"unit_id": uid, "text": uid}

    class _Response:
        def __init__(self, points: list[Any]):
            self.points = points

    class _Client:
        def __init__(self):
            self.calls: list[str] = []

        def query_points(self, *, using, **kwargs):  # noqa: ANN001
            self.calls.append(using)
            if using == VECTOR_TEXT:
                return TestQdrantDensePool._Response(
                    [TestQdrantDensePool._Hit("text_hit", 0.4)]
                )
            if using == VECTOR_IMAGE:
                return TestQdrantDensePool._Response(
                    [TestQdrantDensePool._Hit("image_hit", 0.9)]
                )
            raise AssertionError(using)

    class _Encoder:
        def encode_one(self, text: str) -> np.ndarray:
            return np.asarray([1.0, 0.0], dtype=np.float32)

    @staticmethod
    def _kb_shell(has_image_vector: bool) -> QdrantKnowledgeBase:
        kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
        kb._client = TestQdrantDensePool._Client()
        kb._encoder = TestQdrantDensePool._Encoder()
        kb.collection_name = "test"
        kb._has_image_vector = has_image_vector
        return kb

    def test_queries_text_and_image_vectors_when_available(self):
        kb = self._kb_shell(has_image_vector=True)

        ids, payloads, dense_scores = kb._dense_multi_query_pool(
            text_queries=["cvs diagram"],
            hyde_text="",
            qdrant_filter=None,
            prefetch_depth=10,
        )

        assert kb._client.calls == [VECTOR_TEXT, VECTOR_IMAGE]
        assert ids == ["text_hit", "image_hit"]
        assert payloads["image_hit"]["unit_id"] == "image_hit"
        assert dense_scores.tolist() == pytest.approx([0.4, 0.9])

    def test_skips_image_vector_when_collection_has_none(self):
        kb = self._kb_shell(has_image_vector=False)

        kb._dense_multi_query_pool(
            text_queries=["cvs"],
            hyde_text="",
            qdrant_filter=None,
            prefetch_depth=10,
        )

        assert kb._client.calls == [VECTOR_TEXT]


class TestQdrantRetrieveRankFusion:
    class _Hit:
        def __init__(self, uid: str, score: float, source_type: str = "guideline"):
            self.id = uid
            self.score = score
            self.payload = {
                "unit_id": uid,
                "source_type": source_type,
                "knowledge_type": "declarative",
                "granularity": "paragraph",
                "text": f"{uid} text",
                "summary": f"{uid} summary",
            }

    class _Response:
        def __init__(self, points: list[Any]):
            self.points = points

    class _Client:
        def __init__(self):
            self.calls: list[str] = []

        def query_points(self, *, using, **kwargs):  # noqa: ANN001
            self.calls.append(using)
            if using == VECTOR_TEXT:
                return TestQdrantRetrieveRankFusion._Response([])
            if using == VECTOR_IMAGE:
                return TestQdrantRetrieveRankFusion._Response(
                    [TestQdrantRetrieveRankFusion._Hit("table_image_hit", 0.95)]
                )
            raise AssertionError(using)

        def retrieve(self, **kwargs):  # noqa: ANN001
            return []

    class _Encoder:
        def encode_one(self, text: str) -> np.ndarray:
            return np.asarray([1.0, 0.0], dtype=np.float32)

    @staticmethod
    def _kb_shell() -> QdrantKnowledgeBase:
        kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
        kb._client = TestQdrantRetrieveRankFusion._Client()
        kb._encoder = TestQdrantRetrieveRankFusion._Encoder()
        kb.collection_name = "test"
        kb._has_image_vector = True
        kb._record_count = 1
        kb._prefetch_dense = 10
        kb._prefetch_bm25 = 10
        kb._rrf_k = 60
        kb._rerank_top_n = 30
        kb._retrieval_rerank_enabled = False
        return kb

    def test_source_filtered_retrieve_uses_image_ranking_when_text_misses(self):
        kb = self._kb_shell()

        def _empty_bm25(query: str, n: int) -> tuple[list[str], np.ndarray]:
            return [], np.zeros(0, dtype=np.float32)

        kb._bm25_topn = _empty_bm25  # type: ignore[method-assign]

        results = kb.search_top1_by_source(
            "table layout clue",
            source_type="guideline",
            return_level="full",
        )

        assert kb._client.calls == [VECTOR_TEXT, VECTOR_IMAGE]
        assert [unit.id for unit in results] == ["table_image_hit"]

    def test_rrf_fuses_text_image_and_bm25_rankings_by_unit_id(self):
        kb = self._kb_shell()
        kb._rrf_k = 60

        union = kb._ordered_union(
            ["shared_table", "text_only"],
            ["shared_table", "image_only"],
            ["bm25_only", "shared_table"],
        )
        scores = kb._rrf_scores(
            union,
            [
                ["shared_table", "text_only"],
                ["shared_table", "image_only"],
                ["bm25_only", "shared_table"],
            ],
        )

        by_uid = dict(zip(union, scores.tolist(), strict=True))
        assert union.count("shared_table") == 1
        assert by_uid["shared_table"] == pytest.approx(
            1 / 61 + 1 / 61 + 1 / 62
        )
        assert by_uid["shared_table"] > by_uid["text_only"]
        assert by_uid["shared_table"] > by_uid["image_only"]
        assert by_uid["shared_table"] > by_uid["bm25_only"]

    def test_dense_rankings_reraises_text_vector_failures(self):
        kb = self._kb_shell()

        class _FailingTextClient(self._Client):
            def query_points(self, *, using, **kwargs):  # noqa: ANN001
                if using == VECTOR_TEXT:
                    raise RuntimeError("text vector outage")
                return super().query_points(using=using, **kwargs)

        kb._client = _FailingTextClient()

        with pytest.raises(RuntimeError, match="text vector outage"):
            kb._dense_rankings("query", qdrant_filter=None, prefetch_depth=10)

    def test_dense_rankings_skips_hits_missing_unit_id(self):
        kb = self._kb_shell()

        class _MissingUnitIdHit:
            id = "hashed-point-id"
            score = 0.99
            payload = {
                "source_type": "guideline",
                "knowledge_type": "declarative",
                "granularity": "paragraph",
                "text": "payload without unit_id",
            }

        class _MalformedPayloadClient(self._Client):
            def query_points(self, *, using, **kwargs):  # noqa: ANN001
                self.calls.append(using)
                if using == VECTOR_TEXT:
                    return TestQdrantRetrieveRankFusion._Response(
                        [
                            _MissingUnitIdHit(),
                            TestQdrantRetrieveRankFusion._Hit("valid_text_hit", 0.8),
                        ]
                    )
                if using == VECTOR_IMAGE:
                    return TestQdrantRetrieveRankFusion._Response([])
                raise AssertionError(using)

        kb._client = _MalformedPayloadClient()

        rankings, payloads, point_ids = kb._dense_rankings(
            "query",
            qdrant_filter=None,
            prefetch_depth=10,
        )

        assert rankings[VECTOR_TEXT] == ["valid_text_hit"]
        assert "hashed-point-id" not in payloads
        assert point_ids == {"valid_text_hit": "valid_text_hit"}


# ---------------------------------------------------------------------------
# Point-id hashing and payload coercion
# ---------------------------------------------------------------------------


class TestQdrantPointId:
    def test_deterministic(self):
        assert _qdrant_point_id("abc") == _qdrant_point_id("abc")

    def test_distinct_ids_distinct_hashes(self):
        assert _qdrant_point_id("a") != _qdrant_point_id("b")

    def test_fits_in_int64(self):
        value = _qdrant_point_id("wses_guidelines__WSES-Antibiotics-2020__ch0025")
        assert 0 <= value < (1 << 63)


class TestPayloadToUnit:
    @staticmethod
    def _kb_shell() -> QdrantKnowledgeBase:
        return QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)

    def test_prefers_payload_unit_id_over_point_key(self):
        kb = self._kb_shell()
        payload = {
            "unit_id": "original_str_id",
            "text": "body",
            "source_type": "guideline",
            "knowledge_type": "declarative",
            "granularity": "paragraph",
        }
        unit = kb._payload_to_unit("12345", payload, return_level="full")
        assert unit.id == "original_str_id"

    def test_summary_level_strips_content(self):
        kb = self._kb_shell()
        payload = {
            "unit_id": "u1",
            "text": "some body text",
            "source_type": "guideline",
            "knowledge_type": "declarative",
            "granularity": "paragraph",
        }
        unit = kb._payload_to_unit("u1", payload, return_level="summary")
        assert unit.content is None

    def test_full_level_prepends_breadcrumb(self):
        kb = self._kb_shell()
        payload = {
            "unit_id": "u1",
            "text": "CVS is achieved when three criteria are met.",
            "breadcrumb": ["SAGES Guidelines", "Safe Cholecystectomy"],
            "source_type": "guideline",
            "knowledge_type": "declarative",
            "granularity": "paragraph",
        }
        unit = kb._payload_to_unit("u1", payload, return_level="full")
        assert unit.content is not None
        raw = unit.content.raw  # type: ignore[attr-defined]
        assert raw.startswith("SAGES Guidelines > Safe Cholecystectomy")
        assert "CVS is achieved" in raw

    def test_unknown_enum_values_coerce_to_defaults(self):
        kb = self._kb_shell()
        payload = {
            "unit_id": "u1",
            "text": "t",
            "source_type": "nonsense",
            "knowledge_type": "also_bogus",
            "granularity": "???",
        }
        unit = kb._payload_to_unit("u1", payload, return_level="full")
        assert unit.source_type == SourceType.GUIDELINE
        assert unit.knowledge_type == KnowledgeType.DECLARATIVE
        assert unit.granularity == Granularity.PARAGRAPH


# ---------------------------------------------------------------------------
# Behavioural tests on a fake in-memory KB
# ---------------------------------------------------------------------------


def _fake_unit(
    *,
    uid: str,
    summary: str,
    keywords: list[str],
    dense_vec: np.ndarray | None = None,
    procedure: list[str] | None = None,
    source_type: SourceType = SourceType.GUIDELINE,
) -> KnowledgeUnit:
    """Construct a KnowledgeUnit with an explicit dense vector so we can
    pin retrieval behaviour without relying on the on-disk MedCPT model."""
    emb: dict[str, np.ndarray] = {}
    if dense_vec is not None:
        v = dense_vec.astype(np.float32)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        emb[VECTOR_TEXT] = v
    return KnowledgeUnit(
        id=uid,
        source_type=source_type,
        modality=Modality.TEXT,
        knowledge_type=KnowledgeType.DECLARATIVE,
        procedure=procedure or ["cholecystectomy"],
        phase=[],
        granularity=Granularity.PARAGRAPH,
        parent_id=None,
        summary=summary,
        content=TextContent(raw=summary, html=""),
        keywords=keywords,
        embedding=emb or {VECTOR_TEXT: np.zeros(_DENSE_DIM, dtype=np.float32)},
    )


def _one_hot(dim_index: int, scale: float = 1.0, dim: int = _DENSE_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[dim_index] = scale
    return v


class TestBehaviouralFakeKB:
    """End-to-end retrieval over a fake corpus with controlled vectors.

    These tests exercise the full hybrid retrieval pipeline (dense matmul +
    BM25 sparse + fusion + metadata filter) without requiring Qdrant or the
    on-disk MedCPT model. We seed each unit with a one-hot dense vector and
    let the in-memory ``KnowledgeBase`` handle everything else.
    """

    def test_keyword_query_retrieves_keyword_chunk(self):
        # No explicit dense_vec: let the in-memory KB embed via its own
        # encoder so dense and sparse agree on "CVS" being the right hit.
        units = [
            _fake_unit(
                uid="u_cvs",
                summary="Critical view of safety is the anatomic standard.",
                keywords=["critical", "view", "safety", "cvs"],
            ),
            _fake_unit(
                uid="u_bypass",
                summary="Gastric bypass complications.",
                keywords=["bypass", "bariatric"],
            ),
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.3})
        results = kb.search("critical view of safety", top_k=2)
        assert results[0].id == "u_cvs"

    def test_exact_synonym_from_keywords_still_wins(self):
        # CVS appears in the keywords of the CVS unit but not in its summary.
        # BM25 still picks it up because keywords are tokenised into the
        # sparse index (see KnowledgeBase.reindex).
        units = [
            _fake_unit(
                uid="u_cvs",
                summary="Three criteria must be met during dissection.",
                keywords=["cvs", "critical", "view", "safety"],
                dense_vec=_one_hot(0, scale=1.0),
            ),
            _fake_unit(
                uid="u_other",
                summary="Unrelated cardiac content.",
                keywords=["cardiac"],
                dense_vec=_one_hot(1, scale=1.0),
            ),
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.3})  # bias to sparse
        results = kb.search("CVS criteria", top_k=2)
        assert results[0].id == "u_cvs"

    def test_metadata_filter_excludes_wrong_source_type(self):
        units = [
            _fake_unit(
                uid="u_guide",
                summary="CVS landmarks.",
                keywords=["cvs"],
                source_type=SourceType.GUIDELINE,
            ),
            _fake_unit(
                uid="u_book",
                summary="CVS landmarks.",
                keywords=["cvs"],
                source_type=SourceType.TEXTBOOK,
            ),
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.5})
        results = kb.search(
            "cvs", filters={"source_type": SourceType.TEXTBOOK}, top_k=5
        )
        assert results
        assert all(u.source_type == SourceType.TEXTBOOK for u in results)

    def test_procedure_filter_narrows_to_matching_procedure(self):
        units = [
            _fake_unit(
                uid="u_chol",
                summary="Biliary dissection",
                keywords=["biliary"],
                procedure=["cholecystectomy"],
            ),
            _fake_unit(
                uid="u_appy",
                summary="Appendiceal base",
                keywords=["appendiceal"],
                procedure=["appendectomy"],
            ),
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.5})
        results = kb.search("dissection", filters={"procedure": "cholecystectomy"}, top_k=5)
        assert [u.id for u in results] == ["u_chol"]

    def test_empty_top_k_returns_empty(self):
        units = [_fake_unit(uid="u", summary="x", keywords=["x"])]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.5})
        assert kb.search("x", top_k=0) == []

    def test_no_matching_filter_returns_empty(self):
        units = [_fake_unit(uid="u1", summary="x", keywords=["x"])]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.5})
        assert kb.search("x", filters={"procedure": "no-such-procedure"}, top_k=5) == []

    def test_results_carry_relevance_score(self):
        units = [
            _fake_unit(uid=f"u{i}", summary=f"topic {i}", keywords=[f"kw{i}"])
            for i in range(3)
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.5})
        results = kb.search("topic", top_k=3)
        assert all(hasattr(u, "relevance_score") for u in results)
        # Scores should be sorted descending by construction.
        scores = [getattr(u, "relevance_score") for u in results]
        assert scores == sorted(scores, reverse=True)

    def test_sentence_like_query_still_ranks_keyword_doc_above_noise(self):
        units = [
            _fake_unit(
                uid="u_tokyo",
                summary=(
                    "Tokyo Guidelines TG18 severity grading for acute "
                    "cholecystitis relies on organ dysfunction criteria."
                ),
                keywords=["tokyo", "guidelines", "tg18", "severity", "grading"],
            ),
            _fake_unit(
                uid="u_noise",
                summary="Discussion of postoperative nausea management.",
                keywords=["postoperative", "nausea"],
            ),
            _fake_unit(
                uid="u_related",
                summary="Cholecystitis prevalence in elderly patients.",
                keywords=["cholecystitis", "elderly"],
            ),
        ]
        kb = KnowledgeBase(config={"units": units, "alpha": 0.3})
        results = kb.search(
            "What are the Tokyo Guidelines severity criteria for acute cholecystitis?",
            top_k=3,
        )
        assert results[0].id == "u_tokyo"
        # The off-topic doc should never be rank 1.
        assert results[0].id != "u_noise"
