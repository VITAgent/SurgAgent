"""The lexical (BM25) pass of retrieve() must rank only the selected source.

Regression test: BM25 used to take the top-N over the whole corpus and drop
other sources afterwards, so a small source (case records, guidelines) could
lose every lexical candidate to a large one.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase, _qdrant_point_id  # noqa: E402
from surgagent.knowledge_base.surgknow import _SparseIndex  # noqa: E402

QUERY = "grasper gallbladder"


def _corpus() -> tuple[dict[str, list[str]], dict[str, dict]]:
    """A large textbook source that dominates BM25 and a small case source."""
    tokens: dict[str, list[str]] = {}
    payloads: dict[str, dict] = {}

    def add(uid: str, source_type: str, toks: list[str]) -> None:
        tokens[uid] = toks
        payloads[uid] = {"unit_id": uid, "source_type": source_type, "text": " ".join(toks)}

    for i in range(30):  # strong lexical matches in the big source
        add(f"textbook_strong_{i:02d}", "textbook", ["grasper"] * 3 + ["gallbladder"] * 3)
    for i in range(200):  # unrelated textbook filler keeps the query terms rare
        add(f"textbook_filler_{i:03d}", "textbook", ["anatomy", "liver", "segment", f"t{i}"])
    add("case_hit", "case_record", ["grasper", "gallbladder", "clip", "cystic", "duct", "artery"])
    add("case_partial", "case_record", ["grasper", "calot", "triangle", "dissection", "hook", "phase"])
    add("case_miss", "case_record", ["irrigation", "suction", "port", "trocar", "camera", "lens"])
    return tokens, payloads


class _Client:
    """Minimal Qdrant stand-in: payload-filtered scroll, point lookup, no dense hits."""

    def __init__(self, payloads: dict[str, dict], page_size: int = 10_000):
        self.payloads = payloads
        self.page_size = page_size
        self.scroll_calls: list[str] = []

    def scroll(self, *, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):  # noqa: ANN001
        source = scroll_filter.must[0].match.value
        self.scroll_calls.append(source)
        uids = sorted(u for u, p in self.payloads.items() if p["source_type"] == source)
        start = offset or 0
        page = uids[start : start + self.page_size]
        next_offset = start + self.page_size if start + self.page_size < len(uids) else None
        points = [SimpleNamespace(id=_qdrant_point_id(u), payload={"unit_id": u}) for u in page]
        return points, next_offset

    def retrieve(self, *, collection_name, ids, with_payload):  # noqa: ANN001
        by_point = {_qdrant_point_id(u): u for u in self.payloads}
        return [
            SimpleNamespace(id=pid, payload=self.payloads[by_point[pid]])
            for pid in ids
            if pid in by_point
        ]

    def query_points(self, **kwargs):  # noqa: ANN003
        return SimpleNamespace(points=[])


class _Encoder:
    def encode_one(self, text: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


def _kb(page_size: int = 10_000) -> QdrantKnowledgeBase:
    tokens, payloads = _corpus()
    order = list(tokens)
    kb = QdrantKnowledgeBase.__new__(QdrantKnowledgeBase)
    kb._client = _Client(payloads, page_size=page_size)
    kb._encoder = _Encoder()
    kb.collection_name = "test"
    kb._has_image_vector = False
    kb._record_count = len(order)
    kb._tokens_by_id = tokens
    kb._bm25_order = order
    kb._bm25_index_by_id = {uid: i for i, uid in enumerate(order)}
    kb._sparse_index = _SparseIndex([tokens[uid] for uid in order])
    kb._bm25_rows_by_source = {}
    kb._prefetch_dense = 10
    kb._prefetch_bm25 = 10
    kb._rrf_k = 60
    kb._rerank_top_n = 30
    kb._retrieval_rerank_enabled = False
    return kb


def test_scenario_small_source_is_absent_from_global_top_n():
    """Sanity check: a global top-10 holds no case record, so post-filtering lost them."""
    kb = _kb()
    full = kb._sparse_index.score(QUERY)
    global_top = [kb._bm25_order[i] for i in np.argsort(-full, kind="stable")[:10]]
    assert not any(uid.startswith("case_") for uid in global_top)


def test_bm25_ranks_only_the_selected_source():
    kb = _kb()

    case_ids, case_scores = kb._bm25_topn(QUERY, 10, source_type="case_record")
    textbook_ids, _ = kb._bm25_topn(QUERY, 10, source_type="textbook")

    assert case_ids == ["case_hit", "case_partial"]  # no-match chunk is not ranked
    assert case_scores[0] >= case_scores[1] > 0
    assert textbook_ids and all(uid.startswith("textbook_") for uid in textbook_ids)


def test_retrieve_returns_lexical_hit_from_small_source():
    kb = _kb()

    units = kb.search_top1_by_source(QUERY, source_type="case_record", return_level="full")

    assert [unit.id for unit in units] == ["case_hit"]


def test_source_membership_is_cached_and_paged():
    kb = _kb(page_size=2)

    first, _ = kb._bm25_topn(QUERY, 10, source_type="case_record")
    second, _ = kb._bm25_topn(QUERY, 10, source_type="case_record")

    assert first == second == ["case_hit", "case_partial"]
    # 3 case records with page_size=2 -> two scroll pages, fetched only once.
    assert kb._client.scroll_calls == ["case_record", "case_record"]
