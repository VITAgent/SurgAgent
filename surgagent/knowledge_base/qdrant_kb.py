"""Qdrant-backed knowledge base with hybrid dense + sparse retrieval.

Replaces the former ChromaKnowledgeBase per #86. The collection uses Qdrant
named vector spaces (``text`` and optionally ``image`` for Jina-v4 visual
table/figure embeddings). BM25 sparse scoring remains local (rank-bm25 over a
tokenised sidecar); fusion and retrieval priors run in Python.

The ``retrieve()`` surface is the #88 interface contract -- the agent sees
the same signature regardless of which vector DB sits behind it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from surgagent.knowledge_base.base import BaseKnowledgeBase
from surgagent.knowledge_base.ingest.purge import (
    is_affiliation_like,
    is_low_value_heading,
    is_name_list_like,
    is_reference_like,
)
from surgagent.knowledge_base.surgknow import (
    _DenseEncoder,
    _SparseIndex,
    _rescale,
    Granularity,
    KnowledgeType,
    KnowledgeUnit,
    Modality,
    SourceType,
    TextContent,
    VECTOR_IMAGE,
    VECTOR_TEXT,
)

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "surgagent_kb_v2"
DEFAULT_EMBED_DIM = 768
# Default text-embedding model (registry key in configs/kb/embedding_models.yaml).
# Selected via the #83 ablation: jina-v4 led recall@5/@10 and is the only
# multimodal candidate, keeping a single encoder for text + table/figure images.
DEFAULT_EMBED_MODEL_KEY = "jina-v4"
# Candidate depth retrieved from Qdrant before BM25 fusion and priors.
_PREFETCH_DEPTH = 200
# Multiplier on ``top_k`` for the rerank prefetch depth — at top_k=10 this
# gives a 100-candidate window to the reranker, matching the #105 latency
# budget (cross-encoder rerank stays under ~200 ms on GPU at this depth).
_RERANK_PREFETCH_MULTIPLIER = 10
# Default blending weight for ``alpha_rerank=None``: pure cross-encoder
# scores. When the user supplies a float in [0, 1] we blend
# ``alpha_rerank * rerank_norm + (1 - alpha_rerank) * hybrid_norm``.
_DEFAULT_ALPHA_RERANK = None

# Modality buckets for ``search_diversified()``. The pipeline returns at
# most one chunk from each side (best video + best text) so the agent
# always sees both modalities when both have a relevant hit. Locked to
# code (not config) — these are an identity feature of the diversified
# pipeline, not a tunable knob.
VIDEO_SOURCES = frozenset({"tutorial_video"})
TEXT_SOURCES = frozenset({"textbook", "guideline", "case_record"})

# Default ``retrieval:`` block — knobs for the RRF + rerank + diversify
# pipeline. Each retrieve-enabled condition YAML lists these explicitly
# under ``retrieval:`` for visibility, but if any field is omitted the
# value below is used. See ``docs/retrieve_pipeline.md`` for rationale.
DEFAULT_RETRIEVAL: dict[str, Any] = {
    "rerank_enabled":   True,
    "rerank_model_key": "jina-reranker-v2",   # registry key (configs/kb/reranker_models.yaml)
    "prefetch_dense":   100,
    "prefetch_bm25":    100,
    "rrf_k":            60,
    "rerank_top_n":     30,
    "rerank_floor":     0.3,
}


@dataclass
class RetrievalResult:
    unit_id: str
    text: str
    summary: str
    score: float
    source_type: str
    publication_date: str | None
    procedure: list[str]
    phase: list[str]
    knowledge_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_pipe(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, str):
        if "|" in value:
            return [part for part in value.split("|") if part]
        if value.strip():
            return [value]
    return []


def _coerce_source_type(value: Any) -> SourceType:
    raw = str(value or "guideline")
    try:
        return SourceType(raw)
    except ValueError:
        return SourceType.GUIDELINE


def _coerce_knowledge_type(value: Any) -> KnowledgeType:
    raw = str(value or "declarative")
    try:
        return KnowledgeType(raw)
    except ValueError:
        return KnowledgeType.DECLARATIVE


def _coerce_granularity(value: Any) -> Granularity:
    raw = str(value or "paragraph")
    try:
        return Granularity(raw)
    except ValueError:
        return Granularity.PARAGRAPH


def _retrieval_prior(payload: dict[str, Any]) -> float:
    heading = str(payload.get("section_heading") or "").strip().lower()
    text_len = len(str(payload.get("text") or ""))

    weight = 1.0
    if (
        is_reference_like(payload)
        or is_affiliation_like(payload)
        or is_name_list_like(payload)
        or is_low_value_heading(heading)
    ):
        weight *= 0.05
    if any(marker in heading for marker in ("recommendation", "executive summary")):
        weight *= 1.1
    elif any(marker in heading for marker in ("abstract", "methods", "literature screening")):
        weight *= 0.8

    if text_len >= 5000:
        weight *= 0.75
    elif text_len >= 3500:
        weight *= 0.85

    return max(weight, 0.01)


def _qdrant_point_id(unit_id: str) -> int:
    """Mirror of :func:`ingest.index._qdrant_point_id`; string id -> 63-bit int."""
    digest = hashlib.sha1(str(unit_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _uniform_subsample(items: list[Any], n: int) -> list[Any]:
    """Pick ``n`` uniformly-spaced elements from ``items`` (preserving order).

    Returns exactly ``min(n, len(items))`` items for positive ``n``. If
    ``n <= 0`` or ``items`` is empty, returns an empty list. Used by
    :meth:`QdrantKnowledgeBase.retrieve` to clip multi-frame chunks
    (tutorial_video) to the agent's ``video_frames`` budget.
    """
    if n <= 0 or not items:
        return []
    total = len(items)
    if total <= n:
        return list(items)
    if n == 1:
        return [items[0]]
    indices = [(i * (total - 1)) // (n - 1) for i in range(n)]
    return [items[i] for i in indices]


def _default_index_root() -> Path:
    here = Path(__file__).resolve().parent / "data"
    return here / "derived" / "kb_v2" / "output" / "index"


# Maximum characters fed to the reranker per chunk. Bge / jina-reranker
# truncate at ~1024 tokens internally; we cap on character length here
# so the network payload stays small in the remote-server case.
_RERANK_DOC_CHAR_LIMIT = 4000


def _doc_text_for_rerank(payload: dict[str, Any]) -> str:
    """Pick the best representation of a chunk for cross-encoder scoring.

    Cross-encoders look at raw text; tables / figures need their textual
    surrogate (markdown / caption / breadcrumb context) so the score is
    grounded. Order of preference:
      1. ``text`` (chunked body text)
      2. ``table_markdown`` for table chunks
      3. ``caption`` / ``table_caption``
      4. ``summary`` (rare fallback)
    Always prepends the ``section_heading`` when present so the
    encoder can see the chunk's contextual scope.
    """
    text = (payload.get("text") or "").strip()
    if not text:
        text = (payload.get("table_markdown") or "").strip()
    if not text:
        text = (
            (payload.get("caption") or payload.get("table_caption") or "").strip()
        )
    if not text:
        text = (payload.get("summary") or "").strip()
    heading = (payload.get("section_heading") or "").strip()
    if heading and heading.lower() not in text.lower()[:200]:
        text = f"{heading}\n\n{text}"
    if len(text) > _RERANK_DOC_CHAR_LIMIT:
        text = text[:_RERANK_DOC_CHAR_LIMIT]
    return text


class _RegistryQueryAdapter:
    """Adapt a registry-backed embedder to the ``_DenseEncoder`` call surface.

    ``QdrantKnowledgeBase`` calls ``encode_one(text)`` on the dense encoder.
    Registry embedders expose ``encode_batch(list[str])``; this thin wrapper
    forwards between the two while exposing ``.dim`` for shape checks.
    """

    def __init__(self, embedder) -> None:
        self._embedder = embedder
        self.dim = int(embedder.dim)
        self.model_name = embedder.spec.model_for(embedder.side)

    def encode_one(self, text: str) -> np.ndarray:
        return self._embedder.encode_batch([text])[0]

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self._embedder.encode_batch(list(texts))


class QdrantKnowledgeBase(BaseKnowledgeBase):
    """Qdrant-backed KB with hybrid dense (Qdrant) + sparse (local BM25) retrieval.

    Config keys (all optional):
        url:                Qdrant server URL (e.g. ``http://localhost:6333``).
        path:               Local on-disk Qdrant path (embedded mode). If neither
                            ``url`` nor ``path`` is given, ``path`` defaults to
                            ``<index_path>/qdrant``.
        collection_name:    Qdrant collection (default ``surgagent_kb``).
        index_path:         Directory containing ``bm25_tokens.json`` and the
                            optional embedded Qdrant storage.
        alpha:              Dense/sparse fusion weight in ``[0, 1]``
                            (default 0.7; 1.0 = dense only, 0.0 = BM25 only).
        embed_model_key:    Registry key from
                            ``configs/kb/embedding_models.yaml`` (preferred;
                            guarantees encoder parity with the indexed corpus).
        embed_model:        Legacy: HuggingFace id used as a
                            ``sentence-transformers`` fallback when
                            ``embed_model_key`` is not provided.
        embed_model_config: Optional custom path to the registry YAML.
        remote_endpoint:    Hosted embed-server URL; if set, the query-side
                            encoder forwards batches there instead of loading
                            the model locally (see ``scripts/embed_server.py``).
        remote_api_key:     Bearer token for ``remote_endpoint``.
        rerank_model_key:   Registry key from
                            ``configs/kb/reranker_models.yaml``. When set,
                            ``search()`` runs the cross-encoder over the
                            top-``rerank_prefetch_top_k`` hybrid candidates
                            and reorders by reranker score before returning
                            ``top_k``. Set to ``None`` (default) to disable.
        rerank_remote_endpoint: Hosted reranker endpoint URL (``/rerank`` on
                            ``scripts/embed_server.py``). When set the
                            reranker forwards (query, doc) pairs to the
                            server instead of loading the model locally.
        rerank_remote_api_key: Bearer token for ``rerank_remote_endpoint``.
        rerank_model_config: Optional custom path to the reranker registry
                            YAML.
        rerank_prefetch_top_k: Candidate depth fed to the reranker.
                            Defaults to ``top_k * 10``, capped at the
                            hybrid stage's prefetch depth (``200``).
        alpha_rerank:       Score-blending weight in ``[0, 1]`` or ``None``.
                            ``None`` (default) returns reranker-only order.
                            A float blends min-max-rescaled scores as
                            ``alpha * rerank + (1 - alpha) * hybrid``;
                            useful when the reranker score is noisier than
                            the hybrid baseline (e.g. cheap baseline reranker).
        query_rewriter_kind: One of ``None`` (default, off) / ``"rule_based"``
                            / ``"llm"`` / ``"hybrid"``. Enables the #90
                            query-rewriting layer: paraphrases of the
                            agent's query are used to retrieve additional
                            dense candidates which are merged into the
                            same hybrid + rerank pipeline.
        hyde_enabled:       Bool toggle for the #90 HyDE layer. When
                            true, the system asks an LLM to draft a
                            hypothetical answer chunk; the chunk is
                            dense-encoded and contributes its own
                            dense candidate pool to the merge.
        query_transform_config_path: Optional override path for the
                            query-transform yaml.
        query_transform_overrides: Optional dict of overrides applied
                            on top of the yaml.
    """

    def setup(self) -> None:
        self.alpha = float(self.config.get("alpha", 0.7))
        self.embed_model_key: str | None = self.config.get(
            "embed_model_key", DEFAULT_EMBED_MODEL_KEY
        )
        self.embed_model_config: str | None = self.config.get("embed_model_config")
        self.remote_endpoint: str | None = self.config.get("remote_endpoint")
        self.remote_api_key: str | None = self.config.get("remote_api_key")
        self.embed_model = str(
            self.config.get("embed_model", "ncbi/MedCPT-Query-Encoder")
        )
        self.collection_name = str(
            self.config.get("collection_name", DEFAULT_COLLECTION)
        )
        self.index_path = Path(self.config.get("index_path", _default_index_root()))
        # Connection: prefer the URL set in config; fall back to the
        # ``QDRANT_URL`` env var (set by run_qdrant_server.sh on agent
        # nodes); last fallback is embedded local mode at ``index_path``.
        # Embedded mode locks the storage folder so only one process can
        # use it; URL mode lets multiple agents share a single server.
        self.url: str | None = self.config.get("url") or os.environ.get("QDRANT_URL")
        self.path: str | None = self.config.get("path")
        if self.url is None and self.path is None:
            self.path = str(self.index_path / "qdrant")

        # Diversified-retrieve pipeline knobs (RRF + jina rerank +
        # video/text diversification). Read from ``config["retrieval"]``
        # if provided (each retrieve-enabled condition YAML has this
        # block); fall back to ``DEFAULT_RETRIEVAL`` for any missing
        # field. ``rerank_model_key`` here overrides the top-level
        # ``rerank_model_key`` if specified, keeping the retrieval block
        # self-contained.
        retrieval = {**DEFAULT_RETRIEVAL, **(self.config.get("retrieval") or {})}
        self._retrieval_rerank_enabled = bool(retrieval["rerank_enabled"])
        self._prefetch_dense = int(retrieval["prefetch_dense"])
        self._prefetch_bm25 = int(retrieval["prefetch_bm25"])
        self._rrf_k = int(retrieval["rrf_k"])
        self._rerank_top_n = int(retrieval["rerank_top_n"])
        self._rerank_floor = float(retrieval["rerank_floor"])

        # Reranker config (lazy-loaded — model only built on first use).
        self.rerank_model_key: str | None = (
            retrieval.get("rerank_model_key")
            or self.config.get("rerank_model_key")
        )
        self.rerank_remote_endpoint: str | None = self.config.get(
            "rerank_remote_endpoint"
        )
        self.rerank_remote_api_key: str | None = self.config.get(
            "rerank_remote_api_key"
        )
        self.rerank_model_config: str | None = self.config.get("rerank_model_config")
        self.rerank_prefetch_top_k: int | None = (
            int(self.config["rerank_prefetch_top_k"])
            if self.config.get("rerank_prefetch_top_k") is not None
            else None
        )
        self.alpha_rerank: float | None = (
            float(self.config["alpha_rerank"])
            if self.config.get("alpha_rerank") is not None
            else _DEFAULT_ALPHA_RERANK
        )
        if self.alpha_rerank is not None and not 0.0 <= self.alpha_rerank <= 1.0:
            raise ValueError(
                f"alpha_rerank must be in [0, 1] or None, got {self.alpha_rerank!r}"
            )
        self._reranker = None  # built on first reranking call

        # Query-transform config (lazy-loaded — rewriter / HyDE only built
        # on first call, so callers with the toggle off see zero cost).
        self.query_rewriter_kind: str | None = self.config.get("query_rewriter_kind")
        self.hyde_enabled: bool = bool(self.config.get("hyde_enabled", False))
        self.query_transform_config_path: str | None = self.config.get(
            "query_transform_config_path"
        )
        self.query_transform_overrides: dict[str, Any] = (
            dict(self.config.get("query_transform_overrides") or {})
        )
        self._query_rewriter = None  # built on first rewrite
        self._hyde_generator = None  # built on first HyDE call
        self._query_transform_config_cache: dict[str, Any] | None = None

        self._client = self._connect()
        self._has_image_vector = self._collection_has_vector(VECTOR_IMAGE)
        self._sparse_index, self._tokens_by_id = self._load_bm25_sidecar()
        self._encoder = self._build_encoder()
        self._record_count = self._count_records()

    def _query_transform_config(self) -> dict[str, Any]:
        """Cached merge of yaml + ``query_transform_overrides``.

        Soft-fails on a malformed yaml: if any section is not a mapping
        (e.g. ``defaults: 42`` accidentally set as a scalar), we log a
        warning and treat that section as empty so retrieval still
        works with the rewriter / HyDE turned on.
        """
        if self._query_transform_config_cache is not None:
            return self._query_transform_config_cache
        from surgagent.knowledge_base.query_transform import (  # noqa: PLC0415
            load_query_transform_config,
        )

        try:
            base = load_query_transform_config(self.query_transform_config_path)
        except FileNotFoundError:
            base = {}
        if not isinstance(base, dict):
            logger.warning(
                "Query transform config root is not a mapping (%s); "
                "ignoring file and falling back to empty config.",
                type(base).__name__,
            )
            base = {}
        merged: dict[str, Any] = {}
        for section in ("defaults", "llm", "rule_based"):
            raw_section = base.get(section)
            if raw_section is None:
                section_cfg: dict[str, Any] = {}
            elif isinstance(raw_section, dict):
                section_cfg = dict(raw_section)
            else:
                logger.warning(
                    "Query transform yaml section %r is not a mapping (got %s); "
                    "treating as empty.",
                    section, type(raw_section).__name__,
                )
                section_cfg = {}
            override = self.query_transform_overrides.get(section)
            if isinstance(override, dict):
                section_cfg.update(override)
            elif override is not None:
                logger.warning(
                    "query_transform_overrides[%r] is not a mapping (got %s); "
                    "ignoring.", section, type(override).__name__,
                )
            merged[section] = section_cfg
        self._query_transform_config_cache = merged
        return merged

    def _build_query_rewriter(self):
        """Lazy-load the configured query rewriter, or return ``None``.

        Honours ``query_rewriter_kind``; when unset (default) returns
        ``None`` and the rewriting path is skipped entirely.
        """
        if self.query_rewriter_kind is None:
            return None
        if self._query_rewriter is not None:
            return self._query_rewriter
        from surgagent.knowledge_base.query_transform import (  # noqa: PLC0415
            create_query_rewriter,
        )

        try:
            self._query_rewriter = create_query_rewriter(
                self.query_rewriter_kind,
                config=self._query_transform_config(),
            )
        except Exception as exc:  # noqa: BLE001 -- soft-fail, retrieval still works
            logger.warning(
                "Failed to build query rewriter %r (%s); rewriting disabled.",
                self.query_rewriter_kind, exc,
            )
            self._query_rewriter = None
        return self._query_rewriter

    def _build_hyde_generator(self):
        """Lazy-load the HyDE generator when ``hyde_enabled`` is true."""
        if not self.hyde_enabled:
            return None
        if self._hyde_generator is not None:
            return self._hyde_generator
        from surgagent.knowledge_base.query_transform import (  # noqa: PLC0415
            create_hyde_generator,
        )

        try:
            self._hyde_generator = create_hyde_generator(
                True, config=self._query_transform_config(),
            )
        except Exception as exc:  # noqa: BLE001 -- soft-fail
            logger.warning(
                "Failed to build HyDE generator (%s); HyDE disabled.", exc,
            )
            self._hyde_generator = None
        return self._hyde_generator

    def _expand_text_queries(self, query: str) -> list[str]:
        """Return ``[query, *paraphrases]`` (deduplicated, original first)."""
        if not query:
            return []
        out = [query]
        rewriter = self._build_query_rewriter()
        if rewriter is None:
            return out
        try:
            paraphrases = rewriter.rewrite(query)
        except Exception as exc:  # noqa: BLE001 -- soft-fail to original query
            logger.warning("Query rewriter failed (%s); using raw query.", exc)
            return out
        seen = {query.lower()}
        for p in paraphrases:
            key = p.lower()
            if key in seen or not p.strip():
                continue
            seen.add(key)
            out.append(p)
        return out

    def _hyde_text(self, query: str) -> str:
        """Return the hypothetical chunk for ``query`` or empty string."""
        gen = self._build_hyde_generator()
        if gen is None:
            return ""
        try:
            return gen.generate(query)
        except Exception as exc:  # noqa: BLE001 -- soft-fail
            logger.warning("HyDE generation failed (%s); skipping.", exc)
            return ""

    def _build_reranker(self):
        """Lazy-load the configured cross-encoder reranker.

        Returns ``None`` when ``rerank_model_key`` is unset. Cached on the
        instance so repeated calls reuse the loaded model.
        """
        if self.rerank_model_key is None:
            return None
        if self._reranker is not None:
            return self._reranker
        from surgagent.knowledge_base.rerank import (  # noqa: PLC0415
            create_reranker,
            load_reranker_registry,
        )

        registry = load_reranker_registry(self.rerank_model_config)
        if self.rerank_model_key not in registry:
            raise ValueError(
                f"Unknown rerank_model_key {self.rerank_model_key!r}. "
                f"Available: {sorted(registry)}"
            )
        spec = registry[self.rerank_model_key]
        self._reranker = create_reranker(
            spec,
            remote_endpoint=self.rerank_remote_endpoint,
            remote_api_key=self.rerank_remote_api_key,
        )
        return self._reranker

    def _build_encoder(self):
        """Load the query-side encoder, preferring the registry when configured."""
        if self.embed_model_key:
            from surgagent.knowledge_base.ingest.embed_registry import (
                create_query_embedder,
                load_registry,
            )

            registry = load_registry(self.embed_model_config)
            if self.embed_model_key not in registry:
                raise ValueError(
                    f"Unknown embed_model_key {self.embed_model_key!r}. "
                    f"Available: {sorted(registry)}"
                )
            spec = registry[self.embed_model_key]
            inner = create_query_embedder(
                spec,
                remote_endpoint=self.remote_endpoint,
                remote_api_key=self.remote_api_key,
            )
            return _RegistryQueryAdapter(inner)
        return _DenseEncoder(self.embed_model, dim=DEFAULT_EMBED_DIM)

    # ------------------------------------------------------------------
    # Connection / lifecycle
    # ------------------------------------------------------------------

    def _connect(self):  # -> QdrantClient
        from qdrant_client import QdrantClient

        if self.url:
            return QdrantClient(url=self.url)
        assert self.path is not None
        Path(self.path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=self.path)

    def _count_records(self) -> int:
        try:
            return int(self._client.count(self.collection_name, exact=True).count)
        except Exception as exc:
            logger.warning(
                "Qdrant collection %r not available at count time (%s); "
                "call the indexer (ingest.index) first.",
                self.collection_name,
                exc,
            )
            return 0

    def _collection_has_vector(self, vector_name: str) -> bool:
        try:
            info = self._client.get_collection(self.collection_name)
        except Exception:
            return False
        config = getattr(info, "config", None)
        params = getattr(config, "params", None)
        vectors = getattr(params, "vectors", None)
        if isinstance(vectors, dict):
            return vector_name in vectors
        keys = getattr(vectors, "keys", None)
        if callable(keys):
            return vector_name in set(keys())
        return False

    def _load_bm25_sidecar(self) -> tuple[_SparseIndex, dict[str, list[str]]]:
        tokens_path = self.index_path / "bm25_tokens.json"
        if not tokens_path.exists():
            return _SparseIndex([]), {}
        data = json.loads(tokens_path.read_text(encoding="utf-8"))
        tokens_by_id = {str(k): [str(v) for v in vals] for k, vals in data.items()}
        ordered_ids = list(tokens_by_id.keys())
        corpus = [tokens_by_id[uid] for uid in ordered_ids]
        self._bm25_order = ordered_ids
        self._bm25_index_by_id = {uid: i for i, uid in enumerate(ordered_ids)}
        return _SparseIndex(corpus), tokens_by_id

    def reset(self) -> None:
        return None

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001 -- best-effort cleanup
            pass

    def info(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "records": self._record_count,
            "collection_name": self.collection_name,
            "transport": "http" if self.url else "embedded",
            "endpoint": self.url or self.path,
            "index_path": str(self.index_path),
        }

    # ------------------------------------------------------------------
    # Retrieval API
    # ------------------------------------------------------------------

    def query(self, query: str, top_k: int = 1, **kwargs: Any) -> str | None:
        results = self.search(query, top_k=top_k, return_level="summary", **kwargs)
        if not results:
            return None
        return results[0].summary

    def retrieve(
        self,
        query: str,
        *,
        source_type: str | None = None,
        video_frames: int | None = 4,
        # Legacy arguments retained for backward compatibility with callers
        # that still pass them; ignored by the diversified pipeline.
        knowledge_type: str | None = None,  # noqa: ARG002
        constraints: dict[str, Any] | None = None,  # noqa: ARG002
        top_k: int | None = None,  # noqa: ARG002
    ) -> list[RetrievalResult]:
        """Retrieve KB chunks for a natural-language knowledge-need query.

        Interface contract (see issue #88)
        ----------------------------------
        Agent's responsibility:
            1. Knowledge-gap identification.
            2. Knowledge-need articulation as a focused query.
            3. Evidence integration after results return.

        System's responsibility (handled internally):
            - Hybrid recall: dense top-N + BM25 top-N (independent).
            - RRF fusion to compress the union into a rerank pool.
            - Cross-encoder rerank (jina-reranker-v2 by default) for final
              ordering.
            - Modality diversification: best video + best text chunk.
            - Result formatting with source, section, and confidence.

        When ``source_type`` is provided (the agent path), the pipeline
        narrows recall to that source, runs RRF + rerank as usual, and
        returns the single best chunk (no diversification, no floor).
        When omitted (eval / harness), falls back to the legacy
        diversified flow (1 video + 1 text, with rerank floor).
        For the legacy top-K hybrid, call :meth:`search` directly.
        """
        if source_type is not None:
            units = self.search_top1_by_source(
                query, source_type=source_type, return_level="full"
            )
        else:
            units = self.search_diversified(query, return_level="full")
        results: list[RetrievalResult] = []
        for unit in units:
            payload = getattr(unit, "_payload", {}) or {}
            raw_text = (
                getattr(unit.content, "raw", unit.summary)
                if unit.content is not None
                else unit.summary
            )
            full_image_paths = list(payload.get("image_paths") or [])
            if payload.get("source_type") in VIDEO_SOURCES:
                if video_frames is None:
                    sampled_image_paths = full_image_paths
                elif video_frames <= 0:
                    sampled_image_paths = []
                elif len(full_image_paths) > video_frames:
                    sampled_image_paths = _uniform_subsample(
                        full_image_paths, video_frames
                    )
                else:
                    sampled_image_paths = full_image_paths
            else:
                sampled_image_paths = full_image_paths
            results.append(
                RetrievalResult(
                    unit_id=unit.id,
                    text=raw_text,
                    summary=unit.summary,
                    score=float(getattr(unit, "relevance_score", 0.0)),
                    source_type=unit.source_type.value,
                    publication_date=payload.get("publication_date"),
                    procedure=list(unit.procedure),
                    phase=list(unit.phase),
                    knowledge_type=unit.knowledge_type.value,
                    metadata={
                        "source_id": payload.get("source_id"),
                        "source_family": payload.get("source_family"),
                        "entry_id": payload.get("entry_id"),
                        "document_type": payload.get("document_type"),
                        "title": payload.get("title"),
                        "license": payload.get("license"),
                        "source_url": payload.get("source_url"),
                        "text_source_url": payload.get("text_source_url"),
                        "license_url": payload.get("license_url"),
                        "license_note": payload.get("license_note"),
                        "attribution": payload.get("attribution"),
                        "upstream_repo": payload.get("upstream_repo"),
                        "upstream_path": payload.get("upstream_path"),
                        "upstream_text_path": payload.get("upstream_text_path"),
                        "source_collection": payload.get("source_collection"),
                        "original_filename": payload.get("original_filename"),
                        "accessed_at": payload.get("accessed_at"),
                        "page_num": payload.get("page_num"),
                        "section_heading": payload.get("section_heading"),
                        "element_type": payload.get("element_type", "text"),
                        "breadcrumb": payload.get("breadcrumb") or [],
                        "caption": payload.get("caption")
                        or payload.get("table_caption"),
                        "caption_source": payload.get("caption_source"),
                        "caption_label": payload.get("caption_label"),
                        "description": payload.get("description"),
                        "description_source": payload.get("description_source"),
                        "mentions": payload.get("mentions") or [],
                        "image_path": payload.get("image_path"),
                        "image_paths": sampled_image_paths,
                        "n_total_frames": len(full_image_paths),
                        "video_id": payload.get("video_id"),
                        "task": payload.get("task"),
                        "dataset": payload.get("dataset"),
                        "start_sec": payload.get("start_sec"),
                        "end_sec": payload.get("end_sec"),
                        "table_caption": payload.get("table_caption")
                        or payload.get("caption"),
                        "table_extraction_status": payload.get(
                            "table_extraction_status"
                        ),
                        "table_extraction_confidence": payload.get(
                            "table_extraction_confidence"
                        ),
                    },
                )
            )
        return results

    @staticmethod
    def _ordered_union(*rankings: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for ranking in rankings:
            for uid in ranking:
                if uid in seen:
                    continue
                seen.add(uid)
                out.append(uid)
        return out

    def _dense_rankings(
        self,
        query: str,
        *,
        qdrant_filter: Any | None,
        prefetch_depth: int,
    ) -> tuple[dict[str, list[str]], dict[str, dict], dict[str, str]]:
        """Return independent dense rankings for text and optional image vectors.

        The Jina-v4 index stores table/figure image vectors in the same semantic
        space as text vectors. We therefore query both named vector spaces with
        the encoded text query, keep the rankings separate for RRF, and dedupe
        later by ``unit_id`` so a table with text + image representations becomes
        one fused candidate rather than two evidence items.
        """
        q_vec = self._encoder.encode_one(query).astype(np.float32)
        vector_names = [VECTOR_TEXT]
        if getattr(self, "_has_image_vector", False):
            vector_names.append(VECTOR_IMAGE)

        rankings: dict[str, list[str]] = {}
        payloads_by_uid: dict[str, dict] = {}
        point_id_by_uid: dict[str, str] = {}
        for vector_name in vector_names:
            try:
                hits = self._client.query_points(
                    collection_name=self.collection_name,
                    query=q_vec.tolist(),
                    using=vector_name,
                    limit=prefetch_depth,
                    with_payload=True,
                    query_filter=qdrant_filter,
                ).points
            except Exception as exc:  # noqa: BLE001 -- optional image side soft-fails
                if vector_name == VECTOR_IMAGE:
                    logger.warning(
                        "Qdrant image-vector retrieve query failed (%s); skipping.",
                        exc,
                    )
                    continue
                logger.error("Qdrant text-vector retrieve query failed (%s).", exc)
                raise

            ranking: list[str] = []
            seen: set[str] = set()
            for hit in hits or []:
                payload = hit.payload or {}
                uid = str(payload.get("unit_id") or "")
                if not uid or uid in seen:
                    continue
                seen.add(uid)
                ranking.append(uid)
                if uid not in payloads_by_uid:
                    payloads_by_uid[uid] = payload
                    point_id_by_uid[uid] = str(hit.id)
            if ranking:
                rankings[vector_name] = ranking

        return rankings, payloads_by_uid, point_id_by_uid

    def _rrf_scores(self, union_uids: list[str], rankings: list[list[str]]) -> np.ndarray:
        rank_maps = [
            {uid: rank for rank, uid in enumerate(ranking)}
            for ranking in rankings
        ]
        scores = np.zeros(len(union_uids), dtype=np.float32)
        for i, uid in enumerate(union_uids):
            scores[i] = sum(
                1.0 / (self._rrf_k + rank_map[uid] + 1)
                for rank_map in rank_maps
                if uid in rank_map
            )
        return scores

    def search_diversified(
        self,
        query: str,
        *,
        return_level: str = "full",
    ) -> list[KnowledgeUnit]:
        """Hybrid recall + RRF + cross-encoder rerank + modality diversify.

        Pipeline (see ``docs/retrieve_pipeline.md``):
            1. dense text top-N₁ from Qdrant.
            2. dense image top-N₁ from Qdrant when the collection has the
               ``image`` named vector.
            3. bm25 top-N₁ from local sidecar (independent).
            4. union by unit_id; fetch payloads for bm25-only items.
            5. RRF over all available rankings; missing rank contributes 0.
            6. take top-N₂ by RRF as the rerank pool.
            7. cross-encoder rerank on the top-N₂ via the registry-loaded
               reranker (``self._build_reranker()``).
            8. floor: drop items below ``rerank_floor`` rerank score.
            9. partition by source_type → pick best video + best text.
            10. return ``[best_video?, best_text?]`` (length 0/1/2).

        Returns ``KnowledgeUnit`` objects with ``relevance_score`` set to
        the rerank score (in ``[0, 1]``). All tunable params are read
        from the ``retrieval:`` block of the active KB config.
        """
        if return_level not in {"summary", "full"}:
            raise ValueError("return_level must be 'summary' or 'full'")
        if self._record_count == 0:
            return []

        # ---------- 1. dense text/image top-N₁ ----------
        dense_rankings, payloads_by_uid, point_id_by_uid = self._dense_rankings(
            query,
            qdrant_filter=None,
            prefetch_depth=self._prefetch_dense,
        )

        # ---------- 2. bm25 top-N₁ (independent) ----------
        bm25_unit_ids, _bm25_scores = self._bm25_topn(query, self._prefetch_bm25)

        # ---------- 3. union + fetch missing payloads ----------
        union_uids = self._ordered_union(*dense_rankings.values(), bm25_unit_ids)
        if not union_uids:
            return []
        missing = [uid for uid in union_uids if uid not in payloads_by_uid]
        if missing:
            pts = self._client.retrieve(
                collection_name=self.collection_name,
                ids=[_qdrant_point_id(uid) for uid in missing],
                with_payload=True,
            )
            for p in pts:
                pl = p.payload or {}
                uid = str(pl.get("unit_id", ""))
                if uid:
                    payloads_by_uid[uid] = pl
                    point_id_by_uid[uid] = str(p.id)

        # ---------- 4. RRF fusion ----------
        rrf_scores = self._rrf_scores(
            union_uids,
            [*dense_rankings.values(), bm25_unit_ids],
        )

        # ---------- 5. top-N₂ by RRF ----------
        if len(union_uids) > self._rerank_top_n:
            part = np.argpartition(-rrf_scores, self._rerank_top_n)[: self._rerank_top_n]
            top_idx = part[np.argsort(-rrf_scores[part])]
        else:
            top_idx = np.argsort(-rrf_scores)
        top_uids = [union_uids[int(i)] for i in top_idx]
        top_payloads = [payloads_by_uid.get(uid, {}) for uid in top_uids]

        # ---------- 6. rerank ----------
        rerank_arr: np.ndarray
        if self._retrieval_rerank_enabled:
            reranker = self._build_reranker()
            if reranker is not None:
                docs = [_doc_text_for_rerank(p) for p in top_payloads]
                try:
                    rerank_arr = np.asarray(
                        reranker.rerank(query, docs), dtype=np.float32
                    ).reshape(-1)
                    if rerank_arr.size != len(top_uids):
                        logger.warning(
                            "Reranker returned %d scores for %d docs; "
                            "falling back to RRF order.",
                            rerank_arr.size, len(top_uids),
                        )
                        rerank_arr = rrf_scores[top_idx].astype(np.float32)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Reranker %r failed (%s); falling back to RRF order.",
                        self.rerank_model_key, exc,
                    )
                    rerank_arr = rrf_scores[top_idx].astype(np.float32)
                sel_signal = "rrf+rerank"
                floor = self._rerank_floor
            else:
                rerank_arr = rrf_scores[top_idx].astype(np.float32)
                sel_signal = "rrf"
                floor = 0.0
        else:
            rerank_arr = rrf_scores[top_idx].astype(np.float32)
            sel_signal = "rrf"
            floor = 0.0

        # ---------- 7-8. partition + diversify ----------
        video_idx = [
            i for i, p in enumerate(top_payloads)
            if p.get("source_type") in VIDEO_SOURCES
        ]
        text_idx = [
            i for i, p in enumerate(top_payloads)
            if p.get("source_type") in TEXT_SOURCES
        ]
        best_video = max(video_idx, key=lambda i: rerank_arr[i]) if video_idx else None
        best_text  = max(text_idx,  key=lambda i: rerank_arr[i]) if text_idx  else None

        picks: list[tuple[int, str]] = []
        if best_video is not None and float(rerank_arr[best_video]) >= floor:
            picks.append((best_video, "video"))
        if best_text is not None and float(rerank_arr[best_text]) >= floor:
            picks.append((best_text, "text"))

        units: list[KnowledgeUnit] = []
        for local_idx, side in picks:
            uid = top_uids[local_idx]
            point_id = point_id_by_uid.get(uid, str(_qdrant_point_id(uid)))
            unit = self._payload_to_unit(point_id, top_payloads[local_idx], return_level)
            setattr(unit, "relevance_score", float(rerank_arr[local_idx]))
            setattr(unit, "_payload", top_payloads[local_idx])
            setattr(unit, "_modality_side", side)
            units.append(unit)
        logger.debug(
            "search_diversified: signal=%s n_dense=%d n_bm25=%d "
            "n_union=%d after_rrf=%d picks=%d",
            sel_signal,
            sum(len(ids) for ids in dense_rankings.values()),
            len(bm25_unit_ids),
            len(union_uids), len(top_uids), len(units),
        )
        return units

    def search_top1_by_source(
        self,
        query: str,
        *,
        source_type: str,
        return_level: str = "full",
    ) -> list[KnowledgeUnit]:
        """Source-filtered hybrid recall + RRF + rerank → top-1.

        Variant of :meth:`search_diversified` used by the agent-facing
        ``retrieve`` tool. The agent picks one of the four
        ``SourceType`` values and we constrain the recall pool to that
        source, run the same RRF + cross-encoder rerank stack, and
        return the single best chunk. No modality diversification, no
        rerank floor — even a low-scoring single hit is surfaced so the
        agent can judge for itself.
        """
        if return_level not in {"summary", "full"}:
            raise ValueError("return_level must be 'summary' or 'full'")
        valid = {st.value for st in SourceType}
        if source_type not in valid:
            raise ValueError(
                f"source_type must be one of {sorted(valid)}; got {source_type!r}"
            )
        if self._record_count == 0:
            return []

        qdrant_filter = self._build_qdrant_filter({"source_type": source_type})

        # ---------- 1. dense text/image top-N₁ (filter applied at Qdrant) ----------
        dense_rankings, payloads_by_uid, point_id_by_uid = self._dense_rankings(
            query,
            qdrant_filter=qdrant_filter,
            prefetch_depth=self._prefetch_dense,
        )

        # ---------- 2. bm25 top-N₁, then post-filter by source_type ----------
        bm25_unit_ids_raw, _ = self._bm25_topn(query, self._prefetch_bm25)
        # Fetch payloads for any BM25-only candidates so we can read their
        # source_type. Dense already populated payloads_by_uid for its hits.
        missing = [uid for uid in bm25_unit_ids_raw if uid not in payloads_by_uid]
        if missing:
            pts = self._client.retrieve(
                collection_name=self.collection_name,
                ids=[_qdrant_point_id(uid) for uid in missing],
                with_payload=True,
            )
            for p in pts:
                pl = p.payload or {}
                uid = str(pl.get("unit_id", ""))
                if uid:
                    payloads_by_uid[uid] = pl
                    point_id_by_uid[uid] = str(p.id)
        bm25_unit_ids = [
            uid for uid in bm25_unit_ids_raw
            if payloads_by_uid.get(uid, {}).get("source_type") == source_type
        ]

        # ---------- 3. union ----------
        union_uids = self._ordered_union(*dense_rankings.values(), bm25_unit_ids)
        if not union_uids:
            return []

        # ---------- 4. RRF ----------
        rrf_scores = self._rrf_scores(
            union_uids,
            [*dense_rankings.values(), bm25_unit_ids],
        )

        # ---------- 5. top-N₂ by RRF ----------
        if len(union_uids) > self._rerank_top_n:
            part = np.argpartition(-rrf_scores, self._rerank_top_n)[: self._rerank_top_n]
            top_idx = part[np.argsort(-rrf_scores[part])]
        else:
            top_idx = np.argsort(-rrf_scores)
        top_uids = [union_uids[int(i)] for i in top_idx]
        top_payloads = [payloads_by_uid.get(uid, {}) for uid in top_uids]

        # ---------- 6. rerank ----------
        rerank_arr: np.ndarray
        sel_signal: str
        if self._retrieval_rerank_enabled:
            reranker = self._build_reranker()
            if reranker is not None:
                docs = [_doc_text_for_rerank(p) for p in top_payloads]
                try:
                    rerank_arr = np.asarray(
                        reranker.rerank(query, docs), dtype=np.float32
                    ).reshape(-1)
                    if rerank_arr.size != len(top_uids):
                        logger.warning(
                            "Reranker returned %d scores for %d docs; "
                            "falling back to RRF order.",
                            rerank_arr.size, len(top_uids),
                        )
                        rerank_arr = rrf_scores[top_idx].astype(np.float32)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Reranker %r failed (%s); falling back to RRF order.",
                        self.rerank_model_key, exc,
                    )
                    rerank_arr = rrf_scores[top_idx].astype(np.float32)
                sel_signal = "rrf+rerank"
            else:
                rerank_arr = rrf_scores[top_idx].astype(np.float32)
                sel_signal = "rrf"
        else:
            rerank_arr = rrf_scores[top_idx].astype(np.float32)
            sel_signal = "rrf"

        # ---------- 7. take top-1 (no floor) ----------
        if len(top_uids) == 0:
            return []
        best = int(np.argmax(rerank_arr))
        uid = top_uids[best]
        point_id = point_id_by_uid.get(uid, str(_qdrant_point_id(uid)))
        unit = self._payload_to_unit(point_id, top_payloads[best], return_level)
        side = "video" if source_type in VIDEO_SOURCES else "text"
        setattr(unit, "relevance_score", float(rerank_arr[best]))
        setattr(unit, "_payload", top_payloads[best])
        setattr(unit, "_modality_side", side)
        logger.debug(
            "search_top1_by_source: signal=%s source=%s n_dense=%d "
            "n_bm25=%d n_union=%d after_rrf=%d",
            sel_signal, source_type, sum(len(ids) for ids in dense_rankings.values()),
            len(bm25_unit_ids), len(union_uids), len(top_uids),
        )
        return [unit]

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        return_level: str = "summary",
    ) -> list[KnowledgeUnit]:
        # Legacy weighted-sum hybrid + main's #105 rerank-on-top-K. Kept
        # for eval / harness / hard-negatives generation that need a
        # top-K view of raw candidates rather than the diversified ≤2
        # picks. The agent path goes through ``retrieve()`` →
        # ``search_diversified()`` since the RRF + diversify rewrite.
        if return_level not in {"summary", "full"}:
            raise ValueError("return_level must be 'summary' or 'full'")
        if top_k <= 0 or self._record_count == 0:
            return []

        qdrant_filter = self._build_qdrant_filter(filters)
        prefetch_depth = max(_PREFETCH_DEPTH, top_k * 20)

        # Stage 0 (optional): query rewriting + HyDE expansion. Each
        # produces additional dense queries whose top-N candidate pools
        # are merged with the raw-query pool by max(score) per id. The
        # raw query is always included so the merge is at least as good
        # as the un-expanded baseline.
        text_queries = self._expand_text_queries(query)
        hyde_text = self._hyde_text(query)

        ids, payloads, dense_scores = self._dense_multi_query_pool(
            text_queries=text_queries,
            hyde_text=hyde_text,
            qdrant_filter=qdrant_filter,
            prefetch_depth=prefetch_depth,
        )
        if not ids:
            return []

        # Sparse candidates: BM25 always uses the ORIGINAL agent query —
        # paraphrases would dilute the term-frequency signal that BM25
        # depends on, and HyDE's hypothetical text is not a query.
        sparse_scores = self._bm25_scores_for_ids(query, ids)

        hybrid = self.alpha * _rescale(dense_scores) + (1.0 - self.alpha) * _rescale(
            sparse_scores
        )
        priors = np.asarray(
            [_retrieval_prior(payloads[uid]) for uid in ids], dtype=np.float32
        )
        hybrid = hybrid * priors

        # Stage 2 (optional): cross-encoder rerank on the top-N hybrid
        # candidates. Disabled when ``rerank_model_key`` is unset.
        scores = hybrid
        rerank_window = self._compute_rerank_window(top_k)
        if rerank_window > 0:
            scores = self._apply_rerank(query, ids, hybrid, payloads, rerank_window)

        ranked = np.argsort(scores)[::-1][:top_k]
        units: list[KnowledgeUnit] = []
        for local_idx in ranked:
            point_key = ids[int(local_idx)]
            payload = payloads[point_key]
            unit = self._payload_to_unit(point_key, payload, return_level)
            setattr(unit, "relevance_score", float(scores[local_idx]))
            setattr(unit, "_payload", payload)
            units.append(unit)
        return units

    # ------------------------------------------------------------------
    # Multi-query candidate pool (rewriter + HyDE)
    # ------------------------------------------------------------------

    def _dense_multi_query_pool(
        self,
        *,
        text_queries: list[str],
        hyde_text: str,
        qdrant_filter: Any,
        prefetch_depth: int,
    ) -> tuple[list[str], dict[str, dict[str, Any]], "np.ndarray"]:
        """Run dense retrieval for each query and merge the candidate pools.

        Per-id score is ``max`` over all queries that returned the id —
        this is equivalent to "any-query relevance" and avoids the
        averaging trap where a paraphrase that doesn't rank a chunk at
        all would silently down-weight a strong original-query hit.

        Returns ``(ids, payloads_by_id, dense_scores)`` aligned with the
        post-merge candidate set. ``dense_scores`` is the per-id max
        across queries; downstream BM25 + hybrid + rerank operate on
        this merged pool exactly as on a single-query pool.
        """
        per_id_dense: dict[str, float] = {}
        per_id_payload: dict[str, dict[str, Any]] = {}

        def _absorb(hits: list[Any]) -> None:
            for h in hits or []:
                payload = h.payload or {}
                uid = str(payload.get("unit_id") or h.id)
                score = float(getattr(h, "score", 0.0) or 0.0)
                if uid not in per_id_dense or score > per_id_dense[uid]:
                    per_id_dense[uid] = score
                if uid not in per_id_payload:
                    per_id_payload[uid] = payload

        def _query_named_vectors(q_vec: np.ndarray, q_label: str) -> None:
            vector_names = [VECTOR_TEXT]
            if getattr(self, "_has_image_vector", False):
                vector_names.append(VECTOR_IMAGE)
            for vector_name in vector_names:
                try:
                    hits = self._client.query_points(
                        collection_name=self.collection_name,
                        query=q_vec.tolist(),
                        using=vector_name,
                        limit=prefetch_depth,
                        with_payload=True,
                        query_filter=qdrant_filter,
                    ).points
                except Exception as exc:  # noqa: BLE001 -- soft-fail per vector
                    logger.warning(
                        "Qdrant %s-vector query failed on %r (%s); skipping.",
                        vector_name,
                        q_label,
                        exc,
                    )
                    continue
                _absorb(hits)

        # Text queries (raw + rewriter paraphrases). A transient Qdrant
        # error on a single paraphrase must not abort the whole search,
        # otherwise enabling the rewriter would multiply the failure
        # probability versus the single-query baseline. Each per-query
        # encoder + query_points pair is wrapped independently; failed
        # queries simply contribute no candidates and the merge falls
        # back to whatever the surviving queries returned.
        for q_text in text_queries:
            try:
                q_vec = self._encoder.encode_one(q_text).astype(np.float32)
            except Exception as exc:  # noqa: BLE001 -- soft-fail per-query
                logger.warning("Encoder failed on query %r (%s); skipping.", q_text, exc)
                continue
            _query_named_vectors(q_vec, q_text)

        # HyDE: encode the hypothetical chunk text and treat it as one
        # more dense query. We never feed HyDE's hypothetical text to
        # BM25 because it isn't a query — it's a synthetic answer.
        if hyde_text:
            try:
                hyde_vec = self._encoder.encode_one(hyde_text).astype(np.float32)
                _query_named_vectors(hyde_vec, "hyde")
            except Exception as exc:  # noqa: BLE001 -- soft-fail
                logger.warning("HyDE retrieval failed (%s); skipping HyDE pool.", exc)

        ids = list(per_id_dense.keys())
        if not ids:
            return [], {}, np.zeros(0, dtype=np.float32)
        dense_scores = np.asarray(
            [per_id_dense[uid] for uid in ids], dtype=np.float32
        )
        return ids, per_id_payload, dense_scores

    # ------------------------------------------------------------------
    # Reranking helpers
    # ------------------------------------------------------------------

    def _compute_rerank_window(self, top_k: int) -> int:
        """How many top-hybrid candidates to feed the reranker, or 0 to skip.

        Always capped at ``_PREFETCH_DEPTH`` because that is the only depth
        we actually fetch from Qdrant; an explicit override that exceeds
        the cap would silently shrink to whatever the candidate pool
        contains. We also enforce ``window >= top_k`` so a tiny override
        can't starve the reranker output.
        """
        if self.rerank_model_key is None:
            return 0
        if self.rerank_prefetch_top_k is not None:
            return max(min(int(self.rerank_prefetch_top_k), _PREFETCH_DEPTH), top_k)
        return min(top_k * _RERANK_PREFETCH_MULTIPLIER, _PREFETCH_DEPTH)

    def _apply_rerank(
        self,
        query: str,
        ids: list[str],
        hybrid: np.ndarray,
        payloads: dict[str, dict[str, Any]],
        window: int,
    ) -> np.ndarray:
        """Run the reranker on the top-``window`` hybrid candidates.

        Returns a score vector aligned with ``ids`` whose argsort produces
        the final ranking. Non-windowed (tail) candidates are forced
        below every windowed candidate via a ``-inf`` sentinel — this
        matches the spec in #105 ("re-score the top-N prefetch candidates
        ... return the reranked top-K") and avoids the scale-mismatch
        bug where blended ``[0, 1]`` window scores could otherwise be
        outranked by raw hybrid tail scores that include the prior.
        """
        reranker = self._build_reranker()
        if reranker is None:
            return hybrid

        # Pick the top-``window`` by hybrid score; preserve their original
        # positions so we can splice rerank scores back in.
        local_window = min(window, hybrid.size)
        top_idx = np.argsort(hybrid)[::-1][:local_window].astype(np.int64)
        docs = [_doc_text_for_rerank(payloads[ids[int(i)]]) for i in top_idx]
        try:
            rerank_scores = reranker.rerank(query, docs)
        except Exception as exc:  # noqa: BLE001 -- soft-fail to hybrid-only ranking
            logger.warning(
                "Reranker %r failed (%s); falling back to hybrid scores.",
                self.rerank_model_key,
                exc,
            )
            return hybrid

        rerank_scores = np.asarray(rerank_scores, dtype=np.float32).reshape(-1)
        if rerank_scores.size != local_window:
            logger.warning(
                "Reranker returned %d scores for %d docs; falling back to hybrid.",
                rerank_scores.size,
                local_window,
            )
            return hybrid

        # Min-max rescale the rerank scores so the blending math is on a
        # comparable scale to ``_rescale(hybrid_window)``.
        rerank_norm = _rescale(rerank_scores)

        if self.alpha_rerank is None:
            # Pure rerank: only the windowed candidates participate. The
            # tail is forced to -inf so a degenerate rerank (all zeros)
            # cannot let any non-windowed candidate sneak into the final
            # top-K via tie-break.
            scores = np.full_like(hybrid, fill_value=-np.inf, dtype=np.float32)
            scores[top_idx] = rerank_norm
            return scores

        # Blend: alpha * rerank + (1 - alpha) * hybrid (both rescaled).
        # Tail sits at -inf for the same reason as the pure-rerank branch:
        # the tail's raw hybrid score is on a different scale than the
        # blended [0, 1] window score and would otherwise be able to
        # outrank windowed candidates.
        hybrid_window = hybrid[top_idx].astype(np.float32)
        hybrid_norm = _rescale(hybrid_window)
        blended = self.alpha_rerank * rerank_norm + (1.0 - self.alpha_rerank) * hybrid_norm
        scores = np.full_like(hybrid, fill_value=-np.inf, dtype=np.float32)
        scores[top_idx] = blended
        return scores

    def get(self, unit_id: str) -> KnowledgeUnit:
        point_id = _qdrant_point_id(unit_id)
        points = self._client.retrieve(
            collection_name=self.collection_name,
            ids=[point_id],
            with_payload=True,
        )
        if not points:
            raise KeyError(f"Unknown unit_id: {unit_id}")
        return self._payload_to_unit(
            str(points[0].id), points[0].payload or {}, "full"
        )

    def get_batch(self, ids: list[str]) -> list[KnowledgeUnit]:
        if not ids:
            return []
        point_ids = [_qdrant_point_id(u) for u in ids]
        points = self._client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=True,
        )
        return [
            self._payload_to_unit(str(p.id), p.payload or {}, "full") for p in points
        ]

    def get_parent(self, unit_id: str) -> KnowledgeUnit | None:
        try:
            unit = self.get(unit_id)
        except KeyError:
            return None
        if not unit.parent_id:
            return None
        try:
            return self.get(unit.parent_id)
        except KeyError:
            return None

    def get_children(self, unit_id: str, depth: int = 1) -> list[KnowledgeUnit]:
        if depth <= 0:
            return []
        from qdrant_client.http import models as qmodels

        scroll, _ = self._client.scroll(
            collection_name=self.collection_name,
            scroll_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="parent_id", match=qmodels.MatchValue(value=str(unit_id))
                    )
                ]
            ),
            limit=256,
            with_payload=True,
        )
        children = [
            self._payload_to_unit(str(p.id), p.payload or {}, "full") for p in scroll
        ]
        if depth == 1:
            return children
        expanded = list(children)
        for child in children:
            expanded.extend(self.get_children(child.id, depth=depth - 1))
        return expanded

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _bm25_scores_for_ids(self, query: str, ids: list[str]) -> np.ndarray:
        if not self._tokens_by_id:
            return np.zeros(len(ids), dtype=np.float32)
        full = self._sparse_index.score(query)
        out = np.zeros(len(ids), dtype=np.float32)
        for j, uid in enumerate(ids):
            idx = self._bm25_index_by_id.get(uid)
            if idx is not None and idx < full.size:
                out[j] = full[idx]
        return out

    def _bm25_topn(self, query: str, n: int) -> tuple[list[str], np.ndarray]:
        """Independent BM25 top-N retrieval over the full corpus.

        Used by :meth:`search_diversified` to give BM25 its own
        candidate slate (instead of merely re-scoring dense's pool).
        Returns ``(unit_ids, scores)`` already sorted descending by
        BM25 score.
        """
        if not self._tokens_by_id:
            return [], np.zeros(0, dtype=np.float32)
        full = self._sparse_index.score(query)
        if full.size == 0:
            return [], np.zeros(0, dtype=np.float32)
        n = min(n, full.size)
        if n >= full.size:
            order = np.argsort(-full)
        else:
            part = np.argpartition(-full, n)[:n]
            order = part[np.argsort(-full[part])]
        unit_ids = [self._bm25_order[int(i)] for i in order]
        return unit_ids, full[order].astype(np.float32)

    def _build_qdrant_filter(self, filters: dict[str, Any] | None):
        if not filters:
            return None
        from qdrant_client.http import models as qmodels

        must: list[Any] = []
        for key, value in filters.items():
            if key in {"procedure", "phase"}:
                values = _split_pipe(value)
                if values:
                    must.append(
                        qmodels.FieldCondition(
                            key=key, match=qmodels.MatchAny(any=values)
                        )
                    )
            elif key in {
                "source_type",
                "knowledge_type",
                "element_type",
                "chunk_type",
                "doc_type",
                "source_id",
            }:
                values = _split_pipe(value)
                if len(values) == 1:
                    must.append(
                        qmodels.FieldCondition(
                            key=key, match=qmodels.MatchValue(value=values[0])
                        )
                    )
                elif values:
                    must.append(
                        qmodels.FieldCondition(
                            key=key, match=qmodels.MatchAny(any=values)
                        )
                    )
            elif key == "publication_date_from":
                must.append(
                    qmodels.FieldCondition(
                        key="publication_date",
                        range=qmodels.Range(gte=str(value)),
                    )
                )
            elif key == "publication_date_to":
                must.append(
                    qmodels.FieldCondition(
                        key="publication_date",
                        range=qmodels.Range(lte=str(value)),
                    )
                )
        return qmodels.Filter(must=must) if must else None

    def _payload_to_unit(
        self,
        unit_id: str,
        payload: dict[str, Any],
        return_level: str,
    ) -> KnowledgeUnit:
        raw_text = str(payload.get("text", ""))
        breadcrumb = payload.get("breadcrumb") or []
        if breadcrumb and return_level == "full":
            raw_text = " > ".join(str(b) for b in breadcrumb) + "\n\n" + raw_text
        content = TextContent(raw=raw_text, html="")
        resolved_id = str(payload.get("unit_id") or unit_id)
        unit = KnowledgeUnit(
            id=resolved_id,
            source_type=_coerce_source_type(payload.get("source_type")),
            modality=Modality.TEXT,
            knowledge_type=_coerce_knowledge_type(payload.get("knowledge_type")),
            procedure=_split_pipe(payload.get("procedure")),
            phase=_split_pipe(payload.get("phase")),
            granularity=_coerce_granularity(payload.get("granularity")),
            parent_id=(
                str(payload.get("parent_id")) if payload.get("parent_id") else None
            ),
            summary=str(payload.get("summary") or ""),
            content=content,
            keywords=[str(v) for v in payload.get("keywords") or []],
        )
        for attr in (
            "publication_date",
            "source_id",
            "source_family",
            "entry_id",
            "title",
            "license",
            "source_url",
            "text_source_url",
            "license_url",
            "license_note",
            "attribution",
            "upstream_repo",
            "upstream_path",
            "upstream_text_path",
            "source_collection",
            "original_filename",
            "accessed_at",
            "page_num",
            "section_heading",
            "document_type",
            "element_type",
            "caption",
            "caption_source",
            "caption_label",
            "description",
            "description_source",
            "mentions",
            "image_path",
            "image_embedding_ready",
            "table_caption",
            "chunk_type",
            "doc_type",
        ):
            setattr(unit, attr, payload.get(attr))
        setattr(unit, "breadcrumb", payload.get("breadcrumb") or [])
        if return_level == "summary":
            unit.content = None
        return unit


SurgKnowKB = QdrantKnowledgeBase


__all__ = [
    "QdrantKnowledgeBase",
    "RetrievalResult",
    "SurgKnowKB",
    "DEFAULT_COLLECTION",
    "DEFAULT_EMBED_MODEL_KEY",
]
