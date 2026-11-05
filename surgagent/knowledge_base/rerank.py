"""Cross-encoder reranking for the second retrieval stage (issue #105).

The bi-encoder retrieval (jina-v4 dense + BM25 hybrid) selected by #83
maxes out at recall@10 ≈ 0.79 on the #89 probe-query set; mid-rank
precision (MRR ≈ 0.57) leaves headroom that a query-aware cross-encoder
closes by scoring (query, document) pairs jointly. This module is the
machinery that lets ``QdrantKnowledgeBase.search()`` run a reranker over
the top-N hybrid candidates and return the reranked top-K.

Public surface
--------------
* :class:`RerankerSpec` — registry entry. Mirrors
  :class:`surgagent.knowledge_base.ingest.embed_registry.EmbeddingModelSpec`
  so the same yaml-loader pattern works.
* :class:`RerankerProtocol` — duck-typed interface every backend
  implements. ``rerank(query, docs) -> np.ndarray[float]`` returns one
  raw score per doc, *not* sorted indices, so callers can keep their
  own ordering / score blending.
* :class:`HFCrossEncoderReranker` — local backend for any HF
  AutoModelForSequenceClassification cross-encoder
  (BAAI/bge-reranker-v2-m3, cross-encoder/ms-marco-MiniLM-L-12-v2, etc.).
* :class:`JinaRerankerV2` — local backend for
  jinaai/jina-reranker-v2-base-multilingual via the model's bundled
  ``compute_score`` method (trust_remote_code).
* :class:`RemoteHTTPReranker` — forwards to the ``/rerank`` endpoint on
  ``scripts/embed_server.py`` so Mac-side clients hit a GPU server.
* :func:`load_reranker_registry` — load yaml registry, default
  ``configs/kb/reranker_models.yaml``.
* :func:`create_reranker` — factory that picks the right backend and
  honours ``remote_endpoint``.

Design notes
------------
* The reranker is a *system-internal* component. Agents do not configure
  it; they call :func:`QdrantKnowledgeBase.retrieve` and the system
  decides whether to rerank. Toggle is via env config / kb constructor
  kwargs (``rerank_model_key``).
* Scores are returned *raw* (not min-max rescaled). Score normalisation
  is the caller's responsibility because blending with the hybrid score
  benefits from per-stage rescaling, and the top-N selection in the
  bi-encoder stage is unaffected by the reranker's score scale.
* Like the embedding registry, ``side`` is irrelevant for rerankers
  (cross-encoders consume both sides simultaneously), so there is no
  ``doc`` / ``query`` distinction in this API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "configs"
    / "kb"
    / "reranker_models.yaml"
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankerSpec:
    """Frozen registry entry for one cross-encoder reranker."""

    key: str
    backend: str
    model: str
    max_length: int = 1024
    normalize: bool = True
    trust_remote_code: bool = False
    license: str | None = None
    notes: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, key: str, raw: dict[str, Any]) -> "RerankerSpec":
        if not isinstance(raw, dict):
            raise ValueError(
                f"Reranker registry entry {key!r} must be a mapping, got {type(raw).__name__}"
            )
        known = {
            "backend",
            "model",
            "max_length",
            "normalize",
            "trust_remote_code",
            "license",
            "notes",
        }
        missing = [k for k in ("backend", "model") if k not in raw]
        if missing:
            raise ValueError(
                f"Reranker registry entry {key!r} missing required field(s): {missing}"
            )
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(
            key=key,
            backend=str(raw["backend"]).strip(),
            model=str(raw["model"]).strip(),
            max_length=int(raw.get("max_length", 1024)),
            normalize=bool(raw.get("normalize", True)),
            trust_remote_code=bool(raw.get("trust_remote_code", False)),
            license=raw.get("license"),
            notes=raw.get("notes"),
            extra=extra,
        )


def load_reranker_registry(
    path: str | Path | None = None,
) -> dict[str, RerankerSpec]:
    """Load the reranker registry yaml into a dict ``key -> RerankerSpec``."""
    import yaml

    p = Path(path) if path else DEFAULT_REGISTRY_PATH
    if not p.exists():
        raise FileNotFoundError(f"Reranker registry not found at {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Reranker registry root must be a mapping, got {type(raw).__name__}")
    return {key: RerankerSpec.from_yaml(key, val) for key, val in raw.items()}


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class RerankerProtocol(Protocol):
    """Duck-typed interface for any cross-encoder reranker backend."""

    spec: RerankerSpec

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        """Score each (query, doc) pair. Returns ``np.ndarray[float]`` of length ``len(docs)``."""
        ...


# ---------------------------------------------------------------------------
# Local backend: HF AutoModelForSequenceClassification
# ---------------------------------------------------------------------------


class HFCrossEncoderReranker:
    """HF AutoModelForSequenceClassification with single-logit scoring.

    Works for BAAI/bge-reranker-v2-m3 and cross-encoder/ms-marco-MiniLM
    models. The model emits a single logit per (query, doc) pair; we
    sigmoid it when ``spec.normalize=true`` so the score is in [0, 1].
    """

    DEFAULT_BATCH_SIZE = 16

    def __init__(
        self,
        spec: RerankerSpec,
        *,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        if spec.backend != "hf-cross-encoder":
            raise ValueError(
                f"HFCrossEncoderReranker requires backend='hf-cross-encoder', got {spec.backend!r}"
            )
        self.spec = spec
        self._device = self._resolve_device(device)
        # Internal mini-batch size for the forward pass. Configurable
        # via the registry's ``extra.batch_size`` so heavier models
        # (e.g. bge-reranker-v2-gemma) can be tuned down if the candidate
        # window is large; defaults to ``DEFAULT_BATCH_SIZE`` so a vanilla
        # 200-doc rerank does not OOM the GPU.
        configured = (
            batch_size
            if batch_size is not None
            else int(spec.extra.get("batch_size", self.DEFAULT_BATCH_SIZE))
        )
        if configured <= 0:
            raise ValueError(f"batch_size must be > 0, got {configured!r}")
        self._batch_size = configured
        self._tokenizer, self._model = self._load_model()

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        if device:
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _load_model(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model,
            trust_remote_code=self.spec.trust_remote_code,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.spec.model,
            trust_remote_code=self.spec.trust_remote_code,
        )
        model.eval()
        model.to(self._device)
        return tokenizer, model

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0, dtype=np.float32)
        import torch

        all_logits: list[np.ndarray] = []
        for start in range(0, len(docs), self._batch_size):
            batch = docs[start : start + self._batch_size]
            pairs = [(query, doc) for doc in batch]
            inputs = self._tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.spec.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self._model(**inputs, return_dict=True).logits
            all_logits.append(logits.float().cpu().numpy().reshape(-1))
        out = np.concatenate(all_logits, axis=0)
        if self.spec.normalize:
            return _sigmoid(out).astype(np.float32)
        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Local backend: jina-reranker-v2
# ---------------------------------------------------------------------------


class JinaRerankerV2:
    """jinaai/jina-reranker-v2-base-multilingual via its bundled ``compute_score``.

    Jina's reranker has a custom forward path that requires
    ``trust_remote_code=True``; the wrapper exposes a ``compute_score``
    method that accepts a list of (query, doc) pairs and returns scores
    directly.
    """

    def __init__(self, spec: RerankerSpec, *, device: str | None = None) -> None:
        if spec.backend != "jina-reranker-v2":
            raise ValueError(
                f"JinaRerankerV2 requires backend='jina-reranker-v2', got {spec.backend!r}"
            )
        self.spec = spec
        self._device = HFCrossEncoderReranker._resolve_device(device)
        self._model = self._load_model()

    def _load_model(self):
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            self.spec.model,
            trust_remote_code=True,
        )
        model.eval()
        model.to(self._device)
        return model

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, doc) for doc in docs]
        scores = self._model.compute_score(
            pairs,
            max_length=self.spec.max_length,
        )
        arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        if self.spec.normalize:
            return _sigmoid(arr).astype(np.float32)
        return arr


# ---------------------------------------------------------------------------
# Remote HTTP backend
# ---------------------------------------------------------------------------


class RemoteHTTPReranker:
    """Forward ``rerank()`` to a hosted server (``scripts/embed_server.py``)."""

    def __init__(
        self,
        spec: RerankerSpec,
        *,
        endpoint_url: str,
        api_key: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        if not endpoint_url:
            raise ValueError("endpoint_url is required for RemoteHTTPReranker")
        self.spec = spec
        self._endpoint = endpoint_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0, dtype=np.float32)
        import requests

        payload = {
            "model_key": self.spec.key,
            "query": query,
            "docs": list(docs),
        }
        resp = requests.post(
            f"{self._endpoint}/rerank",
            json=payload,
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        scores = np.asarray(body["scores"], dtype=np.float32).reshape(-1)
        if scores.size != len(docs):
            raise ValueError(
                f"Server returned {scores.size} scores for {len(docs)} docs"
            )
        return scores


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_reranker(
    spec: RerankerSpec,
    *,
    device: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> RerankerProtocol:
    """Build a reranker backend from a spec.

    When ``remote_endpoint`` is set every backend is routed through the
    HTTP client. Otherwise the backend selected by ``spec.backend`` runs
    locally.
    """
    if remote_endpoint:
        return RemoteHTTPReranker(
            spec,
            endpoint_url=remote_endpoint,
            api_key=remote_api_key,
        )
    if spec.backend == "hf-cross-encoder":
        return HFCrossEncoderReranker(spec, device=device)
    if spec.backend == "jina-reranker-v2":
        return JinaRerankerV2(spec, device=device)
    raise ValueError(f"Unsupported reranker backend: {spec.backend!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically-stable sigmoid (vector-friendly).

    ``np.where`` evaluates *both* branch expressions before selecting,
    so each branch must be safe for the full input range. We feed the
    positive-x branch a clamped input ``max(x, 0)`` (so ``exp(-x)`` is
    in ``[0, 1]``) and the negative-x branch a clamped ``min(x, 0)``
    (so ``exp(x)`` is in ``[0, 1]``).
    """
    safe_pos = np.maximum(x, 0.0)
    safe_neg = np.minimum(x, 0.0)
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-safe_pos)),
        np.exp(safe_neg) / (1.0 + np.exp(safe_neg)),
    )


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "HFCrossEncoderReranker",
    "JinaRerankerV2",
    "RemoteHTTPReranker",
    "RerankerProtocol",
    "RerankerSpec",
    "create_reranker",
    "load_reranker_registry",
]
