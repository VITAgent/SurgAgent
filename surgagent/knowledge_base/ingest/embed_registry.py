"""Registry-driven embedding backends for the KB ablation (#83).

A single YAML file -- ``configs/kb/embedding_models.yaml`` -- lists every
selectable text-embedding model with its backend, HuggingFace id, pooling,
max-length, and any per-side prefix. Both the ingest (document) side and the
retrieval (query) side load the same spec, which guarantees encoder parity.

Usage
-----
::

    from surgagent.knowledge_base.ingest.embed_registry import (
        load_registry, create_doc_embedder, create_query_embedder,
    )

    spec = load_registry()["bge-large-en-v1.5"]
    embedder = create_doc_embedder(spec)
    vectors = embedder.encode_batch(["passage text ..."])

Adding a new model = one YAML entry. No Python changes unless a new backend
is required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml


# Default registry location (relative to repo root).
_DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "configs" / "kb" / "embedding_models.yaml"

_SUPPORTED_BACKENDS = {
    "hf-cls",
    "hf-mean",
    "sentence-transformers",
    "openai",
    "jina-v3",
    "jina-v4",
}


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Frozen spec describing one selectable embedding model.

    Attributes
    ----------
    key
        Registry key, e.g. ``"medcpt"``. Used as the model identifier in
        manifests, Qdrant collection names, and eval run tags.
    backend
        One of ``hf-cls``, ``hf-mean``, ``sentence-transformers``, ``openai``,
        ``jina-v3``, ``jina-v4``.
    doc_model / query_model
        HuggingFace id (or API model name). If ``query_model`` is ``None`` the
        spec is symmetric and ``doc_model`` is used for both sides.
    dim
        Vector dimension written to Qdrant. Must match the model's native dim
        (or the Matryoshka-truncated dim where supported).
    max_length
        Tokeniser truncation length; irrelevant for the OpenAI backend.
    doc_prefix / query_prefix
        Optional string prepended to every passage / query before encoding.
        Models such as E5 and nomic require specific prefixes to function at
        all; BGE requires a query-only prefix; MedCPT requires none.
    normalize
        L2-normalise vectors before returning them. Default ``True`` so the
        cosine-distance Qdrant collection receives unit vectors.
    trust_remote_code
        Passed to ``AutoModel.from_pretrained`` / ``SentenceTransformer`` for
        models (nomic, jina) that ship custom code.
    license
        Recorded in ``embedding_meta.json`` for paper writeup.
    notes
        Human-only documentation, never read by code.
    """

    key: str
    backend: str
    doc_model: str
    query_model: str | None
    dim: int
    max_length: int | None
    doc_prefix: str
    query_prefix: str
    normalize: bool
    trust_remote_code: bool
    license: str
    notes: str
    extras: dict[str, Any] = field(default_factory=dict)

    def model_for(self, side: str) -> str:
        if side not in {"doc", "query"}:
            raise ValueError(f"side must be 'doc' or 'query', got {side!r}")
        if side == "query" and self.query_model:
            return self.query_model
        return self.doc_model

    def prefix_for(self, side: str) -> str:
        if side == "doc":
            return self.doc_prefix
        if side == "query":
            return self.query_prefix
        raise ValueError(f"side must be 'doc' or 'query', got {side!r}")


def _parse_spec(key: str, raw: dict[str, Any]) -> EmbeddingModelSpec:
    backend = str(raw.get("backend", "")).strip()
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"registry entry {key!r}: unsupported backend {backend!r}. "
            f"Supported: {sorted(_SUPPORTED_BACKENDS)}"
        )
    doc_model = str(raw.get("doc_model") or raw.get("model") or "").strip()
    if not doc_model:
        raise ValueError(f"registry entry {key!r}: missing 'doc_model'")
    query_model_raw = raw.get("query_model")
    query_model = str(query_model_raw).strip() if query_model_raw else None
    dim = int(raw.get("dim", 0))
    if dim <= 0:
        raise ValueError(f"registry entry {key!r}: 'dim' must be positive")
    max_length_raw = raw.get("max_length")
    max_length = int(max_length_raw) if max_length_raw is not None else None
    consumed = {
        "backend", "doc_model", "model", "query_model", "dim", "max_length",
        "doc_prefix", "query_prefix", "normalize", "trust_remote_code",
        "license", "notes",
    }
    extras = {k: v for k, v in raw.items() if k not in consumed}
    return EmbeddingModelSpec(
        key=key,
        backend=backend,
        doc_model=doc_model,
        query_model=query_model,
        dim=dim,
        max_length=max_length,
        doc_prefix=str(raw.get("doc_prefix") or ""),
        query_prefix=str(raw.get("query_prefix") or ""),
        normalize=bool(raw.get("normalize", True)),
        trust_remote_code=bool(raw.get("trust_remote_code", False)),
        license=str(raw.get("license") or ""),
        notes=str(raw.get("notes") or "").strip(),
        extras=extras,
    )


def load_registry(path: str | Path | None = None) -> dict[str, EmbeddingModelSpec]:
    """Load the YAML registry and return a ``key -> spec`` dict."""
    registry_path = Path(path) if path else _DEFAULT_REGISTRY_PATH
    if not registry_path.exists():
        raise FileNotFoundError(f"Embedding registry not found: {registry_path}")
    with registry_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Registry must be a mapping, got {type(raw).__name__}")
    return {key: _parse_spec(key, entry) for key, entry in raw.items()}


# ---------------------------------------------------------------------------
# L2 + truncation helpers
# ---------------------------------------------------------------------------


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return (matrix / norms).astype(np.float32)


@dataclass
class TruncationStats:
    """Track how many inputs exceeded the model's context window."""

    total: int = 0
    truncated: int = 0
    max_length: int | None = None

    @property
    def truncation_rate(self) -> float:
        return round(self.truncated / self.total, 4) if self.total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "truncated": self.truncated,
            "truncation_rate": self.truncation_rate,
            "max_length": self.max_length,
        }


# ---------------------------------------------------------------------------
# Backend interface
# ---------------------------------------------------------------------------


class EmbedderProtocol(Protocol):
    dim: int
    spec: EmbeddingModelSpec
    side: str
    truncation: TruncationStats

    def encode_batch(self, texts: list[str]) -> np.ndarray: ...


def _apply_prefix(texts: list[str], prefix: str) -> list[str]:
    if not prefix:
        return texts
    return [prefix + t for t in texts]


# ---------------------------------------------------------------------------
# HuggingFace transformers backend (AutoModel + explicit pooling)
# ---------------------------------------------------------------------------


class HFTransformerEmbedder:
    """Generic ``transformers``-based embedder with explicit pooling.

    Supports ``hf-cls`` (CLS-token) and ``hf-mean`` (attention-masked mean).
    Used by MedCPT (CLS) and any other AutoModel-style checkpoint.
    """

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        side: str = "doc",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if side not in {"doc", "query"}:
            raise ValueError(f"side must be 'doc' or 'query', got {side!r}")

        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=spec.max_length)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        model_id = spec.model_for(side)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=spec.trust_remote_code
        )
        self.model = AutoModel.from_pretrained(
            model_id, trust_remote_code=spec.trust_remote_code
        )
        self.model.to(device)
        self.model.eval()

    def _pool(self, last_hidden: "Any", attention_mask: "Any") -> "Any":
        import torch

        if self.spec.backend == "hf-cls":
            return last_hidden[:, 0, :]
        # hf-mean: masked mean
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        import torch

        texts = _apply_prefix(texts, self.spec.prefix_for(self.side))
        max_len = self.spec.max_length or 512

        # Truncation counter uses the tokenizer without truncation first, then
        # re-encodes with truncation for the actual forward pass. Cheap.
        pre = self.tokenizer(texts, padding=False, truncation=False)
        for ids in pre["input_ids"]:
            self.truncation.total += 1
            if len(ids) > max_len:
                self.truncation.truncated += 1

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        pooled = self._pool(outputs.last_hidden_state, encoded["attention_mask"])
        emb = pooled.cpu().numpy().astype(np.float32)
        return _l2_normalize(emb) if self.spec.normalize else emb


# ---------------------------------------------------------------------------
# sentence-transformers backend
# ---------------------------------------------------------------------------


class SentenceTransformersEmbedder:
    """Wrap ``SentenceTransformer`` with per-side prefix and truncation counting.

    Sentence-Transformers handles its own pooling via the model's config
    (pooling + dense layers shipped with the checkpoint). We layer prefix
    handling and truncation accounting on top.
    """

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        side: str = "doc",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        if side not in {"doc", "query"}:
            raise ValueError(f"side must be 'doc' or 'query', got {side!r}")
        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=spec.max_length)

        if device is None:
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            except ImportError:
                device = "cpu"
        self.device = device

        self._model = SentenceTransformer(
            spec.model_for(side),
            device=device,
            trust_remote_code=spec.trust_remote_code,
        )
        if spec.max_length is not None:
            # Hard-cap tokenizer length for comparability across models.
            self._model.max_seq_length = spec.max_length

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        texts = _apply_prefix(texts, self.spec.prefix_for(self.side))

        tokenizer = getattr(self._model, "tokenizer", None)
        max_len = self.spec.max_length
        if tokenizer is not None and max_len is not None:
            for t in texts:
                self.truncation.total += 1
                ids = tokenizer(t, truncation=False, add_special_tokens=True)["input_ids"]
                if len(ids) > max_len:
                    self.truncation.truncated += 1

        raw = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < self.spec.dim:
            raise ValueError(
                f"Model {self.spec.model_for(self.side)!r} produced dim "
                f"{arr.shape[1]} < registered dim {self.spec.dim}"
            )
        arr = arr[:, : self.spec.dim]
        return _l2_normalize(arr) if self.spec.normalize else arr


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------


class OpenAIEmbedder:
    """OpenAI text-embedding-3 family (Matryoshka dims)."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        side: str = "doc",
        device: str | None = None,  # noqa: ARG002 -- OpenAI is remote
    ) -> None:
        from openai import OpenAI

        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=None)

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY not set -- required for backend 'openai'."
            )
        self._client = OpenAI()

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        texts = _apply_prefix(texts, self.spec.prefix_for(self.side))
        self.truncation.total += len(texts)
        response = self._client.embeddings.create(
            model=self.spec.model_for(self.side),
            input=texts,
            dimensions=self.spec.dim,
        )
        emb = np.array(
            [item.embedding for item in response.data], dtype=np.float32
        )
        return _l2_normalize(emb) if self.spec.normalize else emb


# ---------------------------------------------------------------------------
# Jina v3 / v4
# ---------------------------------------------------------------------------


class JinaV3Embedder:
    """jinaai/jina-embeddings-v3 (task-specific LoRA)."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        side: str = "doc",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=spec.max_length)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self._model = AutoModel.from_pretrained(
            spec.model_for(side),
            trust_remote_code=True,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        )
        self._model.to(device)
        self._model.eval()

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        task = "retrieval.passage" if self.side == "doc" else "retrieval.query"
        out = self._model.encode(texts, task=task)
        if hasattr(out, "cpu"):
            arr = out.cpu().numpy()
        else:
            arr = np.asarray(out)
        arr = arr[:, : self.spec.dim].astype(np.float32)
        # Jina tokeniser is internal; approximate truncation via tokenizer if
        # exposed. We record total only.
        self.truncation.total += len(texts)
        return _l2_normalize(arr) if self.spec.normalize else arr


class JinaV4Embedder:
    """jinaai/jina-embeddings-v4 (4B, GPU-only)."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        side: str = "doc",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=spec.max_length)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self._model = AutoModel.from_pretrained(
            spec.model_for(side),
            trust_remote_code=True,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        )
        self._model.to(device)
        self._model.eval()

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        import torch as _torch

        prompt_name = "passage" if self.side == "doc" else "query"
        out = self._model.encode_text(
            texts=texts, task="retrieval", prompt_name=prompt_name
        )
        if isinstance(out, list):
            # jina-v4 returns a list of per-text CUDA tensors -- stack then move.
            out = _torch.stack([t.detach() for t in out])
        if hasattr(out, "cpu"):
            arr = out.cpu().numpy()
        else:
            arr = np.asarray(out)
        arr = arr[:, : self.spec.dim].astype(np.float32)
        self.truncation.total += len(texts)
        return _l2_normalize(arr) if self.spec.normalize else arr

    def encode_image_batch(self, images: list[Any]) -> np.ndarray:
        """Encode images into the same retrieval vector space as Jina-v4 text."""
        import torch as _torch
        from PIL import Image

        pil_images = []
        for image in images:
            if isinstance(image, (str, Path)):
                with Image.open(image) as img:
                    pil_images.append(img.convert("RGB").copy())
            elif hasattr(image, "convert"):
                pil_images.append(image.convert("RGB"))
            else:
                raise TypeError(
                    "Jina-v4 image embedding expects paths or PIL-like images, "
                    f"got {type(image).__name__}"
                )

        encode_image = getattr(self._model, "encode_image", None)
        if encode_image is not None:
            try:
                out = encode_image(images=pil_images, task="retrieval")
            except TypeError:
                out = encode_image(images=pil_images)
        else:
            out = self._model.encode_images(images=pil_images, task="retrieval")

        if isinstance(out, list):
            out = _torch.stack([t.detach() for t in out])
        if hasattr(out, "cpu"):
            arr = out.cpu().numpy()
        else:
            arr = np.asarray(out)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < self.spec.dim:
            raise ValueError(
                f"Model {self.spec.model_for(self.side)!r} produced image dim "
                f"{arr.shape[1]} < registered dim {self.spec.dim}"
            )
        arr = arr[:, : self.spec.dim].astype(np.float32)
        return _l2_normalize(arr) if self.spec.normalize else arr


# ---------------------------------------------------------------------------
# Remote HTTP backend (hosted inference — GPU server, Modal, etc.)
# ---------------------------------------------------------------------------


class RemoteHTTPEmbedder:
    """Forward ``encode_batch`` to a hosted embedding server.

    The server (see ``scripts/embed_server.py``) owns the heavyweight model
    state. The client sends raw texts and the server returns vectors, so
    prefix + pooling + normalisation happen server-side and stay in lockstep
    with the local backends. The spec is still carried on the client so
    downstream consumers keep reading ``spec.dim``/``spec.license``/etc.
    """

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        *,
        endpoint_url: str,
        side: str = "doc",
        api_key: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        if side not in {"doc", "query"}:
            raise ValueError(f"side must be 'doc' or 'query', got {side!r}")
        if not endpoint_url:
            raise ValueError("endpoint_url is required for RemoteHTTPEmbedder")
        self.spec = spec
        self.side = side
        self.dim = spec.dim
        self.truncation = TruncationStats(max_length=spec.max_length)
        self._endpoint = endpoint_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        import requests

        payload = {
            "model_key": self.spec.key,
            "side": self.side,
            "texts": list(texts),
        }
        resp = requests.post(
            f"{self._endpoint}/embed",
            json=payload,
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        body = resp.json()

        emb = np.asarray(body["embeddings"], dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        if emb.shape[0] != len(texts):
            raise ValueError(
                f"Server returned {emb.shape[0]} embeddings for {len(texts)} texts"
            )
        if emb.shape[1] < self.spec.dim:
            raise ValueError(
                f"Server dim {emb.shape[1]} < spec dim {self.spec.dim} for "
                f"{self.spec.key!r}"
            )
        emb = emb[:, : self.spec.dim]

        trunc = body.get("truncation") or {}
        self.truncation.total += int(trunc.get("total", len(texts)))
        self.truncation.truncated += int(trunc.get("truncated", 0))
        if self.truncation.max_length is None and trunc.get("max_length") is not None:
            self.truncation.max_length = int(trunc["max_length"])
        return emb

    def encode_image_batch(self, images: list[Any]) -> np.ndarray:
        """Forward image embeddings to the hosted embed server."""
        import base64
        from io import BytesIO

        import requests

        def _to_base64(image: Any) -> str:
            if isinstance(image, (str, Path)):
                return base64.b64encode(Path(image).read_bytes()).decode("ascii")
            if hasattr(image, "save"):
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                return base64.b64encode(buffer.getvalue()).decode("ascii")
            raise TypeError(
                "Remote image embedding expects paths or PIL-like images, "
                f"got {type(image).__name__}"
            )

        payload = {
            "model_key": self.spec.key,
            "images_base64": [_to_base64(image) for image in images],
        }
        resp = requests.post(
            f"{self._endpoint}/embed_image",
            json=payload,
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        body = resp.json()

        emb = np.asarray(body["embeddings"], dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        if emb.shape[0] != len(images):
            raise ValueError(
                f"Server returned {emb.shape[0]} image embeddings for {len(images)} images"
            )
        if emb.shape[1] < self.spec.dim:
            raise ValueError(
                f"Server dim {emb.shape[1]} < spec dim {self.spec.dim} for "
                f"{self.spec.key!r}"
            )
        return emb[:, : self.spec.dim]


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def create_embedder(
    spec: EmbeddingModelSpec,
    *,
    side: str = "doc",
    device: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> EmbedderProtocol:
    """Instantiate the backend implementation for a given spec + side.

    When ``remote_endpoint`` is set every backend is routed through
    :class:`RemoteHTTPEmbedder` instead of loading the model locally. The
    server reads the same registry, so client and server stay in sync.
    """
    if remote_endpoint:
        return RemoteHTTPEmbedder(
            spec,
            endpoint_url=remote_endpoint,
            side=side,
            api_key=remote_api_key,
        )
    backend = spec.backend
    if backend in {"hf-cls", "hf-mean"}:
        return HFTransformerEmbedder(spec, side=side, device=device)
    if backend == "sentence-transformers":
        return SentenceTransformersEmbedder(spec, side=side, device=device)
    if backend == "openai":
        return OpenAIEmbedder(spec, side=side, device=device)
    if backend == "jina-v3":
        return JinaV3Embedder(spec, side=side, device=device)
    if backend == "jina-v4":
        return JinaV4Embedder(spec, side=side, device=device)
    raise ValueError(f"Unsupported backend: {backend!r}")


def create_doc_embedder(
    spec: EmbeddingModelSpec,
    *,
    device: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> EmbedderProtocol:
    return create_embedder(
        spec,
        side="doc",
        device=device,
        remote_endpoint=remote_endpoint,
        remote_api_key=remote_api_key,
    )


def create_query_embedder(
    spec: EmbeddingModelSpec,
    *,
    device: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> EmbedderProtocol:
    return create_embedder(
        spec,
        side="query",
        device=device,
        remote_endpoint=remote_endpoint,
        remote_api_key=remote_api_key,
    )


# ---------------------------------------------------------------------------
# Backwards-compat shim
# ---------------------------------------------------------------------------

# Map legacy model names (used by existing CLIs, staged_pipeline, and tests) to
# registry keys so callers do not have to change today.
_LEGACY_ALIASES = {
    "medcpt": "medcpt",
    "text-embedding-3": "openai-small",
    "text-embedding-3-small": "openai-small",
    "text-embedding-3-large": "openai-large",
    "sentence-transformers": "all-mpnet-base-v2",
    "jina-v4": "jina-v4",
    "jina-v3": "jina-v3",
}


def resolve_legacy_name(name: str) -> str:
    """Translate a legacy CLI model name to the registry key (or pass through)."""
    return _LEGACY_ALIASES.get(name, name)
