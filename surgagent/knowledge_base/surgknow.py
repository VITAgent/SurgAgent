"""SurgKnow knowledge base schema and in-memory retrieval backend."""

from __future__ import annotations

import copy
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np

from surgagent.knowledge_base.base import BaseKnowledgeBase

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Vector sizes of the lightweight in-memory backend below (MedCPT text
# encoder, CLIP ViT-H/14 image encoder). The Qdrant-backed SurgWiki index
# uses jina-embeddings-v4 (2048-d) for both spaces instead.
_DENSE_DIM = 768
_IMAGE_DIM = 1024

# Named vector spaces used across the KB. `text` holds the text embedding of
# every chunk; `image` holds the image embedding of table/figure chunks and is
# created only when such embeddings exist.
VECTOR_TEXT = "text"
VECTOR_IMAGE = "image"


class SourceType(str, Enum):
    """The four knowledge sources ``retrieve(source_type=...)`` can select."""

    TEXTBOOK = "textbook"
    GUIDELINE = "guideline"
    TUTORIAL_VIDEO = "tutorial_video"
    CASE_RECORD = "case_record"


class Modality(str, Enum):
    TEXT = "text"
    VIDEO_SEGMENT = "video_segment"
    IMAGE = "image"
    AUDIO_TRANSCRIPT = "audio_transcript"


class KnowledgeType(str, Enum):
    DECLARATIVE = "declarative"
    PROCEDURAL = "procedural"
    CONDITIONAL = "conditional"
    METACOGNITIVE = "metacognitive"


class Granularity(str, Enum):
    BOOK = "book"
    CHAPTER = "chapter"
    SECTION = "section"
    PARAGRAPH = "paragraph"
    CHUNK = "chunk"
    VIDEO_CLIP = "video_clip"
    CASE = "case"


@dataclass
class TextContent:
    raw: str
    html: str = ""


@dataclass
class VideoContent:
    url: str
    start_sec: float
    end_sec: float
    transcript: str = ""
    frame_ids: list[str] = field(default_factory=list)


@dataclass
class CaseContent:
    procedure: str
    phase_sequence: list[str] = field(default_factory=list)
    instrument_log: list[str] = field(default_factory=list)
    outcome: str = ""
    complication_flag: bool = False


ContentObject = TextContent | VideoContent | CaseContent


@dataclass
class KnowledgeUnit:
    # Identity & Provenance
    id: str
    source_type: SourceType
    modality: Modality
    knowledge_type: KnowledgeType
    procedure: list[str]
    phase: list[str]
    granularity: Granularity
    parent_id: Optional[str]
    child_ids: list[str] = field(default_factory=list)

    # Content
    summary: str = ""
    content: Optional[ContentObject] = None
    # Named-vector map; keys are vector-space names (e.g. "text", "image").
    # A unit may carry only the vectors it has been embedded into.
    embedding: dict[str, np.ndarray] = field(
        default_factory=lambda: {VECTOR_TEXT: np.zeros(_DENSE_DIM, dtype=np.float32)}
    )
    image_embedding: np.ndarray = field(
        default_factory=lambda: np.zeros(_IMAGE_DIM, dtype=np.float32)
    )
    keywords: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.content is None and self.modality == Modality.TEXT:
            # Keep text units constructible in lightweight fixtures by deriving text content.
            self.content = TextContent(raw=self.summary, html="")

        if self.content is None:
            raise ValueError(
                f"KnowledgeUnit {self.id}: content must not be None. "
                "Provide a TextContent, VideoContent, or CaseContent."
            )
        if not isinstance(self.embedding, dict):
            raise ValueError(
                f"KnowledgeUnit {self.id}: embedding must be a dict of "
                "named-vector -> np.ndarray."
            )


def make_unit_id() -> str:
    return f"ku_{uuid.uuid4()}"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0:
        return vec
    return vec / norm


def _rescale(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    mn = float(scores.min())
    mx = float(scores.max())
    if mx - mn < 1e-9:
        if mx <= 0:
            return np.zeros_like(scores, dtype=np.float32)
        return np.ones_like(scores, dtype=np.float32)
    return ((scores - mn) / (mx - mn)).astype(np.float32)


def _heuristic_embed(text: str, dim: int = _DENSE_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in _tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:8], "big") % dim
        vec[idx] += 1.0
    return _normalize(vec)


def _to_dense_768(embedding: np.ndarray | list[float] | None) -> np.ndarray:
    if embedding is None:
        return np.zeros(_DENSE_DIM, dtype=np.float32)
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size >= _DENSE_DIM:
        return _normalize(arr[:_DENSE_DIM].copy())
    padded = np.zeros(_DENSE_DIM, dtype=np.float32)
    padded[:arr.size] = arr
    return _normalize(padded)


def _text_vector(unit: KnowledgeUnit) -> np.ndarray:
    """Return the unit's text-space embedding as a 768-dim normalised vector."""
    return _to_dense_768(unit.embedding.get(VECTOR_TEXT))


def _unit_text(unit: KnowledgeUnit) -> str:
    parts = [unit.summary, " ".join(unit.keywords)]
    if isinstance(unit.content, TextContent):
        parts.append(unit.content.raw)
    elif isinstance(unit.content, VideoContent):
        parts.append(unit.content.transcript)
    elif isinstance(unit.content, CaseContent):
        parts.append(unit.content.procedure)
        parts.append(" ".join(unit.content.phase_sequence))
        parts.append(" ".join(unit.content.instrument_log))
        parts.append(unit.content.outcome)
    return " ".join(p for p in parts if p)


def _coerce_enum(enum_cls: type[Enum], value: Any) -> Any:
    if isinstance(value, enum_cls):
        return value
    return enum_cls(value)


class _DenseEncoder:
    def __init__(self, model_name: str = "ncbi/MedCPT-Article-Encoder") -> None:
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._available: bool | None = None  # None = not yet attempted

    def _ensure_model(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self._device)
            self._model.eval()
            logger.info("Text encoder %s loaded on %s", self.model_name, self._device)
            self._available = True
        except ImportError:
            logger.warning(
                "torch/transformers not installed; falling back to heuristic text embeddings. "
                "Install with: pip install 'surgagent[kb]'"
            )
            self._available = False
        return self._available

    def encode_texts(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.zeros((0, _DENSE_DIM), dtype=np.float32)
        if not self._ensure_model():
            return np.vstack([_heuristic_embed(t) for t in texts]).astype(np.float32)
        import torch
        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self._tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._model(**enc)
            vecs = out.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            for i in range(len(vecs)):
                vecs[i] = _normalize(vecs[i])
            all_vecs.append(vecs)
        raw = np.vstack(all_vecs)
        vectors = np.zeros((raw.shape[0], _DENSE_DIM), dtype=np.float32)
        width = min(raw.shape[1], _DENSE_DIM)
        vectors[:, :width] = raw[:, :width]
        return vectors

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]


class _CLIPEncoder:
    """Lazy-loaded CLIP ViT-H/14 vision encoder for image-based retrieval."""

    MODEL_NAME = "ViT-H-14"
    MODEL_PRETRAINED = "laion2b_s32b_b79k"

    def __init__(self) -> None:
        self._model: Any = None
        self._preprocess: Any = None
        self._device: str = "cpu"

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "open-clip-torch is required for image retrieval. "
                "Install it with: pip install open-clip-torch"
            ) from exc
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            self.MODEL_NAME, pretrained=self.MODEL_PRETRAINED
        )
        self._model = self._model.to(self._device)
        self._model.eval()
        logger.info("CLIP %s encoder loaded on %s", self.MODEL_NAME, self._device)

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        """Return a 1024-dim L2-normalised float32 embedding for one image file."""
        self._ensure_model()
        import torch
        from PIL import Image  # type: ignore[import-untyped]

        image = Image.open(image_path).convert("RGB")
        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        with torch.no_grad():
            features = self._model.encode_image(tensor)
        vec = features.squeeze(0).cpu().numpy().astype(np.float32)
        return _normalize(vec)

    def encode_images_batch(
        self, image_paths: list[str | Path], batch_size: int = 32
    ) -> np.ndarray:
        """Return (N, 1024) L2-normalised float32 embeddings for a list of image files."""
        self._ensure_model()
        import torch
        from PIL import Image  # type: ignore[import-untyped]

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    tensors.append(self._preprocess(img))
                except Exception:
                    logger.warning("CLIPEncoder: could not load image %s, using zeros.", p)
                    tensors.append(torch.zeros(3, 224, 224))
            batch = torch.stack(tensors).to(self._device)
            with torch.no_grad():
                features = self._model.encode_image(batch)
            vecs = features.cpu().numpy().astype(np.float32)
            for i in range(vecs.shape[0]):
                vecs[i] = _normalize(vecs[i])
            all_vecs.append(vecs)
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, _IMAGE_DIM), dtype=np.float32)


class _SparseIndex:
    def __init__(self, corpus_tokens: list[list[str]]) -> None:
        self._tokens = corpus_tokens
        self._use_lib = False
        self._bm25: Any = None
        if not corpus_tokens:
            return
        try:
            from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

            self._bm25 = BM25Okapi(corpus_tokens)
            self._use_lib = True
        except ImportError:
            self._use_lib = False
            logger.warning("rank-bm25 not installed; falling back to token-overlap sparse score.")

    def score(self, query: str) -> np.ndarray:
        if not self._tokens:
            return np.zeros(0, dtype=np.float32)
        q_tokens = _tokenize(query)
        if self._use_lib:
            scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
            if np.any(scores):
                return scores
            overlap_scores = self._overlap_score(q_tokens)
            if np.any(overlap_scores):
                return overlap_scores
            return scores
        return self._overlap_score(q_tokens)

    def _overlap_score(self, q_tokens: list[str]) -> np.ndarray:
        q_set = set(q_tokens)
        scores = np.zeros(len(self._tokens), dtype=np.float32)
        for i, tokens in enumerate(self._tokens):
            if not tokens:
                continue
            overlap = sum(1 for t in tokens if t in q_set)
            scores[i] = overlap / float(len(tokens))
        return scores


class KnowledgeBase(BaseKnowledgeBase):
    """In-memory KnowledgeBase with hybrid dense + sparse retrieval."""

    def setup(self) -> None:
        self.alpha = float(self.config.get("alpha", 0.7))
        self.embed_model = str(
            self.config.get("embed_model", "ncbi/MedCPT-Article-Encoder")
        )
        self._encoder = _DenseEncoder(self.embed_model)
        self._units: list[KnowledgeUnit] = []
        self._by_id: dict[str, KnowledgeUnit] = {}
        self._dense_matrix = np.zeros((0, _DENSE_DIM), dtype=np.float32)
        self._dense_image_matrix = np.zeros((0, _IMAGE_DIM), dtype=np.float32)
        self._image_unit_indices: list[int] = []
        self._image_encoder: _CLIPEncoder | None = None
        self._sparse_tokens: list[list[str]] = []
        self._sparse_index = _SparseIndex([])

        seed_units = self.config.get("units")
        if seed_units is None:
            seed_units = []

        for unit in seed_units:
            self._add_unit(unit, reindex=False)
        self.reindex(scope="all")

    def reset(self) -> None:
        return None

    def query(self, query: str, top_k: int = 1, **kwargs: Any) -> str | None:
        results = self.search(query, top_k=top_k, return_level="summary", **kwargs)
        if not results:
            return None
        return results[0].summary

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        return_level: str = "summary",
        query_image: str | Path | None = None,
    ) -> list[KnowledgeUnit]:
        if return_level not in {"summary", "full"}:
            raise ValueError("return_level must be 'summary' or 'full'")
        if top_k <= 0 or not self._units:
            return []

        candidate_idxs = [
            i for i, unit in enumerate(self._units) if self._passes_filters(unit, filters)
        ]
        if not candidate_idxs:
            return []

        n = len(self._units)
        use_image = query_image is not None and self._dense_image_matrix.shape[0] > 0

        # --- Text + sparse scores (always computed when query is non-empty) ---
        text_scores_all = np.zeros(n, dtype=np.float32)
        sparse_scores_all = np.zeros(n, dtype=np.float32)
        if query:
            q_vec = self._encoder.encode_one(query)
            text_scores_all = self._dense_matrix @ q_vec
            sparse_scores_all = self._sparse_index.score(query)

        # --- Image scores (only when query_image provided) ---
        image_scores_all = np.zeros(n, dtype=np.float32)
        if use_image:
            if self._image_encoder is None:
                self._image_encoder = _CLIPEncoder()
            q_img_vec = self._image_encoder.encode_image(query_image)
            img_sims = self._dense_image_matrix @ q_img_vec
            for sim, global_i in zip(img_sims, self._image_unit_indices):
                image_scores_all[global_i] = float(sim)

        # --- Hybrid blend ---
        text_c = text_scores_all[candidate_idxs]
        sparse_c = sparse_scores_all[candidate_idxs]
        image_c = image_scores_all[candidate_idxs]

        text_scaled = _rescale(text_c)
        sparse_scaled = _rescale(sparse_c)
        image_scaled = _rescale(image_c)

        if use_image and query:
            # text + image query: equal weight between modalities, sparse as tiebreaker
            hybrid = 0.4 * text_scaled + 0.4 * image_scaled + 0.2 * sparse_scaled
        elif use_image:
            # image-only query
            hybrid = 0.8 * image_scaled + 0.2 * sparse_scaled
        else:
            # text-only query (original behaviour)
            hybrid = self.alpha * text_scaled + (1.0 - self.alpha) * sparse_scaled

        ranked_local = np.argsort(hybrid)[::-1]
        results: list[KnowledgeUnit] = []
        for local_idx in ranked_local[:top_k]:
            global_idx = candidate_idxs[int(local_idx)]
            unit = self._units[global_idx]
            if return_level == "full" and unit.content is None:
                raise RuntimeError(
                    f"search(return_level='full'): unit {unit.id} has no content."
                )
            returned = self._clone_unit(unit, return_level)
            setattr(returned, "relevance_score", float(hybrid[local_idx]))
            results.append(returned)
        return results

    def get(self, unit_id: str) -> KnowledgeUnit:
        try:
            unit = copy.deepcopy(self._by_id[unit_id])
        except KeyError as exc:
            raise KeyError(f"Unknown unit_id: {unit_id}") from exc
        if unit.content is None:
            raise RuntimeError(
                f"get({unit_id}): stored unit has no content. "
                "KB integrity violated — re-ingest this unit."
            )
        return unit

    def get_batch(self, ids: list[str]) -> list[KnowledgeUnit]:
        return [copy.deepcopy(self._by_id[uid]) for uid in ids if uid in self._by_id]

    def get_parent(self, unit_id: str) -> KnowledgeUnit | None:
        unit = self._by_id.get(unit_id)
        if unit is None or unit.parent_id is None:
            return None
        parent = self._by_id.get(unit.parent_id)
        return copy.deepcopy(parent) if parent is not None else None

    def get_children(self, unit_id: str, depth: int = 1) -> list[KnowledgeUnit]:
        if depth <= 0:
            return []
        unit = self._by_id.get(unit_id)
        if unit is None:
            return []
        collected: list[KnowledgeUnit] = []
        queue: list[tuple[str, int]] = [(cid, 1) for cid in unit.child_ids]
        while queue:
            child_id, d = queue.pop(0)
            child = self._by_id.get(child_id)
            if child is None:
                continue
            collected.append(copy.deepcopy(child))
            if d < depth:
                queue.extend((cid, d + 1) for cid in child.child_ids)
        return collected

    def add(self, unit: KnowledgeUnit) -> None:
        self._add_unit(unit, reindex=False)
        self.reindex(scope="all")

    def ingest(
        self,
        source_path: str | Path,
        source_type: str | SourceType,
        metadata: dict[str, Any] | None,
        auto_segment: bool = True,
        auto_classify: bool = True,
    ) -> list[str]:
        del auto_segment, auto_classify
        raise NotImplementedError(
            "Legacy ingest pipeline removed. Use the staged pipeline "
            "(run_stage1_classification → run_stage5_metadata_embedding) instead."
        )
        for unit in units:
            self._add_unit(unit, reindex=False)
        self.reindex(scope="all")
        return [unit.id for unit in units]

    def reindex(self, scope: str = "all") -> None:
        if scope not in {"all", "dense", "sparse"}:
            raise ValueError("scope must be one of: all, dense, sparse")

        if scope in {"all", "dense"}:
            vectors = []
            for unit in self._units:
                dense = _text_vector(unit)
                if not np.any(dense):
                    dense = self._encoder.encode_one(_unit_text(unit))
                dense = _normalize(dense)
                vectors.append(dense)
                unit.embedding[VECTOR_TEXT] = dense
            self._dense_matrix = (
                np.vstack(vectors).astype(np.float32)
                if vectors
                else np.zeros((0, _DENSE_DIM), dtype=np.float32)
            )

            image_vecs: list[np.ndarray] = []
            image_idxs: list[int] = []
            for i, unit in enumerate(self._units):
                img_vec = unit.image_embedding[:_IMAGE_DIM].astype(np.float32)
                if np.any(img_vec):
                    image_vecs.append(_normalize(img_vec))
                    image_idxs.append(i)
            self._image_unit_indices = image_idxs
            self._dense_image_matrix = (
                np.vstack(image_vecs).astype(np.float32)
                if image_vecs
                else np.zeros((0, _IMAGE_DIM), dtype=np.float32)
            )

        if scope in {"all", "sparse"}:
            self._sparse_tokens = []
            for unit in self._units:
                joined = " ".join(unit.keywords + _tokenize(unit.summary))
                self._sparse_tokens.append(_tokenize(joined))
            self._sparse_index = _SparseIndex(self._sparse_tokens)

    def get_split(self, procedure: str, role: str) -> list[KnowledgeUnit]:
        del role
        return [
            copy.deepcopy(u)
            for u in self._units
            if procedure in u.procedure
        ]

    def close(self) -> None:
        return None

    def _add_unit(self, unit: KnowledgeUnit, reindex: bool) -> None:
        if not unit.id:
            unit.id = make_unit_id()
        unit.source_type = _coerce_enum(SourceType, unit.source_type)
        unit.modality = _coerce_enum(Modality, unit.modality)
        unit.knowledge_type = _coerce_enum(KnowledgeType, unit.knowledge_type)
        unit.granularity = _coerce_enum(Granularity, unit.granularity)
        unit.procedure = list(unit.procedure or [])
        unit.phase = list(unit.phase or [])
        unit.keywords = list(unit.keywords or [])
        if unit.id in self._by_id:
            existing_idx = next(i for i, u in enumerate(self._units) if u.id == unit.id)
            self._units[existing_idx] = copy.deepcopy(unit)
        else:
            self._units.append(copy.deepcopy(unit))
        self._by_id = {u.id: u for u in self._units}

        # Keep parent/children links consistent when possible.
        if unit.parent_id and unit.parent_id in self._by_id:
            parent = self._by_id[unit.parent_id]
            if unit.id not in parent.child_ids:
                parent.child_ids.append(unit.id)

        if reindex:
            self.reindex(scope="all")

    def _clone_unit(self, unit: KnowledgeUnit, return_level: str) -> KnowledgeUnit:
        cloned = copy.deepcopy(unit)
        if return_level == "summary":
            cloned.content = None
        return cloned

    @staticmethod
    def _passes_filters(unit: KnowledgeUnit, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key, value in filters.items():
            if key == "procedure" and not _contains_any(unit.procedure, value):
                return False
            if key == "phase" and not _contains_any(unit.phase, value):
                return False
            if key == "source_type" and not _equals_any(unit.source_type.value, value):
                return False
            if key == "knowledge_type" and not _equals_any(unit.knowledge_type.value, value):
                return False
            if key == "modality" and not _equals_any(unit.modality.value, value):
                return False
            if key == "granularity" and not _equals_any(unit.granularity.value, value):
                return False
            if key == "min_quality":
                quality = float(getattr(unit, "quality", 1.0))
                if quality < float(value):
                    return False
            # Unknown keys are ignored by design.
        return True


def _contains_any(values: list[str], expected: Any) -> bool:
    if isinstance(expected, (list, tuple, set, frozenset)):
        expected_set = {str(v) for v in expected}
        return any(v in expected_set for v in values)
    return str(expected) in values


def _equals_any(value: str, expected: Any) -> bool:
    if isinstance(expected, Enum):
        return value == expected.value
    if isinstance(expected, (list, tuple, set, frozenset)):
        normalized = {
            e.value if isinstance(e, Enum) else str(e)
            for e in expected
        }
        return value in normalized
    return value == str(expected)


# Backward-compatible alias used across the codebase.
SurgKnowKB = KnowledgeBase


__all__ = [
    "SourceType",
    "Modality",
    "KnowledgeType",
    "Granularity",
    "TextContent",
    "VideoContent",
    "CaseContent",
    "ContentObject",
    "KnowledgeUnit",
    "KnowledgeBase",
    "SurgKnowKB",
    "make_unit_id",
]
