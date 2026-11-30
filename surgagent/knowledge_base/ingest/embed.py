"""Embed KB chunks using text models with optional visual image embeddings.

Reads page_items.jsonl from the chunking step and produces:
    - embeddings.npy  (N x dim float32 matrix)
    - item_ids.json   (list of item_id strings, aligned with embeddings rows)

Text model selection is driven by the YAML registry at
``configs/kb/embedding_models.yaml`` (see
``surgagent.knowledge_base.ingest.embed_registry``). Any registry key is a
valid ``--model`` argument. Legacy names (``medcpt``, ``text-embedding-3``,
``sentence-transformers``, ``jina-v4``) are resolved to their current
registry equivalents for backwards compatibility.

Optional visual-image model:
    jina-v4             Jina-v4 image embeddings in the same space as text
    colpali             Legacy ColPali sidecar, pooled to one vector per image

Usage:
    # Default: MedCPT (local, no API key needed)
    python -m surgagent.knowledge_base.ingest.embed

    # Any key from configs/kb/embedding_models.yaml
    python -m surgagent.knowledge_base.ingest.embed --model bge-large-en-v1.5

    # Custom registry file
    python -m surgagent.knowledge_base.ingest.embed \\
        --model my-model --model-config path/to/registry.yaml

    # Stable table embeddings from caption/header-focused text
    python -m surgagent.knowledge_base.ingest.embed --table-text-mode caption-first

    # Add Jina-v4 table/figure image embeddings (sidecar files)
    python -m surgagent.knowledge_base.ingest.embed --table-image-model jina-v4

Notes:
    - Embeddings are stored as float32 (Qdrant cosine-normalized dense vectors)
    - All vectors are L2-normalised before storage
    - Figure chunks are text-embedded via caption/context
    - Visual image embeddings are saved to sidecar artifacts when enabled:
      ``image_embeddings.npy`` + ``image_item_ids.json``
    - Truncation counts per model are written to ``embedding_meta.json`` so
      cross-model R@k differences are interpretable (#83).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from surgagent.knowledge_base.ingest._paths import resolve_pipeline_path


def _load_items(input_path: str) -> list[dict]:
    """Load page items from JSONL."""
    path = resolve_pipeline_path(input_path)
    items = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise each row of a matrix."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return (matrix / norms).astype(np.float32)


_TABLE_CAPTION_RE = re.compile(
    r"^(?:table|tab\.?)\s*(?:[A-Z]\s*)?\d+[A-Za-z]?(?:\s*[:.\-)]|\s+)",
    re.IGNORECASE,
)
_TABLE_TEXT_MODES = ("legacy", "caption-first")
VISUAL_IMAGE_ELEMENT_TYPES = {"table", "figure"}
FIGURE_CAPTION_RE = re.compile(
    r"^\s*(?:fig(?:ure)?\.?\s*\d+[A-Za-z]?|panel\s+[A-Z]|supplementary\s+fig)",
    re.IGNORECASE,
)
MIN_FIGURE_IMAGE_PIXELS = 100 * 100
MAX_FIGURE_ASPECT_RATIO = 5.0


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_markdown_separator_row(row: list[str]) -> bool:
    return bool(row) and all(cell and set(cell) <= {"-", ":", " "} for cell in row)


def _extract_table_caption(item: dict) -> str:
    caption = _normalize_space(str(item.get("caption") or item.get("table_caption") or ""))
    if caption:
        return caption

    text = str(item.get("text") or "")
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    # Prefer explicit "Table N ..." pattern in the first few lines.
    for line in lines[:3]:
        normalized = _normalize_space(line)
        if _TABLE_CAPTION_RE.match(normalized):
            return normalized

    return ""


def _extract_table_headers(markdown: str) -> list[str]:
    if not markdown:
        return []
    lines = [line for line in markdown.splitlines() if line.strip()]
    rows = [_split_markdown_row(line) for line in lines]
    rows = [row for row in rows if row]
    if len(rows) < 2:
        return []
    if not _is_markdown_separator_row(rows[1]):
        return []
    return [_normalize_space(cell) for cell in rows[0] if _normalize_space(cell)]


def _build_caption_first_table_text(item: dict) -> str:
    """Deterministic, low-noise table text representation for embedding."""
    parts: list[str] = []
    title = _normalize_space(str(item.get("title") or ""))
    if title:
        parts.append(f"Document: {title}")

    section = _normalize_space(str(item.get("section_heading") or ""))
    if section:
        parts.append(f"Section: {section}")

    caption = _extract_table_caption(item)
    if caption:
        parts.append(f"Table caption: {caption}")

    headers = _extract_table_headers(str(item.get("table_markdown") or ""))
    if headers:
        parts.append(f"Columns: {', '.join(headers[:12])}")

    # Mentions from surrounding prose (#81): verbatim sentences that cite this
    # table by label.  Populated by ingest.table_mentions; absent for tables
    # with no narrative reference.
    mentions = item.get("mentions")
    if isinstance(mentions, list) and mentions:
        joined = " ".join(str(m).strip() for m in mentions if str(m).strip())
        if joined:
            parts.append(f"Referenced as: {joined}")

    # Final fallback for caption-less tables: keep a short, deterministic text
    # snippet so every item remains embeddable.
    if not parts:
        fallback = _normalize_space(str(item.get("text") or ""))
        if fallback:
            parts.append(fallback[:400])

    return "\n".join(parts) if parts else "(table)"


def _build_figure_embedding_text(item: dict) -> str:
    """Deterministic figure text representation: caption + section + references."""
    parts: list[str] = []
    title = _normalize_space(str(item.get("title") or ""))
    if title:
        parts.append(f"Document: {title}")

    section = _normalize_space(str(item.get("section_heading") or ""))
    if section:
        parts.append(f"Section: {section}")

    caption = _normalize_space(str(item.get("caption") or ""))
    if caption:
        parts.append(f"Figure caption: {caption}")

    mentions = item.get("mentions")
    if isinstance(mentions, list) and mentions:
        joined = " ".join(str(m).strip() for m in mentions if str(m).strip())
        if joined:
            parts.append(f"Referenced as: {joined}")
    elif item.get("description"):
        parts.append(f"Referenced as: {_normalize_space(str(item.get('description')))}")

    fallback = _normalize_space(str(item.get("text") or ""))
    if fallback and fallback != caption:
        parts.append(fallback[:600])

    return "\n".join(parts) if parts else "(figure)"


def _build_embedding_text(item: dict, table_text_mode: str) -> str:
    element_type = str(item.get("element_type") or "text")
    if element_type == "figure":
        return _build_figure_embedding_text(item)
    if element_type != "table" or table_text_mode == "legacy":
        text = str(item.get("text") or "")
        if not text.strip() and element_type in {"figure", "plot"}:
            text = str(item.get("caption") or "")
        if not text.strip() and element_type == "case":
            parts = [
                _normalize_space(str(item.get("caption") or "")),
                _normalize_space(str(item.get("title") or "")),
                _normalize_space(str(item.get("section_heading") or "")),
            ]
            text = "\n".join(part for part in parts if part)
        # Prepend heading breadcrumb for text/list/formula chunks so knowledge-
        # need queries land closer to chunks whose raw content uses
        # document-internal phrasing (see issue #80).  Tables/figures/cases are
        # handled by their dedicated text builders above, which already include
        # section context explicitly.
        if text.strip() and element_type in {"text", "list", "formula"}:
            from surgagent.knowledge_base.ingest.chunk import make_chunk_text  # noqa: PLC0415

            breadcrumb = item.get("breadcrumb") or item.get("section_path") or []
            text = make_chunk_text(breadcrumb, text)
        return text if text.strip() else "(empty)"

    table_text = _build_caption_first_table_text(item)
    return table_text if table_text.strip() else "(table)"


# ---------------------------------------------------------------------------
# MedCPT (domain-adapted biomedical embeddings)
# ---------------------------------------------------------------------------


class MedCPTEmbedder:
    """Domain-adapted biomedical embedder using ncbi/MedCPT-Article-Encoder.

    768-dim, local, no API key needed. Requires ``transformers`` and ``torch``.
    """

    MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.dim = 768

        print(f"Loading {self.MODEL_NAME} on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModel.from_pretrained(self.MODEL_NAME)
        self.model.to(device)
        self.model.eval()
        print("Model loaded.")

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode texts via [CLS] token pooling. Returns (N, 768) float32."""
        import torch

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        # CLS token embedding
        emb = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
        return _l2_normalize(emb)


# ---------------------------------------------------------------------------
# OpenAI text-embedding-3-small
# ---------------------------------------------------------------------------


class OpenAIEmbedder:
    """OpenAI text-embedding-3-small (1536-dim, API-based).

    Requires ``openai`` package and ``OPENAI_API_KEY`` environment variable.
    """

    MODEL_NAME = "text-embedding-3-small"

    def __init__(self, dim: int = 1536):
        from openai import OpenAI

        self.client = OpenAI()
        self.dim = dim
        print(f"Using OpenAI {self.MODEL_NAME} (dim={dim})")

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode texts via OpenAI API. Returns (N, dim) float32."""
        response = self.client.embeddings.create(
            model=self.MODEL_NAME,
            input=texts,
            dimensions=self.dim,
        )
        emb = np.array(
            [item.embedding for item in response.data],
            dtype=np.float32,
        )
        return _l2_normalize(emb)


# ---------------------------------------------------------------------------
# Jina Embeddings v4
# ---------------------------------------------------------------------------


class JinaV4Embedder:
    """Wrapper for jinaai/jina-embeddings-v4 via transformers.

    4B params, requires GPU with >= 12GB VRAM. Supports Matryoshka dimensions.
    """

    def __init__(self, dim: int = 2048, device: str | None = None):
        import torch
        from transformers import AutoModel

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.dim = dim

        print(f"Loading jina-embeddings-v4 on {device} ...")
        self.model = AutoModel.from_pretrained(
            "jinaai/jina-embeddings-v4",
            trust_remote_code=True,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        )
        self.model.to(device)
        self.model.eval()
        print("Model loaded.")

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts as retrieval passages. Returns (N, dim) float32."""
        embeddings = self.model.encode_text(
            texts=texts,
            task="retrieval",
            prompt_name="passage",
        )
        if hasattr(embeddings, "numpy"):
            emb = embeddings.cpu().numpy()
        else:
            emb = np.array(embeddings)
        emb = emb[:, :self.dim].astype(np.float32)
        return _l2_normalize(emb)


# ---------------------------------------------------------------------------
# Sentence-Transformers fallback
# ---------------------------------------------------------------------------


class SentenceTransformerEmbedder:
    """Fallback embedder using sentence-transformers (small, local, CPU-friendly)."""

    def __init__(self, model_name: str = "all-mpnet-base-v2", device: str | None = None):
        from surgagent.knowledge_base.surgknow import _DenseEncoder

        self.dim = 768
        model_ref = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        print(f"Loading {model_ref} ...")
        self._encoder = _DenseEncoder(model_ref)
        if self._encoder._ensure_model():
            print("Model loaded.")
        else:
            print("Falling back to heuristic dense vectors for offline embedding.")

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts. Returns (N, 768) float32."""
        return self._encoder.encode_texts(texts).astype(np.float32)


# ---------------------------------------------------------------------------
# ColPali visual-image embedding (optional sidecar)
# ---------------------------------------------------------------------------


class ColPaliTableEmbedder:
    """Embed table/figure images with ColPali and pool to one vector per image.

    ColPali is natively multi-vector (late interaction). This embedder keeps the
    pipeline compatible by mean-pooling token/patch embeddings into one vector.
    """

    def __init__(
        self,
        model_name: str = "vidore/colpali-v1.3",
        device: str | None = None,
        pooling: str = "mean",
    ):
        import torch

        if pooling != "mean":
            raise ValueError("Only pooling='mean' is currently supported for ColPali.")

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.pooling = pooling
        self.device = device
        self.model_name = model_name

        try:
            from colpali_engine.models import ColPali, ColPaliProcessor
        except Exception as exc:
            raise ImportError(
                "ColPali support requires 'colpali-engine'. "
                "Install it with: pip install colpali-engine"
            ) from exc

        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        print(f"Loading ColPali model {model_name} on {device} ...")
        self.model = ColPali.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
        ).eval()
        self.processor = ColPaliProcessor.from_pretrained(model_name)
        self.dim: int | None = None
        print("ColPali model loaded.")

    def _batch_to_device(self, batch: dict) -> dict:
        import torch

        moved: dict = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved

    @staticmethod
    def _pool_outputs(outputs: object) -> np.ndarray:
        import torch

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        if isinstance(outputs, torch.Tensor):
            if outputs.ndim == 2:
                pooled = outputs
            elif outputs.ndim == 3:
                pooled = outputs.mean(dim=1)
            else:
                raise ValueError(f"Unexpected ColPali output tensor rank: {outputs.ndim}")
            return pooled.detach().float().cpu().numpy().astype(np.float32)

        if isinstance(outputs, list):
            pooled_rows: list[np.ndarray] = []
            for row in outputs:
                if not isinstance(row, torch.Tensor):
                    raise ValueError("Unexpected ColPali list output element type.")
                if row.ndim == 1:
                    pooled_rows.append(row.detach().float().cpu().numpy().astype(np.float32))
                else:
                    pooled_rows.append(row.mean(dim=0).detach().float().cpu().numpy().astype(np.float32))
            return np.vstack(pooled_rows).astype(np.float32)

        raise ValueError("Unsupported ColPali output type for pooling.")

    def encode_image_batch(self, image_paths: list[Path]) -> np.ndarray:
        """Encode a batch of image paths. Returns (N, dim) float32."""
        import torch
        from PIL import Image

        images = []
        for path in image_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        batch_images = self.processor.process_images(images)
        if not isinstance(batch_images, dict):
            raise ValueError("Unexpected processor output for ColPali process_images.")
        batch_images = self._batch_to_device(batch_images)

        with torch.no_grad():
            outputs = self.model(**batch_images)

        pooled = self._pool_outputs(outputs)
        pooled = _l2_normalize(pooled)
        self.dim = int(pooled.shape[1])
        return pooled


AVAILABLE_TABLE_IMAGE_MODELS = ("none", "jina-v4", "colpali")


def _resolve_item_image_path(item: dict, input_path: str) -> Path | None:
    image_path = str(item.get("image_path") or "").strip()
    if not image_path:
        return None

    raw = Path(image_path)
    if raw.is_absolute():
        return raw if raw.exists() else None

    items_file = resolve_pipeline_path(input_path)
    relative_to_items = items_file.parent / raw
    if relative_to_items.exists():
        return relative_to_items

    data_resolved = resolve_pipeline_path(image_path)
    if data_resolved.exists():
        return data_resolved

    return None


def _looks_like_figure_caption(caption: str | None) -> bool:
    value = _normalize_space(str(caption or ""))
    return len(value) >= 10 and bool(FIGURE_CAPTION_RE.match(value))


def _image_size_ok_for_figure(path: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as img:
            width, height = img.size
    except Exception:
        return False
    if width * height < MIN_FIGURE_IMAGE_PIXELS:
        return False
    short = max(1, min(width, height))
    long = max(width, height)
    return (long / short) <= MAX_FIGURE_ASPECT_RATIO


def _is_visual_image_candidate(item: dict, image_path: Path) -> bool:
    element_type = str(item.get("element_type") or "").strip().lower()
    if element_type == "table":
        return True
    if element_type != "figure":
        return False
    if not _looks_like_figure_caption(item.get("caption")):
        return False
    return _image_size_ok_for_figure(image_path)


def _collect_visual_image_candidates(
    *, items: list[dict], input_path: str
) -> tuple[list[str], list[Path], list[str]]:
    visual_ids: list[str] = []
    visual_image_paths: list[Path] = []
    visual_element_types: list[str] = []

    for item in items:
        element_type = str(item.get("element_type") or "").strip().lower()
        if element_type not in VISUAL_IMAGE_ELEMENT_TYPES:
            continue
        item_id = str(item.get("item_id") or item.get("id") or "").strip()
        if not item_id:
            continue
        resolved = _resolve_item_image_path(item, input_path=input_path)
        if resolved is None:
            continue
        if not _is_visual_image_candidate(item, resolved):
            continue
        visual_ids.append(item_id)
        visual_image_paths.append(resolved)
        visual_element_types.append(element_type)

    return visual_ids, visual_image_paths, visual_element_types


def _empty_visual_image_meta(
    *, model: str, model_name: str, output_dir: str, note: str
) -> dict[str, object]:
    out_dir = resolve_pipeline_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "image_embedding_meta.json"
    meta = {
        "model": model,
        "model_name": model_name,
        "num_items": 0,
        "embedding_shape": [0, 0],
        "by_element_type": {},
        "note": note,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return {
        "num_items": 0,
        "embedding_dim": 0,
        "embeddings_path": None,
        "item_ids_path": None,
        "meta_path": str(meta_path),
        "by_element_type": {},
    }


def _write_visual_image_sidecars(
    *,
    output_dir: str,
    model: str,
    model_name: str,
    visual_ids: list[str],
    visual_element_types: list[str],
    matrix: np.ndarray,
    elapsed_seconds: float,
) -> dict[str, object]:
    out_dir = resolve_pipeline_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "image_embeddings.npy"
    ids_path = out_dir / "image_item_ids.json"
    meta_path = out_dir / "image_embedding_meta.json"

    matrix = matrix.astype(np.float32)
    np.save(str(emb_path), matrix)
    with ids_path.open("w", encoding="utf-8") as fh:
        json.dump(visual_ids, fh)

    by_element_type = {
        element_type: visual_element_types.count(element_type)
        for element_type in sorted(set(visual_element_types))
    }
    meta = {
        "model": model,
        "model_name": model_name,
        "num_items": len(visual_ids),
        "embedding_shape": list(matrix.shape),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "by_element_type": by_element_type,
        "figure_filter": {
            "caption_pattern": FIGURE_CAPTION_RE.pattern,
            "min_pixels": MIN_FIGURE_IMAGE_PIXELS,
            "max_aspect_ratio": MAX_FIGURE_ASPECT_RATIO,
        },
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    table_indices = [idx for idx, value in enumerate(visual_element_types) if value == "table"]
    if table_indices:
        table_matrix = matrix[table_indices]
        table_ids = [visual_ids[idx] for idx in table_indices]
        table_emb_path = out_dir / "table_image_embeddings.npy"
        table_ids_path = out_dir / "table_image_item_ids.json"
        table_meta_path = out_dir / "table_image_embedding_meta.json"
        np.save(str(table_emb_path), table_matrix)
        with table_ids_path.open("w", encoding="utf-8") as fh:
            json.dump(table_ids, fh)
        with table_meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model": model,
                    "model_name": model_name,
                    "num_items": len(table_ids),
                    "embedding_shape": list(table_matrix.shape),
                    "source": str(emb_path),
                },
                fh,
                indent=2,
            )

    return {
        "num_items": len(visual_ids),
        "embedding_dim": int(matrix.shape[1]),
        "embeddings_path": str(emb_path),
        "item_ids_path": str(ids_path),
        "meta_path": str(meta_path),
        "by_element_type": by_element_type,
    }


def _embed_visual_images_jina_v4(
    *,
    items: list[dict],
    input_path: str,
    output_dir: str,
    batch_size: int,
    device: str | None,
    model_config: str | None,
    remote_endpoint: str | None,
    remote_api_key: str | None,
) -> dict[str, object]:
    visual_ids, visual_image_paths, visual_element_types = _collect_visual_image_candidates(
        items=items,
        input_path=input_path,
    )
    if not visual_ids:
        return _empty_visual_image_meta(
            model="jina-v4",
            model_name="jina-v4",
            output_dir=output_dir,
            note="No eligible table/figure image_path entries found.",
        )

    embedder = create_embedder(
        model="jina-v4",
        device=device,
        model_config=model_config,
        remote_endpoint=remote_endpoint,
        remote_api_key=remote_api_key,
    )
    encode_image_batch = getattr(embedder, "encode_image_batch", None)
    if encode_image_batch is None:
        raise RuntimeError("Selected Jina-v4 embedder does not support image embedding.")

    all_embeddings: list[np.ndarray] = []
    total_batches = (len(visual_image_paths) + batch_size - 1) // batch_size
    start_time = time.time()
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(visual_image_paths))
        emb = encode_image_batch(visual_image_paths[start:end])
        all_embeddings.append(np.asarray(emb, dtype=np.float32))
        if (batch_idx + 1) % 10 == 0 or batch_idx == total_batches - 1:
            elapsed = time.time() - start_time
            done = end
            rate = done / elapsed if elapsed > 0 else 0.0
            print(
                f"  Jina-v4 image batch {batch_idx + 1}/{total_batches} "
                f"({done}/{len(visual_image_paths)}) {rate:.1f} imgs/s"
            )

    return _write_visual_image_sidecars(
        output_dir=output_dir,
        model="jina-v4",
        model_name=getattr(getattr(embedder, "spec", None), "doc_model", "jina-v4"),
        visual_ids=visual_ids,
        visual_element_types=visual_element_types,
        matrix=np.vstack(all_embeddings),
        elapsed_seconds=time.time() - start_time,
    )


def _embed_table_images_colpali(
    *,
    items: list[dict],
    input_path: str,
    output_dir: str,
    model_name: str,
    batch_size: int,
    device: str | None,
) -> dict[str, object]:
    """Embed eligible table/figure images with ColPali and write sidecar artifacts.

    Generic sidecars (`image_embeddings.npy`, `image_item_ids.json`) drive the
    Qdrant `image` named vector. Table-only sidecars are still emitted for
    compatibility with earlier #75/#84 scripts.
    """
    visual_ids: list[str] = []
    visual_image_paths: list[Path] = []
    visual_element_types: list[str] = []

    for item in items:
        element_type = str(item.get("element_type") or "").strip().lower()
        if element_type not in VISUAL_IMAGE_ELEMENT_TYPES:
            continue
        item_id = str(item.get("item_id") or item.get("id") or "").strip()
        if not item_id:
            continue
        resolved = _resolve_item_image_path(item, input_path=input_path)
        if resolved is None:
            continue
        if not _is_visual_image_candidate(item, resolved):
            continue
        visual_ids.append(item_id)
        visual_image_paths.append(resolved)
        visual_element_types.append(element_type)

    out_dir = resolve_pipeline_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "image_embeddings.npy"
    ids_path = out_dir / "image_item_ids.json"
    meta_path = out_dir / "image_embedding_meta.json"

    if not visual_ids:
        meta = {
            "model": "colpali",
            "model_name": model_name,
            "num_items": 0,
            "embedding_shape": [0, 0],
            "by_element_type": {},
            "note": "No eligible table/figure image_path entries found.",
        }
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        return {
            "num_items": 0,
            "embedding_dim": 0,
            "embeddings_path": None,
            "item_ids_path": None,
            "meta_path": str(meta_path),
            "by_element_type": {},
        }

    embedder = ColPaliTableEmbedder(model_name=model_name, device=device)
    all_embeddings: list[np.ndarray] = []
    total_batches = (len(visual_image_paths) + batch_size - 1) // batch_size
    start_time = time.time()

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(visual_image_paths))
        batch_paths = visual_image_paths[start:end]
        emb = embedder.encode_image_batch(batch_paths)
        all_embeddings.append(emb)
        if (batch_idx + 1) % 10 == 0 or batch_idx == total_batches - 1:
            elapsed = time.time() - start_time
            done = end
            rate = done / elapsed if elapsed > 0 else 0.0
            print(
                f"  ColPali batch {batch_idx + 1}/{total_batches} "
                f"({done}/{len(visual_image_paths)}) {rate:.1f} imgs/s"
            )

    matrix = np.vstack(all_embeddings).astype(np.float32)
    np.save(str(emb_path), matrix)
    with ids_path.open("w", encoding="utf-8") as fh:
        json.dump(visual_ids, fh)
    by_element_type = {
        element_type: visual_element_types.count(element_type)
        for element_type in sorted(set(visual_element_types))
    }

    meta = {
        "model": "colpali",
        "model_name": model_name,
        "num_items": len(visual_ids),
        "embedding_shape": list(matrix.shape),
        "elapsed_seconds": round(time.time() - start_time, 1),
        "by_element_type": by_element_type,
        "figure_filter": {
            "caption_pattern": FIGURE_CAPTION_RE.pattern,
            "min_pixels": MIN_FIGURE_IMAGE_PIXELS,
            "max_aspect_ratio": MAX_FIGURE_ASPECT_RATIO,
        },
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    table_indices = [idx for idx, value in enumerate(visual_element_types) if value == "table"]
    if table_indices:
        table_matrix = matrix[table_indices]
        table_ids = [visual_ids[idx] for idx in table_indices]
        table_emb_path = out_dir / "table_image_embeddings.npy"
        table_ids_path = out_dir / "table_image_item_ids.json"
        table_meta_path = out_dir / "table_image_embedding_meta.json"
        np.save(str(table_emb_path), table_matrix)
        with table_ids_path.open("w", encoding="utf-8") as fh:
            json.dump(table_ids, fh)
        with table_meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model": "colpali",
                    "model_name": model_name,
                    "num_items": len(table_ids),
                    "embedding_shape": list(table_matrix.shape),
                    "source": str(emb_path),
                },
                fh,
                indent=2,
            )

    return {
        "num_items": len(visual_ids),
        "embedding_dim": int(matrix.shape[1]),
        "embeddings_path": str(emb_path),
        "item_ids_path": str(ids_path),
        "meta_path": str(meta_path),
        "by_element_type": by_element_type,
    }


# ---------------------------------------------------------------------------
# Embedder factory (registry-driven; see embed_registry.py and
# configs/kb/embedding_models.yaml)
# ---------------------------------------------------------------------------

# Legacy choices surfaced on the CLI help text. Any key present in the YAML
# registry is also accepted; see ``embed_registry.load_registry``.
AVAILABLE_MODELS = ("medcpt", "text-embedding-3", "sentence-transformers", "jina-v4")


def create_embedder(
    model: str = "jina-v4",
    dim: int | None = None,
    device: str | None = None,
    model_config: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
):
    """Create a document-side embedder from a registry key or legacy name.

    ``model`` may be a registry key from
    ``configs/kb/embedding_models.yaml`` (e.g. ``"bge-large-en-v1.5"``) or one
    of the legacy aliases (``"medcpt"``, ``"text-embedding-3"``,
    ``"sentence-transformers"``, ``"jina-v4"``). ``dim`` is only honoured for
    the ``openai`` backend, where it truncates the Matryoshka vector.

    Set ``remote_endpoint`` to route encoding to a hosted server (see
    ``scripts/embed_server.py``). The server loads the actual model, so the
    same registry key must be available on both sides.
    """
    from dataclasses import replace

    from surgagent.knowledge_base.ingest.embed_registry import (
        create_doc_embedder,
        load_registry,
        resolve_legacy_name,
    )

    registry = load_registry(model_config)
    key = resolve_legacy_name(model)
    if key not in registry:
        available = ", ".join(sorted(registry))
        raise ValueError(
            f"Unknown embedding model: {model!r} (resolved to {key!r}). "
            f"Available registry keys: {available}"
        )
    spec = registry[key]

    if dim is not None and dim != spec.dim:
        if spec.backend != "openai":
            raise ValueError(
                f"--dim override is only supported for OpenAI backends "
                f"(got backend {spec.backend!r} for model {key!r})."
            )
        spec = replace(spec, dim=dim)

    return create_doc_embedder(
        spec,
        device=device,
        remote_endpoint=remote_endpoint,
        remote_api_key=remote_api_key,
    )


# ---------------------------------------------------------------------------
# Main embedding pipeline
# ---------------------------------------------------------------------------


def run_embedding(
    input_path: str = "derived/guidelines/page_items.jsonl",
    output_dir: str = "derived/guidelines",
    model: str = "jina-v4",
    dim: int | None = None,
    batch_size: int = 8,
    device: str | None = None,
    table_text_mode: str = "caption-first",
    table_image_model: str = "none",
    table_image_model_name: str = "vidore/colpali-v1.3",
    table_image_batch_size: int = 2,
    model_config: str | None = None,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Embed all page items and save results.

    Returns (embeddings_matrix, item_ids).
    """
    items = _load_items(input_path)
    if not items:
        print("No items to embed.")
        return np.array([]), []

    print(f"Items to embed: {len(items)}")

    embedder = create_embedder(
        model=model,
        dim=dim,
        device=device,
        model_config=model_config,
        remote_endpoint=remote_endpoint,
        remote_api_key=remote_api_key,
    )
    actual_dim = embedder.dim

    if table_text_mode not in _TABLE_TEXT_MODES:
        raise ValueError(
            f"Unknown table_text_mode: {table_text_mode}. "
            f"Choose from {_TABLE_TEXT_MODES}."
        )

    # Extract texts and IDs
    texts = [_build_embedding_text(item, table_text_mode=table_text_mode) for item in items]
    item_ids = [item.get("item_id") or item.get("id") for item in items]

    # Embed in batches
    all_embeddings: list[np.ndarray] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    start_time = time.time()

    for batch_idx in range(total_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(texts))
        batch_texts = texts[batch_start:batch_end]

        emb = embedder.encode_batch(batch_texts)
        all_embeddings.append(emb)

        if (batch_idx + 1) % 10 == 0 or batch_idx == total_batches - 1:
            elapsed = time.time() - start_time
            items_done = batch_end
            rate = items_done / elapsed if elapsed > 0 else 0
            eta = (len(texts) - items_done) / rate if rate > 0 else 0
            print(
                f"  Batch {batch_idx + 1}/{total_batches}  "
                f"({items_done}/{len(texts)})  "
                f"{rate:.1f} items/s  "
                f"ETA: {eta:.0f}s"
            )

    embeddings = np.vstack(all_embeddings)
    elapsed = time.time() - start_time

    # Save outputs
    out_dir = resolve_pipeline_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb_path = out_dir / "embeddings.npy"
    ids_path = out_dir / "item_ids.json"
    meta_path = out_dir / "embedding_meta.json"

    np.save(str(emb_path), embeddings)
    with ids_path.open("w", encoding="utf-8") as fh:
        json.dump(item_ids, fh)

    spec = getattr(embedder, "spec", None)
    truncation = getattr(embedder, "truncation", None)
    meta: dict[str, object] = {
        "model": model,
        "dim": actual_dim,
        "num_items": len(item_ids),
        "embedding_shape": list(embeddings.shape),
        "elapsed_seconds": round(elapsed, 1),
        "table_text_mode": table_text_mode,
    }
    if spec is not None:
        meta["registry_key"] = spec.key
        meta["backend"] = spec.backend
        meta["doc_model"] = spec.doc_model
        meta["query_model"] = spec.query_model or spec.doc_model
        meta["max_length"] = spec.max_length
        meta["doc_prefix"] = spec.doc_prefix
        meta["query_prefix"] = spec.query_prefix
        meta["normalize"] = spec.normalize
        meta["license"] = spec.license
    if truncation is not None and hasattr(truncation, "as_dict"):
        meta["truncation"] = truncation.as_dict()
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nEmbedding complete:")
    print(f"  Shape: {embeddings.shape}")
    print(f"  Time: {elapsed:.1f}s ({len(texts) / elapsed:.1f} items/s)")
    print(f"  Output: {emb_path}")
    print(f"  IDs: {ids_path}")
    print(f"  Meta: {meta_path}")

    if table_image_model == "jina-v4":
        print("\nEmbedding visual table/figure images with Jina-v4 ...")
        image_meta = _embed_visual_images_jina_v4(
            items=items,
            input_path=input_path,
            output_dir=output_dir,
            batch_size=max(1, int(table_image_batch_size)),
            device=device,
            model_config=model_config,
            remote_endpoint=remote_endpoint,
            remote_api_key=remote_api_key,
        )
        meta["image_embeddings"] = image_meta
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        print(f"  Visual items embedded: {image_meta['num_items']}")
        if image_meta.get("embeddings_path"):
            print(f"  Image emb: {image_meta['embeddings_path']}")
            print(f"  Image ids: {image_meta['item_ids_path']}")
    elif table_image_model == "colpali":
        print("\nEmbedding visual table/figure images with legacy ColPali ...")
        image_meta = _embed_table_images_colpali(
            items=items,
            input_path=input_path,
            output_dir=output_dir,
            model_name=table_image_model_name,
            batch_size=max(1, int(table_image_batch_size)),
            device=device,
        )
        meta["image_embeddings"] = image_meta
        meta["table_image_embeddings"] = image_meta
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        print(f"  Visual items embedded: {image_meta['num_items']}")
        if image_meta.get("embeddings_path"):
            print(f"  Image emb: {image_meta['embeddings_path']}")
            print(f"  Image ids: {image_meta['item_ids_path']}")

    return embeddings, item_ids


# ---------------------------------------------------------------------------
# Legacy (case-record / tutorial-video) chunk text-embedding driver (issue #121)
#
# Pure text embedding for case_record + tutorial_video chunks loaded by
# ``surgagent.knowledge_base.ingest.legacy_chunks``. Per the advisor, image
# frames ride along in payload (``image_paths``), they are NOT embedded --
# transcript is the sole retrieval key.
#
# Output layout matches the ingest pipeline's per-source stage5 convention so future
# rebuilds via ``staged_pipeline.build_stage_output_index`` pick this up
# automatically:
#     <output_dir>/items.jsonl
#     <output_dir>/embeddings.npy
#     <output_dir>/item_ids.json
# ---------------------------------------------------------------------------


def embed_legacy_text(
    items: list[dict],
    output_dir: Path,
    embedder: Any,
    *,
    batch_size: int = 64,
    checkpoint_every: int = 5000,
) -> dict[str, Any]:
    """Embed transcript text from a list of legacy items and write ingest-pipeline-shaped sidecars.

    ``items`` are dicts produced by ``legacy_chunks.chunk_to_item``.
    ``embedder`` is any object with ``encode_batch(texts) -> np.ndarray``
    (typically a ``JinaV4Embedder``).

    Resumable: if ``embeddings.npy.partial`` exists in ``output_dir`` and is
    aligned with a prefix of the current ``items``, embedding picks up where
    the partial leaves off. To force a clean re-run, delete the partial file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    items_path = output_dir / "items.jsonl"
    emb_path = output_dir / "embeddings.npy"
    ids_path = output_dir / "item_ids.json"
    partial_path = output_dir / "embeddings.npy.partial"

    item_ids = [str(it["item_id"]) for it in items]
    texts = [str(it.get("text") or "") for it in items]

    # Resume: load partial if its row count is a strict prefix of items.
    n_done = 0
    chunks: list[np.ndarray] = []
    if partial_path.exists():
        try:
            partial = np.load(str(partial_path))
            if 0 < int(partial.shape[0]) <= len(items):
                chunks.append(partial)
                n_done = int(partial.shape[0])
                print(f"[embed_legacy_text] resuming from partial: {n_done}/{len(items)}")
            else:
                print(f"[embed_legacy_text] partial misaligned ({partial.shape[0]} vs {len(items)}), discarding")
        except Exception as exc:  # noqa: BLE001 -- corrupted partial, restart
            print(f"[embed_legacy_text] partial unreadable ({exc}), restarting")

    start = time.time()
    last_ckpt_at = n_done
    for i in range(n_done, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        emb = embedder.encode_batch(batch)
        chunks.append(emb)
        done = i + len(batch)
        # Periodic stdout + checkpoint
        if (i // batch_size) % 20 == 0 or done == len(texts):
            elapsed = time.time() - start
            rate = (done - n_done) / elapsed if elapsed > 0 else 0.0
            eta = (len(texts) - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done}/{len(texts)}] {rate:.1f} items/s  ETA {eta:.0f}s",
                flush=True,
            )
        if done - last_ckpt_at >= checkpoint_every:
            np.save(str(partial_path), np.vstack(chunks).astype(np.float32))
            last_ckpt_at = done

    embeddings = (
        np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, 0), dtype=np.float32)
    )
    if int(embeddings.shape[0]) != len(items):
        raise ValueError(
            f"Embedded row count {embeddings.shape[0]} != items count {len(items)}"
        )

    # Persist sidecars + items.jsonl
    np.save(str(emb_path), embeddings)
    ids_path.write_text(json.dumps(item_ids), encoding="utf-8")
    with items_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    if partial_path.exists():
        partial_path.unlink()

    elapsed = time.time() - start
    print(
        f"[embed_legacy_text] done: {len(items)} chunks, "
        f"dim={embeddings.shape[1] if embeddings.ndim == 2 else 0}, "
        f"elapsed={elapsed:.1f}s -> {output_dir}"
    )
    return {
        "num_items": len(items),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "items_path": str(items_path),
        "embeddings_path": str(emb_path),
        "item_ids_path": str(ids_path),
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed KB chunks.")
    parser.add_argument(
        "--input",
        default="derived/guidelines/page_items.jsonl",
        help="Input page_items.jsonl path",
    )
    parser.add_argument(
        "--output-dir",
        default="derived/guidelines",
        help="Output directory for embeddings",
    )
    parser.add_argument(
        "--model",
        default="jina-v4",
        help=(
            "Registry key from configs/kb/embedding_models.yaml, or a legacy "
            "alias (medcpt / text-embedding-3 / sentence-transformers / "
            "jina-v4). Default: jina-v4."
        ),
    )
    parser.add_argument(
        "--model-config",
        default=None,
        help=(
            "Override registry YAML path. Defaults to "
            "configs/kb/embedding_models.yaml."
        ),
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Embedding dimension (model-specific, uses model default if omitted)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for embedding",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device: cuda, mps, cpu (auto-detected if omitted)",
    )
    parser.add_argument(
        "--table-text-mode",
        default="caption-first",
        choices=list(_TABLE_TEXT_MODES),
        help="How to build table text embeddings (default: caption-first)",
    )
    parser.add_argument(
        "--table-image-model",
        default="none",
        choices=list(AVAILABLE_TABLE_IMAGE_MODELS),
        help=(
            "Optional visual table/figure image embedding model. Use jina-v4 "
            "to keep text and images in one retrieval space (default: none)."
        ),
    )
    parser.add_argument(
        "--table-image-model-name",
        default="vidore/colpali-v1.3",
        help="Hugging Face model id for legacy ColPali image sidecars",
    )
    parser.add_argument(
        "--table-image-batch-size",
        type=int,
        default=2,
        help="Batch size for visual image embedding",
    )
    parser.add_argument(
        "--remote-endpoint",
        default=None,
        help=(
            "If set, POST batches to this embed server URL instead of loading "
            "the model locally (see scripts/embed_server.py)."
        ),
    )
    parser.add_argument(
        "--remote-api-key-env",
        default=None,
        help="Env var holding the Bearer token for the remote endpoint.",
    )
    args = parser.parse_args()

    import os as _os

    remote_api_key = (
        _os.environ.get(args.remote_api_key_env)
        if args.remote_api_key_env
        else None
    )

    run_embedding(
        input_path=args.input,
        output_dir=args.output_dir,
        model=args.model,
        dim=args.dim,
        batch_size=args.batch_size,
        device=args.device,
        table_text_mode=args.table_text_mode,
        table_image_model=args.table_image_model,
        table_image_model_name=args.table_image_model_name,
        table_image_batch_size=args.table_image_batch_size,
        model_config=args.model_config,
        remote_endpoint=args.remote_endpoint,
        remote_api_key=remote_api_key,
    )
