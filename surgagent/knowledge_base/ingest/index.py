"""Build the Qdrant KB index from Stage 5 embedded chunks (#86).

The indexer reads the Stage 5 outputs (items JSONL + embeddings.npy +
item_ids.json) and upserts them into a Qdrant collection under the ``text``
named-vector space, with a graph-ready payload (source_type, breadcrumb,
chunk_type, parent_id, entities, related_chunk_ids, ...). When optional
``image_embeddings.npy`` / ``image_item_ids.json`` sidecars exist, it also
creates and populates the ``image`` named-vector space for image-backed
table/figure chunks (#84/#85). A sidecar ``bm25_tokens.json`` is written
alongside for local BM25 fusion by ``QdrantKnowledgeBase`` at retrieval time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from surgagent.knowledge_base.ingest.purge import extract_keywords, purge_records
from surgagent.knowledge_base.surgknow import VECTOR_IMAGE, VECTOR_TEXT, _tokenize

DEFAULT_COLLECTION = "surgagent_kb_v2"
DEFAULT_EMBED_DIM = 768


def default_data_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def default_derived_dir(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else default_data_root()
    return root / "derived" / "guidelines"


def default_index_dir(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else default_data_root()
    kb_v2_index = root / "derived" / "kb_v2" / "output" / "index"
    if kb_v2_index.exists():
        return kb_v2_index
    return root / ".cache" / "indexed" / "guidelines"


def _resolve_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _resolve_optional_embedding_pair(
    *,
    label: str,
    embeddings_path: str | Path | None,
    item_ids_path: str | Path | None,
    auto_embeddings_path: Path | None,
    auto_item_ids_path: Path | None,
) -> tuple[Path | None, Path | None]:
    explicit_embeddings = embeddings_path is not None
    explicit_item_ids = item_ids_path is not None
    if explicit_embeddings != explicit_item_ids:
        raise ValueError(
            f"{label}_embeddings_path and {label}_item_ids_path must be "
            "provided together."
        )
    if explicit_embeddings:
        return Path(embeddings_path), Path(item_ids_path)
    if (auto_embeddings_path is None) != (auto_item_ids_path is None):
        raise ValueError(
            f"Found partial automatic {label} sidecars; expected both "
            f"{label}_embeddings.npy and {label}_item_ids.json or neither."
        )
    return auto_embeddings_path, auto_item_ids_path


def resolve_source_paths(
    *,
    data_root: str | Path | None = None,
    items_path: str | Path | None = None,
    embeddings_path: str | Path | None = None,
    item_ids_path: str | Path | None = None,
) -> tuple[Path, Path | None, Path | None]:
    if items_path is not None:
        items = Path(items_path)
    else:
        derived = default_derived_dir(data_root)
        items = _resolve_existing(
            derived / "purged_items.jsonl",
            derived / "page_items.jsonl",
        )
        if items is None:
            raise FileNotFoundError(f"No item JSONL found under {derived}.")

    if embeddings_path is not None:
        embeddings = Path(embeddings_path)
    else:
        embeddings = _resolve_existing(items.parent / "embeddings.npy")

    if item_ids_path is not None:
        item_ids = Path(item_ids_path)
    else:
        item_ids = _resolve_existing(items.parent / "item_ids.json")

    return items, embeddings, item_ids


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _truncate_words(text: str, n_words: int = 150) -> str:
    words = text.split()
    return " ".join(words[:n_words])


def _load_embeddings(
    embeddings_path: Path | None, item_ids_path: Path | None
) -> dict[str, np.ndarray]:
    if embeddings_path is None or item_ids_path is None:
        return {}
    embeddings = np.load(str(embeddings_path))
    item_ids = json.loads(item_ids_path.read_text(encoding="utf-8"))
    if embeddings.shape[0] != len(item_ids):
        raise ValueError(
            "embeddings.npy and item_ids.json are misaligned: "
            f"{embeddings.shape[0]} rows vs {len(item_ids)} ids."
        )
    return {
        str(item_id): np.asarray(embeddings[idx], dtype=np.float32)
        for idx, item_id in enumerate(item_ids)
    }


def _load_id_set(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return set()
    return {str(item_id) for item_id in data if str(item_id).strip()}


def _to_payload(item: dict[str, Any]) -> dict[str, Any]:
    """Project a chunk record to the Qdrant payload shape.

    Fields used for filtering (source_type, chunk_type, procedure, phase,
    knowledge_type, publication_date, ...) are scalar / list-of-scalar so
    Qdrant can index them. Graph-ready fields (``entities``,
    ``related_chunk_ids``) are stored empty and populated by future
    entity-extraction passes.
    """
    text = str(item.get("text", ""))
    caption = item.get("caption")
    if caption is None:
        caption = item.get("table_caption")
    procedure = [str(v) for v in item.get("procedure") or [] if str(v).strip()]
    phase = [str(v) for v in item.get("phase") or [] if str(v).strip()]
    section_path = [str(v) for v in item.get("section_path") or [] if str(v).strip()]
    breadcrumb = [str(v) for v in item.get("breadcrumb") or [] if str(v).strip()]
    keywords = [str(v) for v in item.get("keywords") or [] if str(v).strip()]
    if not keywords:
        keywords = extract_keywords(text)
    child_ids = [str(v) for v in item.get("child_ids") or [] if str(v).strip()]
    mentions = [str(v).strip() for v in item.get("mentions") or [] if str(v).strip()]
    raw_description = item.get("description")
    description = (
        str(raw_description).strip()
        if raw_description is not None and str(raw_description).strip()
        else None
    )

    payload: dict[str, Any] = {
        "entry_id": str(item.get("entry_id") or item.get("nbk_id") or ""),
        "source_id": str(item.get("source_id") or ""),
        "source_type": str(item.get("source_type") or "guideline"),
        "source_family": item.get("source_family"),
        "document_type": item.get("document_type"),
        "title": item.get("title"),
        "publication_date": item.get("publication_date"),
        "year": item.get("year"),
        "license": item.get("license"),
        "source_url": item.get("source_url"),
        "text_source_url": item.get("text_source_url"),
        "license_url": item.get("license_url"),
        "license_note": item.get("license_note"),
        "attribution": item.get("attribution"),
        "upstream_repo": item.get("upstream_repo"),
        "upstream_path": item.get("upstream_path"),
        "upstream_text_path": item.get("upstream_text_path"),
        "source_collection": item.get("source_collection"),
        "original_filename": item.get("original_filename"),
        "accessed_at": item.get("accessed_at"),
        "page_num": item.get("page_num"),
        "total_pages": item.get("total_pages"),
        "section_heading": item.get("section_heading"),
        "section_path": section_path,
        "section_level": int(item.get("section_level") or 0),
        "procedure": procedure,
        "phase": phase,
        "knowledge_type": str(item.get("knowledge_type") or "declarative"),
        "summary": str(item.get("summary") or _truncate_words(text)),
        "text": text,
        "keywords": keywords,
        "modality": str(item.get("modality") or "text"),
        "granularity": str(item.get("granularity") or "page"),
        "parent_id": item.get("parent_id") or item.get("parent_item_id"),
        "child_ids": child_ids,
        "doc_type": item.get("doc_type"),
        "chunk_type": item.get("chunk_type"),
        "element_type": str(item.get("element_type") or "text"),
        "breadcrumb": breadcrumb,
        "caption": caption,
        "caption_source": item.get("caption_source"),
        "caption_label": item.get("caption_label"),
        "description": description,
        "description_source": item.get("description_source"),
        "mentions": mentions,
        "image_path": item.get("image_path"),
        "image_paths": [str(v) for v in (item.get("image_paths") or []) if str(v).strip()],
        "image_embedding_ready": bool(item.get("image_embedding_ready", False)),
        "video_id": item.get("video_id"),
        "task": item.get("task"),
        "dataset": item.get("dataset"),
        "start_sec": item.get("start_sec"),
        "end_sec": item.get("end_sec"),
        # Clip provenance (case records / tutorial videos): frame ids of the
        # clip, the dataset split it was taken from, and the annotation labels.
        "frame_ids": [str(v) for v in item.get("frame_ids") or []],
        "split": item.get("split"),
        "labels": item.get("labels"),
        "quality": item.get("quality"),
        "table_markdown": item.get("table_markdown"),
        "table_caption": item.get("table_caption") or caption,
        "table_extraction_status": item.get("table_extraction_status"),
        "table_extraction_confidence": item.get("table_extraction_confidence"),
        # Graph-ready, populated later by entity extraction / relation mining.
        "entities": [],
        "related_chunk_ids": [],
    }
    return payload


def _build_sparse_tokens(payload: dict[str, Any]) -> list[str]:
    title = str(payload.get("title") or "")
    section_heading = str(payload.get("section_heading") or "")
    section_path = " ".join(
        str(v) for v in payload.get("section_path") or [] if str(v).strip()
    )
    summary = str(payload.get("summary") or "")
    text = str(payload.get("text") or "")
    caption = str(payload.get("caption") or payload.get("table_caption") or "")
    description = str(payload.get("description") or "")
    mentions = " ".join(
        str(v).strip() for v in payload.get("mentions") or [] if str(v).strip()
    )
    keyword_text = " ".join(
        str(v) for v in payload.get("keywords") or [] if str(v).strip()
    )
    procedure = " ".join(
        str(v) for v in payload.get("procedure") or [] if str(v).strip()
    )
    phase = " ".join(str(v) for v in payload.get("phase") or [] if str(v).strip())
    breadcrumb = " ".join(
        str(v) for v in payload.get("breadcrumb") or [] if str(v).strip()
    )

    weighted_text = " ".join(
        part
        for part in (
            title,
            section_heading,
            section_heading,
            section_path,
            breadcrumb,
            procedure,
            phase,
            keyword_text,
            caption,
            description,
            mentions,
            summary,
            summary,
            text,
        )
        if part
    )
    return _tokenize(weighted_text)


def _qdrant_point_id(unit_id: str) -> int:
    """Qdrant native IDs must be integers or UUIDs; map our string IDs deterministically.

    We keep the original ``unit_id`` in the payload (as ``unit_id``) so it is
    round-trippable at retrieve time -- the integer is just Qdrant's primary key.
    """
    digest = hashlib.sha1(unit_id.encode("utf-8")).digest()
    # 63-bit positive int avoids sign issues in Qdrant's integer ID range.
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _ensure_collection(
    client,
    collection_name: str,
    dim: int,
    *,
    image_dim: int | None = None,
    force: bool = False,
) -> None:
    from qdrant_client.http import models as qmodels

    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        if not force:
            raise FileExistsError(
                f"Qdrant collection {collection_name!r} already exists. "
                "Pass --force (or force=True) to replace it."
            )
        client.delete_collection(collection_name)

    vectors_config = {
        VECTOR_TEXT: qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
    }
    if image_dim is not None and image_dim > 0:
        vectors_config[VECTOR_IMAGE] = qmodels.VectorParams(
            size=image_dim,
            distance=qmodels.Distance.COSINE,
        )

    client.create_collection(
        collection_name=collection_name,
        vectors_config=vectors_config,
    )

    # Filterable payload indexes for fast metadata narrowing.
    for field_name, schema in (
        ("source_type", qmodels.PayloadSchemaType.KEYWORD),
        ("source_id", qmodels.PayloadSchemaType.KEYWORD),
        ("chunk_type", qmodels.PayloadSchemaType.KEYWORD),
        ("doc_type", qmodels.PayloadSchemaType.KEYWORD),
        ("element_type", qmodels.PayloadSchemaType.KEYWORD),
        ("knowledge_type", qmodels.PayloadSchemaType.KEYWORD),
        ("procedure", qmodels.PayloadSchemaType.KEYWORD),
        ("phase", qmodels.PayloadSchemaType.KEYWORD),
        ("parent_id", qmodels.PayloadSchemaType.KEYWORD),
        ("publication_date", qmodels.PayloadSchemaType.KEYWORD),
    ):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=schema,
        )


def _upsert_batches(
    client,
    collection_name: str,
    points: Iterable[Any],
    *,
    batch_size: int,
    progress_every: int = 5000,
) -> None:
    batch: list[Any] = []
    n_total = 0
    next_log = progress_every
    for point in points:
        batch.append(point)
        if len(batch) >= batch_size:
            client.upsert(collection_name=collection_name, points=batch)
            n_total += len(batch)
            batch = []
            if n_total >= next_log:
                print(f"[upsert] {n_total} points written", flush=True)
                next_log += progress_every
    if batch:
        client.upsert(collection_name=collection_name, points=batch)
        n_total += len(batch)
    if n_total >= progress_every:
        print(f"[upsert] {n_total} points written (final)", flush=True)


def build_index(
    *,
    data_root: str | Path | None = None,
    items_path: str | Path | None = None,
    embeddings_path: str | Path | None = None,
    item_ids_path: str | Path | None = None,
    image_embeddings_path: str | Path | None = None,
    image_item_ids_path: str | Path | None = None,
    table_image_embeddings_path: str | Path | None = None,
    table_image_item_ids_path: str | Path | None = None,
    index_path: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    batch_size: int = 256,
    force: bool = False,
) -> dict[str, Any]:
    """Read Stage 5 outputs and populate the Qdrant KB collection."""
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels

    items_file, emb_file, ids_file = resolve_source_paths(
        data_root=data_root,
        items_path=items_path,
        embeddings_path=embeddings_path,
        item_ids_path=item_ids_path,
    )
    raw_items = _load_jsonl(items_file)
    purged_items = purge_records(raw_items, deduplicate=True)
    embedding_map = _load_embeddings(emb_file, ids_file)
    auto_image_embeddings = _resolve_existing(items_file.parent / "image_embeddings.npy")
    auto_image_ids = _resolve_existing(items_file.parent / "image_item_ids.json")
    auto_table_ids = _resolve_existing(
        items_file.parent / "table_image_item_ids.json"
    )
    auto_table_embeddings = _resolve_existing(
        items_file.parent / "table_image_embeddings.npy"
    )
    image_emb_file, image_ids_file = _resolve_optional_embedding_pair(
        label="image",
        embeddings_path=image_embeddings_path,
        item_ids_path=image_item_ids_path,
        auto_embeddings_path=auto_image_embeddings,
        auto_item_ids_path=auto_image_ids,
    )
    table_emb_file, table_ids_file = _resolve_optional_embedding_pair(
        label="table_image",
        embeddings_path=table_image_embeddings_path,
        item_ids_path=table_image_item_ids_path,
        auto_embeddings_path=auto_table_embeddings,
        auto_item_ids_path=auto_table_ids,
    )
    if image_emb_file is None:
        image_emb_file, image_ids_file = table_emb_file, table_ids_file
    image_embedding_map = _load_embeddings(image_emb_file, image_ids_file)
    table_id_set = _load_id_set(table_ids_file)
    image_id_set = set(image_embedding_map)

    index_root = Path(index_path) if index_path is not None else default_index_dir(data_root)
    index_root.mkdir(parents=True, exist_ok=True)
    qdrant_storage = Path(qdrant_path) if qdrant_path is not None else index_root / "qdrant"

    # Qualification pre-pass: count exclusions/missing and capture the aligned
    # (unit_id, item) pairs so point construction can stream into the upserter
    # instead of materializing every PointStruct in memory.
    qualifying: list[tuple[str, dict[str, Any]]] = []
    excluded_count = 0
    missing_embedding_count = 0
    for item in purged_items:
        if item.get("exclude_from_retrieval"):
            excluded_count += 1
            continue
        unit_id = str(item.get("item_id") or item.get("id") or "")
        if not unit_id:
            continue
        if unit_id not in embedding_map:
            missing_embedding_count += 1
            continue
        qualifying.append((unit_id, item))

    if not qualifying:
        raise ValueError("No aligned records with embeddings found for index build.")

    # Determine vector dim from the first qualifying embedding.
    dim = int(np.asarray(embedding_map[qualifying[0][0]]).reshape(-1).size)
    image_dim = (
        int(np.asarray(next(iter(image_embedding_map.values()))).reshape(-1).size)
        if image_embedding_map
        else None
    )

    tokens_by_id: dict[str, list[str]] = {}

    def _iter_points() -> Iterable[Any]:
        for unit_id, item in qualifying:
            payload = _to_payload(item)
            payload["unit_id"] = unit_id
            if unit_id in table_id_set or unit_id in image_id_set:
                payload["image_embedding_ready"] = True
            tokens_by_id[unit_id] = _build_sparse_tokens(payload)

            vec = np.asarray(embedding_map[unit_id], dtype=np.float32).reshape(-1)
            if int(vec.size) != dim:
                raise ValueError(
                    f"Embedding dim mismatch for {unit_id}: {vec.size} vs {dim}"
                )
            point_vectors = {VECTOR_TEXT: vec.tolist()}
            image_vec = image_embedding_map.get(unit_id)
            if image_vec is not None:
                image_arr = np.asarray(image_vec, dtype=np.float32).reshape(-1)
                if image_dim is not None and int(image_arr.size) != image_dim:
                    raise ValueError(
                        f"Image embedding dim mismatch for {unit_id}: "
                        f"{image_arr.size} vs {image_dim}"
                    )
                point_vectors[VECTOR_IMAGE] = image_arr.tolist()
            yield qmodels.PointStruct(
                id=_qdrant_point_id(unit_id),
                vector=point_vectors,
                payload=payload,
            )

    # Client (embedded by default, HTTP if url provided).
    if qdrant_url:
        client = QdrantClient(url=qdrant_url)
    else:
        qdrant_storage.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(qdrant_storage))

    _ensure_collection(client, collection_name, dim, image_dim=image_dim, force=force)
    _upsert_batches(client, collection_name, _iter_points(), batch_size=batch_size)
    num_points = len(tokens_by_id)

    # BM25 sidecar for local sparse fusion.
    tokens_path = index_root / "bm25_tokens.json"
    tokens_path.write_text(
        json.dumps(tokens_by_id, ensure_ascii=False), encoding="utf-8"
    )

    manifest_path = index_root / "manifest.json"
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "num_records": num_points,
        "num_excluded": excluded_count,
        "num_missing_embeddings": missing_embedding_count,
        "embedding_dim": dim,
        "image_embedding_dim": image_dim,
        "items_path": str(items_file),
        "embeddings_path": str(emb_file) if emb_file is not None else None,
        "item_ids_path": str(ids_file) if ids_file is not None else None,
        "image_embeddings_path": str(image_emb_file) if image_emb_file else None,
        "image_item_ids_path": str(image_ids_file) if image_ids_file else None,
        "num_image_embeddings": len(image_embedding_map),
        "table_image_embeddings_path": str(table_emb_file) if table_emb_file else None,
        "table_image_item_ids_path": str(table_ids_file) if table_ids_file else None,
        "num_table_image_embeddings": len(table_id_set),
        "tokens_path": str(tokens_path),
        "collection_name": collection_name,
        "qdrant": {
            "transport": "http" if qdrant_url else "embedded",
            "endpoint": qdrant_url or str(qdrant_storage),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass

    return manifest


# ---------------------------------------------------------------------------
# Incremental upsert (issue #121: Plan B append-mode)
#
# Adds new points to an EXISTING ``surgagent_kb_v2`` collection without
# wiping the textbook content. Reuses every helper above (``_to_payload``,
# ``_build_sparse_tokens``, ``_qdrant_point_id``, ``_upsert_batches``); the
# only divergence from ``build_index`` is:
#   1. Skip ``_ensure_collection`` -- collection must already exist; we
#      never call ``create_collection`` here. If the collection is missing
#      we raise so the caller knows to run a full ``build_index`` first.
#   2. BM25 sidecar is loaded, merged with new tokens, and written back
#      (instead of overwritten) to keep textbook tokens intact.
#   3. The manifest is updated with append metadata, not replaced.
# ---------------------------------------------------------------------------


def append_to_index(
    *,
    items_path: str | Path,
    embeddings_path: str | Path,
    item_ids_path: str | Path,
    index_path: str | Path,
    collection_name: str = DEFAULT_COLLECTION,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    batch_size: int = 256,
    image_embeddings_path: str | Path | None = None,
    image_item_ids_path: str | Path | None = None,
) -> dict[str, Any]:
    """Append new items to an existing Qdrant collection.

    ``items_path`` / ``embeddings_path`` / ``item_ids_path`` point at the
    per-source artifacts produced by ``embed_legacy_text``. The collection
    at ``collection_name`` must already exist with a compatible vector
    dimension; we verify dim before upsert and abort on mismatch.

    ``image_embeddings_path`` / ``image_item_ids_path`` (from
    ``embed_clip_frames``) add an ``image`` vector to the matching items; the
    collection must then have an ``image`` vector space of the same size.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels

    items_file = Path(items_path)
    emb_file = Path(embeddings_path)
    ids_file = Path(item_ids_path)
    if not items_file.is_file():
        raise FileNotFoundError(items_file)
    if not emb_file.is_file():
        raise FileNotFoundError(emb_file)
    if not ids_file.is_file():
        raise FileNotFoundError(ids_file)

    raw_items = _load_jsonl(items_file)
    purged_items = purge_records(raw_items, deduplicate=False)
    embedding_map = _load_embeddings(emb_file, ids_file)
    if (image_embeddings_path is None) != (image_item_ids_path is None):
        raise ValueError(
            "Pass both image_embeddings_path and image_item_ids_path, or neither."
        )
    image_embedding_map = _load_embeddings(
        Path(image_embeddings_path) if image_embeddings_path is not None else None,
        Path(image_item_ids_path) if image_item_ids_path is not None else None,
    )

    qualifying: list[tuple[str, dict[str, Any]]] = []
    excluded_count = 0
    missing_embedding_count = 0
    for item in purged_items:
        if item.get("exclude_from_retrieval"):
            excluded_count += 1
            continue
        unit_id = str(item.get("item_id") or item.get("id") or "")
        if not unit_id or unit_id not in embedding_map:
            missing_embedding_count += 1
            continue
        qualifying.append((unit_id, item))

    if not qualifying:
        raise ValueError("No aligned records with embeddings to append.")

    # Index root + qdrant storage paths -- caller passes the existing
    # ``output/index/`` dir (where bm25_tokens.json + qdrant/ live).
    index_root = Path(index_path)
    if not index_root.is_dir():
        raise FileNotFoundError(
            f"index_path {index_root} does not exist; run a full build_index first."
        )
    qdrant_storage = (
        Path(qdrant_path)
        if qdrant_path is not None
        else index_root / "qdrant"
    )

    # Connect (must exist; do NOT create).
    if qdrant_url:
        client = QdrantClient(url=qdrant_url)
    else:
        client = QdrantClient(path=str(qdrant_storage))

    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        raise FileNotFoundError(
            f"Qdrant collection {collection_name!r} not found at "
            f"{qdrant_url or qdrant_storage}; run build_index() first to "
            f"create it."
        )

    # Verify embed dim matches the collection's existing vector slot.
    dim = int(np.asarray(embedding_map[qualifying[0][0]]).reshape(-1).size)
    coll_info = client.get_collection(collection_name)
    coll_vectors = coll_info.config.params.vectors
    coll_dim = (
        coll_vectors[VECTOR_TEXT].size
        if isinstance(coll_vectors, dict)
        else coll_vectors.size
    )
    if int(coll_dim) != dim:
        raise ValueError(
            f"Embedding dim mismatch: incoming {dim} vs collection {coll_dim}. "
            f"Re-run with a matching embedder."
        )
    image_dim: int | None = None
    if image_embedding_map:
        image_dim = int(np.asarray(next(iter(image_embedding_map.values()))).reshape(-1).size)
        coll_image = coll_vectors.get(VECTOR_IMAGE) if isinstance(coll_vectors, dict) else None
        if coll_image is None:
            raise ValueError(
                f"Collection {collection_name!r} has no {VECTOR_IMAGE!r} vector space. "
                "Build the text index with image embeddings "
                "(scripts/rebuild_kb.py --table-image-model jina-v4) first."
            )
        if int(coll_image.size) != image_dim:
            raise ValueError(
                f"Image embedding dim mismatch: incoming {image_dim} vs "
                f"collection {coll_image.size}."
            )

    new_tokens_by_id: dict[str, list[str]] = {}

    def _iter_points() -> Iterable[Any]:
        for unit_id, item in qualifying:
            payload = _to_payload(item)
            payload["unit_id"] = unit_id
            new_tokens_by_id[unit_id] = _build_sparse_tokens(payload)

            vec = np.asarray(embedding_map[unit_id], dtype=np.float32).reshape(-1)
            if int(vec.size) != dim:
                raise ValueError(
                    f"Embedding dim mismatch for {unit_id}: {vec.size} vs {dim}"
                )
            point_vectors = {VECTOR_TEXT: vec.tolist()}
            image_vec = image_embedding_map.get(unit_id)
            if image_vec is not None:
                point_vectors[VECTOR_IMAGE] = np.asarray(image_vec, dtype=np.float32).reshape(-1).tolist()
                payload["image_embedding_ready"] = True
            yield qmodels.PointStruct(
                id=_qdrant_point_id(unit_id),
                vector=point_vectors,
                payload=payload,
            )

    _upsert_batches(client, collection_name, _iter_points(), batch_size=batch_size)
    num_new = len(new_tokens_by_id)

    # Merge BM25 sidecar -- preserve existing tokens, add ours.
    tokens_path = index_root / "bm25_tokens.json"
    existing_tokens: dict[str, list[str]] = {}
    if tokens_path.exists():
        existing_tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    existing_tokens.update(new_tokens_by_id)
    tokens_path.write_text(
        json.dumps(existing_tokens, ensure_ascii=False), encoding="utf-8"
    )

    # Append-mode manifest -- separate file so the original build manifest
    # survives intact for provenance.
    manifest_path = index_root / "append_manifest.json"
    history: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            history = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = [history]
        except Exception:  # noqa: BLE001 -- corrupted manifest, start fresh
            history = []
    history.append(
        {
            "appended_at": datetime.now(timezone.utc).isoformat(),
            "num_appended": num_new,
            "num_excluded": excluded_count,
            "num_missing_embeddings": missing_embedding_count,
            "embedding_dim": dim,
            "num_image_embeddings": len(
                [uid for uid, _ in qualifying if uid in image_embedding_map]
            ),
            "image_embedding_dim": image_dim,
            "items_path": str(items_file),
            "embeddings_path": str(emb_file),
            "item_ids_path": str(ids_file),
            "collection_name": collection_name,
            "qdrant": {
                "transport": "http" if qdrant_url else "embedded",
                "endpoint": qdrant_url or str(qdrant_storage),
            },
        }
    )
    manifest_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass

    return history[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the Qdrant KB index from Stage 5 outputs."
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--items", default=None)
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--item-ids", default=None)
    parser.add_argument("--index-path", default=None)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="If set, upsert to a running Qdrant server instead of embedded mode.",
    )
    parser.add_argument(
        "--qdrant-path",
        default=None,
        help="Embedded Qdrant storage directory (default: <index-path>/qdrant).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop and rebuild the collection if it already exists.",
    )
    args = parser.parse_args()

    manifest = build_index(
        data_root=args.data_root,
        items_path=args.items,
        embeddings_path=args.embeddings,
        item_ids_path=args.item_ids,
        index_path=args.index_path,
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))
