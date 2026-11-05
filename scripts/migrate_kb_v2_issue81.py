"""Migrate the issue-81 jina_v4 zip into the running Qdrant server, then
backfill case_record + tutorial_video stage5 embeddings as text-only points.

Run from the repo root with the user's conda env + KB overlay:

    PY=/home/atuin/b306dd/b306dd11/software/private/conda/envs/surgbench/bin/python
    PYTHONPATH=/home/atuin/b306dd/b306dd11/pysite_kb/lib/python3.10/site-packages \
      $PY scripts/migrate_kb_v2_issue81.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from surgagent.knowledge_base.ingest.index import (
    _build_sparse_tokens,
    _load_embeddings,
    _load_jsonl,
    _qdrant_point_id,
    _to_payload,
    _upsert_batches,
)
from surgagent.knowledge_base.ingest.purge import purge_records
from surgagent.knowledge_base.surgknow import VECTOR_IMAGE, VECTOR_TEXT


COLLECTION = "surgagent_kb_v2"
DIM = 2048
DEST_URL = "http://a0423.nhr.fau.de:6333"

REPO_ROOT = Path("/anvme/workspace/b306dd11-surggym/SurgAgentGym")
INDEX_DIR = REPO_ROOT / "surgagent/knowledge_base/data/derived/kb_v2/output/index"
ZIP_QDRANT = (
    REPO_ROOT
    / "surgagent/knowledge_base/data/derived/kb_v2/_inbox_issue81"
    / "jina_v4_kb_index_issue81_caption_mentions_2026-05-03/index/qdrant"
)
ZIP_BM25 = (
    REPO_ROOT
    / "surgagent/knowledge_base/data/derived/kb_v2/_inbox_issue81"
    / "jina_v4_kb_index_issue81_caption_mentions_2026-05-03/index/bm25_tokens.json"
)
HAN_STAGE5 = Path(
    "/anvme/workspace/b306dd13-surgagentgym/SurgAgentGym/"
    "surgagent/knowledge_base/data/derived/kb_v2/stage5_embeddings"
)
BACKFILL_SOURCES = ("case_record", "tutorial_video")


def create_collection(client) -> None:
    from qdrant_client.http import models as qmodels

    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION in existing:
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            VECTOR_TEXT: qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE),
            VECTOR_IMAGE: qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE),
        },
    )

    for field_name, schema in (
        ("source_type", qmodels.PayloadSchemaType.KEYWORD),
        ("source_id", qmodels.PayloadSchemaType.KEYWORD),
        ("source_family", qmodels.PayloadSchemaType.KEYWORD),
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
            collection_name=COLLECTION,
            field_name=field_name,
            field_schema=schema,
        )
    print(f"[setup] created '{COLLECTION}' on {DEST_URL} with named vectors text+image", flush=True)


def migrate_zip_points(dst_client) -> int:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels

    src = QdrantClient(path=str(ZIP_QDRANT))
    total = src.count(COLLECTION, exact=True).count
    print(f"[zip] source has {total} points; scrolling and upserting...", flush=True)

    batch: list[Any] = []
    pushed = 0
    offset = None
    BATCH_SIZE = 128
    SCROLL_PAGE = 256
    started = time.time()
    next_log = 5000

    while True:
        pts, offset = src.scroll(
            collection_name=COLLECTION,
            limit=SCROLL_PAGE,
            with_payload=True,
            with_vectors=True,
            offset=offset,
        )
        for p in pts:
            vec = p.vector if isinstance(p.vector, dict) else {VECTOR_TEXT: list(p.vector)}
            # Some zip points only have one named vector; pass through as-is.
            batch.append(
                qmodels.PointStruct(id=p.id, vector=vec, payload=p.payload or {})
            )
            if len(batch) >= BATCH_SIZE:
                dst_client.upsert(collection_name=COLLECTION, points=batch)
                pushed += len(batch)
                batch = []
                if pushed >= next_log:
                    elapsed = time.time() - started
                    print(f"[zip] {pushed}/{total} ({elapsed:.0f}s)", flush=True)
                    next_log += 5000
        if offset is None:
            break

    if batch:
        dst_client.upsert(collection_name=COLLECTION, points=batch)
        pushed += len(batch)

    src.close()
    print(f"[zip] done: pushed {pushed} points in {time.time()-started:.0f}s", flush=True)
    return pushed


def backfill_source(dst_client, source: str) -> tuple[int, dict[str, list[str]]]:
    """Read stage5 (items.jsonl + embeddings.npy + item_ids.json) for `source`
    and upsert text-only points. Returns (num_pushed, tokens_by_id).
    """
    from qdrant_client.http import models as qmodels

    src_dir = HAN_STAGE5 / source
    items_path = src_dir / "items.jsonl"
    embeddings_path = src_dir / "embeddings.npy"
    item_ids_path = src_dir / "item_ids.json"

    raw_items = _load_jsonl(items_path)
    purged_items = purge_records(raw_items, deduplicate=False)
    embedding_map = _load_embeddings(embeddings_path, item_ids_path)
    print(
        f"[backfill:{source}] items.jsonl rows={len(raw_items)} purged={len(purged_items)} "
        f"embeddings={len(embedding_map)}",
        flush=True,
    )

    qualifying: list[tuple[str, dict[str, Any]]] = []
    excluded = 0
    missing = 0
    for item in purged_items:
        if item.get("exclude_from_retrieval"):
            excluded += 1
            continue
        unit_id = str(item.get("item_id") or item.get("id") or "")
        if not unit_id or unit_id not in embedding_map:
            missing += 1
            continue
        qualifying.append((unit_id, item))

    print(
        f"[backfill:{source}] qualifying={len(qualifying)} excluded={excluded} missing={missing}",
        flush=True,
    )

    tokens_by_id: dict[str, list[str]] = {}

    def _iter_points() -> Iterable[Any]:
        for unit_id, item in qualifying:
            payload = _to_payload(item)
            payload["unit_id"] = unit_id
            tokens_by_id[unit_id] = _build_sparse_tokens(payload)
            vec = np.asarray(embedding_map[unit_id], dtype=np.float32).reshape(-1)
            if int(vec.size) != DIM:
                raise ValueError(f"dim mismatch for {unit_id}: {vec.size} vs {DIM}")
            yield qmodels.PointStruct(
                id=_qdrant_point_id(unit_id),
                vector={VECTOR_TEXT: vec.tolist()},
                payload=payload,
            )

    _upsert_batches(dst_client, COLLECTION, _iter_points(), batch_size=128)
    return len(tokens_by_id), tokens_by_id


def write_bm25(merged: dict[str, list[str]]) -> Path:
    out = INDEX_DIR / "bm25_tokens.json"
    out.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"[bm25] wrote {len(merged)} entries to {out}", flush=True)
    return out


def write_manifest(num_zip: int, num_backfill: dict[str, int]) -> Path:
    out = INDEX_DIR / "manifest.json"
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "build_kind": "issue81_zip_migration_plus_backfill",
        "collection_name": COLLECTION,
        "embedding_dim": DIM,
        "vectors": {"text": DIM, "image": DIM},
        "qdrant": {"transport": "http", "endpoint": DEST_URL},
        "sources": {
            "zip": {
                "path": str(ZIP_QDRANT),
                "points": num_zip,
                "build": "jina_v4_kb_index_issue81_caption_mentions_2026-05-03",
            },
            "backfill": {
                "stage5_root": str(HAN_STAGE5),
                "sources": num_backfill,
            },
        },
    }
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] wrote {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest-url", default=DEST_URL)
    parser.add_argument("--skip-create", action="store_true")
    parser.add_argument("--skip-zip", action="store_true")
    parser.add_argument("--skip-backfill", action="store_true")
    args = parser.parse_args()

    from qdrant_client import QdrantClient

    dst = QdrantClient(url=args.dest_url, timeout=120)

    if not args.skip_create:
        create_collection(dst)

    num_zip = 0
    if not args.skip_zip:
        num_zip = migrate_zip_points(dst)

    backfill_counts: dict[str, int] = {}
    backfill_tokens: dict[str, list[str]] = {}
    if not args.skip_backfill:
        for source in BACKFILL_SOURCES:
            n, toks = backfill_source(dst, source)
            backfill_counts[source] = n
            backfill_tokens.update(toks)

    server_total = dst.count(COLLECTION, exact=True).count
    print(f"\n[verify] server total = {server_total}", flush=True)
    print(f"[verify] zip pushed   = {num_zip}", flush=True)
    print(f"[verify] backfill     = {backfill_counts} (sum={sum(backfill_counts.values())})", flush=True)

    if not args.skip_zip and not args.skip_backfill:
        zip_tokens = json.loads(ZIP_BM25.read_text(encoding="utf-8"))
        merged = dict(zip_tokens)
        merged.update(backfill_tokens)
        write_bm25(merged)
        write_manifest(num_zip, backfill_counts)

    dst.close()


if __name__ == "__main__":
    main()
