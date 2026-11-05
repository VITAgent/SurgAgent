"""Partial re-embed of table chunks enriched by ingest.table_mentions (#81).

Loads enriched stage-4 chunks, locates the corresponding rows in
``stage5_embeddings/<src>/`` and ``output/_merged/``, merges the new
``mentions``/``description``/``text`` fields into the items, regenerates the
caption-first embed text, re-encodes with MedCPT-Article-Encoder, splices the
new vectors into both the per-source and merged embedding arrays, then rebuilds
the Qdrant index. Non-table and unchanged-table rows are untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surgagent.knowledge_base.ingest._paths import kb_v2_stage_dir
from surgagent.knowledge_base.ingest.embed import MedCPTEmbedder, _build_embedding_text
from surgagent.knowledge_base.ingest.index import build_index


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _enriched_by_item_id(stage4_root: Path) -> dict[str, dict]:
    """Return item_id -> chunk fields only for chunks with mentions populated."""
    out: dict[str, dict] = {}
    for src_dir in sorted(p for p in stage4_root.iterdir() if p.is_dir()):
        chunks_path = src_dir / "chunks.jsonl"
        if not chunks_path.exists():
            continue
        for chunk in _read_jsonl(chunks_path):
            if not chunk.get("mentions"):
                continue
            item_id = chunk.get("item_id") or chunk.get("id") or chunk.get("chunk_id")
            if not item_id:
                continue
            out[str(item_id)] = {
                "mentions": chunk["mentions"],
                "description": chunk.get("description"),
                "text": chunk.get("text"),
            }
    return out


def _update_source(
    src_dir: Path,
    enrichments: dict[str, dict],
    embedder: MedCPTEmbedder,
) -> tuple[int, list[tuple[str, np.ndarray]]]:
    items_path = src_dir / "items.jsonl"
    emb_path = src_dir / "embeddings.npy"
    ids_path = src_dir / "item_ids.json"
    if not (items_path.exists() and emb_path.exists() and ids_path.exists()):
        return 0, []

    items = _read_jsonl(items_path)
    embeddings = np.load(str(emb_path)).astype(np.float32)
    item_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    id_to_row = {str(iid): idx for idx, iid in enumerate(item_ids)}

    targets: list[tuple[str, int, dict]] = []
    for item in items:
        item_id = str(item.get("item_id") or "")
        if item_id in enrichments and item_id in id_to_row:
            patch = enrichments[item_id]
            item["mentions"] = patch["mentions"]
            if patch.get("description"):
                item["description"] = patch["description"]
            if patch.get("text"):
                item["text"] = patch["text"]
            targets.append((item_id, id_to_row[item_id], item))

    if not targets:
        return 0, []

    texts = [_build_embedding_text(item, table_text_mode="caption-first") for _, _, item in targets]
    new_vecs = embedder.encode_batch(texts)

    updated: list[tuple[str, np.ndarray]] = []
    for (item_id, row_idx, _), vec in zip(targets, new_vecs):
        embeddings[row_idx] = vec.astype(np.float32)
        updated.append((item_id, vec.astype(np.float32)))

    _write_jsonl(items_path, items)
    np.save(str(emb_path), embeddings)
    return len(targets), updated


def _update_merged(
    merge_root: Path,
    enrichments: dict[str, dict],
    vec_by_id: dict[str, np.ndarray],
) -> int:
    items_path = merge_root / "items.jsonl"
    emb_path = merge_root / "embeddings.npy"
    ids_path = merge_root / "item_ids.json"

    items = _read_jsonl(items_path)
    embeddings = np.load(str(emb_path)).astype(np.float32)
    item_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    id_to_row = {str(iid): idx for idx, iid in enumerate(item_ids)}

    updated = 0
    for item in items:
        item_id = str(item.get("item_id") or "")
        if item_id not in enrichments or item_id not in vec_by_id:
            continue
        patch = enrichments[item_id]
        item["mentions"] = patch["mentions"]
        if patch.get("description"):
            item["description"] = patch["description"]
        if patch.get("text"):
            item["text"] = patch["text"]
        embeddings[id_to_row[item_id]] = vec_by_id[item_id]
        updated += 1

    _write_jsonl(items_path, items)
    np.save(str(emb_path), embeddings)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage4-root", type=Path, default=None)
    parser.add_argument("--stage5-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--no-rebuild-index",
        dest="rebuild_index",
        action="store_false",
        default=True,
        help="Skip rebuilding the Qdrant index after re-embedding (default: rebuild).",
    )
    args = parser.parse_args(argv)

    stage4_root = args.stage4_root or kb_v2_stage_dir("stage4")
    stage5_root = args.stage5_root or kb_v2_stage_dir("stage5")
    # kb_v2_stage_dir("output") returns .../output/index; we want .../output/.
    output_root = args.output_root or kb_v2_stage_dir("output").parent

    enrichments = _enriched_by_item_id(stage4_root)
    print(f"Enriched stage-4 chunks with mentions: {len(enrichments)}")
    if not enrichments:
        print("Nothing to re-embed.")
        return 0

    embedder = MedCPTEmbedder()

    total_reembedded = 0
    vec_by_id: dict[str, np.ndarray] = {}
    for src_dir in sorted(p for p in stage5_root.iterdir() if p.is_dir()):
        count, updated_pairs = _update_source(src_dir, enrichments, embedder)
        if count:
            print(f"  {src_dir.name}: re-embedded {count}")
            total_reembedded += count
            for item_id, vec in updated_pairs:
                vec_by_id[item_id] = vec

    print(f"Total re-embedded: {total_reembedded}")

    merge_root = output_root / "_merged"
    merged_count = _update_merged(merge_root, enrichments, vec_by_id)
    print(f"Merged: updated {merged_count} items/vectors in {merge_root}")

    if args.rebuild_index:
        merged_items_path = merge_root / "items.jsonl"
        merged_emb_path = merge_root / "embeddings.npy"
        merged_ids_path = merge_root / "item_ids.json"
        table_emb_path = merge_root / "table_image_embeddings.npy"
        table_ids_path = merge_root / "table_image_item_ids.json"

        import shutil
        index_dir = output_root / "index"
        if index_dir.exists():
            shutil.rmtree(index_dir)
        # Clean stale top-level qdrant/bm25 if a prior buggy run wrote them there.
        for stale in (output_root / "qdrant", output_root / "bm25_tokens.json", output_root / "manifest.json"):
            if stale.is_dir():
                shutil.rmtree(stale)
            elif stale.is_file():
                stale.unlink()

        manifest = build_index(
            items_path=merged_items_path,
            embeddings_path=merged_emb_path,
            item_ids_path=merged_ids_path,
            table_image_embeddings_path=table_emb_path if table_emb_path.exists() else None,
            table_image_item_ids_path=table_ids_path if table_ids_path.exists() else None,
            index_path=index_dir,
            collection_name="surgagent_kb_v2",
            force=True,
        )
        print(f"Rebuilt Qdrant index: {manifest.get('num_records')} records")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
