#!/usr/bin/env python3
"""Ingest pre-segmented case_record + tutorial_video chunks into surgagent_kb_v2.

Incremental upsert into an existing index:
    1. Load chunks (legacy_chunks.iter_*) and resolve their frame paths.
    2. Map each chunk to an index item dict (chunk_to_item).
    3. Embed the text (transcript / case statement) with jina-v4
       (embed_legacy_text). Tutorial-video frames additionally get one
       jina-v4 image vector per clip (embed_clip_frames); case-record frames
       only ride along in the payload as ``image_paths``.
    4. Per-source artifacts are written to
       ``surgagent/knowledge_base/data/derived/kb_v2/stage5_embeddings/<source>/``
       so full rebuilds via ``staged_pipeline.build_stage_output_index``
       pick up these sources automatically.
    5. ``append_to_index`` upserts into the existing ``surgagent_kb_v2``
       collection without touching the text-document points.

All path defaults are relative to the repository root and match the output
locations of ``scripts/knowledge_base/build_dataset_chunks.py`` and
``scripts/knowledge_base/build_surglavi_chunks.py``.

Usage:
    python scripts/ingest_legacy_kb.py --source-type all

    # Data kept elsewhere:
    python scripts/ingest_legacy_kb.py --source-type all \\
        --source-root <dir with case_record_curated/ and tutorial_video/ chunk JSONLs> \\
        --data-root   <dataset frame root, i.e. the repo's data/ layout> \\
        --repo-root   <root that tutorial frame_ids are relative to>

    # Smoke (50 chunks mix of case + tutorial)
    python scripts/ingest_legacy_kb.py --source-type all --limit 25
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from surgagent.knowledge_base.ingest._paths import KB_V2_ROOT, kb_v2_stage_dir  # noqa: E402
from surgagent.knowledge_base.ingest.embed import (  # noqa: E402
    create_embedder,
    embed_clip_frames,
    embed_legacy_text,
)
from surgagent.knowledge_base.ingest.index import DEFAULT_COLLECTION, append_to_index  # noqa: E402
from surgagent.knowledge_base.ingest.legacy_chunks import (  # noqa: E402
    CASE_RECORD_SOURCE_ID,
    TUTORIAL_VIDEO_SOURCE_ID,
    chunk_to_item,
    iter_case_record_chunks,
    iter_tutorial_video_chunks,
)


_DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "raw_data" / "knowledge_base" / "chunks"
_DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
_DEFAULT_REPO_ROOT = PROJECT_ROOT


# One representative per label set, written by select_case_representatives.py.
CASE_RECORD_SUBDIR = "case_record_curated"


def _load_case_items(
    source_root: Path,
    data_root: Path,
    *,
    limit: int | None,
    case_subdir: str = CASE_RECORD_SUBDIR,
) -> list[dict]:
    """Sweep all <case_subdir>/*_chunks.jsonl, take up to ``limit`` per file.

    ``limit`` here is per-source-file; the overall sweep returns roughly
    ``limit * 11`` items. For a tight smoke run the caller should pass a
    small number (e.g. 5).
    """
    case_dir = source_root / case_subdir
    if not case_dir.is_dir():
        return []
    items: list[dict] = []
    for jsonl in sorted(case_dir.glob("*_chunks.jsonl")):
        n = 0
        for chunk in iter_case_record_chunks(jsonl, data_root=data_root):
            items.append(chunk_to_item(chunk))
            n += 1
            if limit is not None and n >= limit:
                break
    return items


def _load_tutorial_items(
    source_root: Path,
    repo_root: Path,
    *,
    limit: int | None,
) -> list[dict]:
    jsonl = source_root / "tutorial_video" / "surglavi_chunks.jsonl"
    if not jsonl.is_file():
        return []
    items: list[dict] = []
    for chunk in iter_tutorial_video_chunks(jsonl, repo_root=repo_root):
        items.append(chunk_to_item(chunk))
        if limit is not None and len(items) >= limit:
            break
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--source-type",
        choices=("case", "tutorial", "all"),
        default="tutorial",
        help=("Which side(s) to ingest (default: tutorial). Pass 'case' or "
              "'all' to ingest case_record chunks as well."),
    )
    parser.add_argument(
        "--source-root", type=Path, default=_DEFAULT_SOURCE_ROOT,
        help="Path to raw_data/knowledge_base/chunks (pre-segmented chunk JSONLs).",
    )
    parser.add_argument(
        "--case-subdir", default=CASE_RECORD_SUBDIR,
        help=("Sub-directory of --source-root with the case_record chunk JSONLs "
              "(default: %(default)s, the output of "
              "scripts/knowledge_base/select_case_representatives.py)."),
    )
    parser.add_argument(
        "--data-root", type=Path, default=_DEFAULT_DATA_ROOT,
        help="Path to data/ (canonical dataset frames; case_record frame resolver uses this).",
    )
    parser.add_argument(
        "--repo-root", type=Path, default=_DEFAULT_REPO_ROOT,
        help=("Path that tutorial_video frame_ids are relative to. "
              "Typically the SurgAgentGym workspace root that contains "
              "raw_data/knowledge_base/surglavi/frames/."),
    )
    parser.add_argument(
        "--stage5-root", type=Path, default=None,
        help=("Per-source artifact dir; defaults to "
              "surgagent/knowledge_base/data/derived/kb_v2/stage5_embeddings/."),
    )
    parser.add_argument(
        "--index-path", type=Path, default=None,
        help=("Existing KB index dir (must contain qdrant/ + bm25_tokens.json); "
              "defaults to KB_V2_ROOT/output/index."),
    )
    parser.add_argument(
        "--collection-name", default=DEFAULT_COLLECTION,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION}).",
    )
    parser.add_argument(
        "--qdrant-url", default=None,
        help="If set, target a remote Qdrant server instead of embedded mode.",
    )
    parser.add_argument(
        "--embed-model", default="jina-v4",
        help="Registry key for the text embedder (default: jina-v4).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Embedding batch size (default: 64).",
    )
    parser.add_argument(
        "--frames-per-clip", type=int, default=4,
        help=("Tutorial frames per clip that are image-embedded and mean-pooled "
              "into the clip's image vector (default: %(default)s, the frames "
              "retrieve() shows). 0 disables frame embeddings."),
    )
    parser.add_argument(
        "--image-batch-size", type=int, default=8,
        help="Frames per image-encoder batch (default: %(default)s).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help=("Per-source-file row cap for smoke runs. case=N → N per dataset (≤11N). "
              "tutorial=N → N total. Omit for full ingest."),
    )
    parser.add_argument(
        "--upsert-batch-size", type=int, default=256,
        help="Qdrant upsert batch size (default: 256).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load + embed but skip Qdrant upsert (writes per-source artifacts only).",
    )
    args = parser.parse_args()

    stage5_root = (
        args.stage5_root if args.stage5_root is not None
        else kb_v2_stage_dir("stage5")
    )
    index_path = (
        args.index_path if args.index_path is not None
        else KB_V2_ROOT / "output" / "index"
    )

    sources: list[tuple[str, list[dict]]] = []
    if args.source_type in ("case", "all"):
        case_items = _load_case_items(
            args.source_root, args.data_root, limit=args.limit, case_subdir=args.case_subdir
        )
        sources.append((CASE_RECORD_SOURCE_ID, case_items))
        print(f"[ingest] loaded {len(case_items)} case_record items "
              f"(limit per file: {args.limit})", flush=True)
    if args.source_type in ("tutorial", "all"):
        tut_items = _load_tutorial_items(args.source_root, args.repo_root, limit=args.limit)
        sources.append((TUTORIAL_VIDEO_SOURCE_ID, tut_items))
        print(f"[ingest] loaded {len(tut_items)} tutorial_video items "
              f"(limit total: {args.limit})", flush=True)

    if not any(items for _, items in sources):
        print("[ingest] nothing to do (no items loaded).", file=sys.stderr)
        return 1

    # Embedder is loaded once across both sources
    print(f"[ingest] loading embedder: {args.embed_model}", flush=True)
    t0 = time.time()
    embedder = create_embedder(model=args.embed_model)
    print(f"[ingest] embedder ready in {time.time() - t0:.1f}s "
          f"(dim={embedder.dim})", flush=True)

    upsert_results: list[dict] = []
    for source_id, items in sources:
        if not items:
            continue
        out_dir = stage5_root / source_id
        print(f"\n[ingest] === {source_id}: embed {len(items)} items → {out_dir}", flush=True)
        report = embed_legacy_text(
            items, out_dir, embedder, batch_size=args.batch_size,
        )
        image_report = None
        if source_id == TUTORIAL_VIDEO_SOURCE_ID and args.frames_per_clip > 0:
            print(f"[ingest] embed tutorial frames ({args.frames_per_clip} per clip)", flush=True)
            image_report = embed_clip_frames(
                items, out_dir, embedder,
                frames_per_clip=args.frames_per_clip,
                batch_size=args.image_batch_size,
            )
        if args.dry_run:
            print(f"[ingest] dry-run: skipping upsert for {source_id}", flush=True)
            continue
        print(f"[ingest] upsert {report['num_items']} → "
              f"{args.collection_name}", flush=True)
        manifest = append_to_index(
            items_path=report["items_path"],
            embeddings_path=report["embeddings_path"],
            item_ids_path=report["item_ids_path"],
            index_path=index_path,
            collection_name=args.collection_name,
            qdrant_url=args.qdrant_url,
            batch_size=args.upsert_batch_size,
            image_embeddings_path=image_report["embeddings_path"] if image_report else None,
            image_item_ids_path=image_report["item_ids_path"] if image_report else None,
        )
        upsert_results.append({"source": source_id, "manifest": manifest})

    print("\n[ingest] DONE")
    for r in upsert_results:
        print(f"  {r['source']}: appended {r['manifest']['num_appended']} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
