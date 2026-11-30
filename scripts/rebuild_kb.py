"""KB-v2 rebuild entrypoint.

Public stages:
    1. Input Classification
    2. Layout Parsing
    3. Figure / Table Handling
    4. Chunking + Hierarchy Reconstruction
    5. Metadata Annotation + Text Embedding
    Output. Flat Vector Store finalizer

Examples:
    python scripts/rebuild_kb.py
    python scripts/rebuild_kb.py --from-stage stage3 --to-stage output
    python scripts/rebuild_kb.py --sources sages_guidelines statpearls --resume
    python scripts/rebuild_kb.py --to-stage stage5 --embed-model sentence-transformers
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from surgagent.knowledge_base.ingest._paths import kb_v2_stage_dir
from surgagent.knowledge_base.ingest.staged_pipeline import (
    DEFAULT_SOURCE_SELECTION,
    PUBLIC_STAGE_ORDER,
    build_stage_output_index,
    ensure_stage_dependencies,
    run_stage1_classification,
    run_stage2_layout,
    run_stage3_visual_handling,
    run_stage4_chunking,
    run_stage5_metadata_embedding,
)


STAGE_ALIASES = {
    "stage1": "stage1",
    "classify": "stage1",
    "classification": "stage1",
    "stage2": "stage2",
    "layout": "stage2",
    "parse": "stage2",
    "stage3": "stage3",
    "elements": "stage3",
    "visual": "stage3",
    "stage4": "stage4",
    "chunk": "stage4",
    "chunking": "stage4",
    "stage5": "stage5",
    "embed": "stage5",
    "embedding": "stage5",
    "output": "output",
    "index": "output",
}


def _normalize_stage_name(name: str) -> str:
    key = str(name or "").strip().lower()
    if key not in STAGE_ALIASES:
        valid = ", ".join(sorted(STAGE_ALIASES))
        raise ValueError(f"Unknown stage {name!r}. Choose from: {valid}")
    return STAGE_ALIASES[key]


def _resolve_stage_span(from_stage: str, to_stage: str) -> list[str]:
    start = _normalize_stage_name(from_stage)
    end = _normalize_stage_name(to_stage)
    start_idx = PUBLIC_STAGE_ORDER.index(start)
    end_idx = PUBLIC_STAGE_ORDER.index(end)
    if start_idx > end_idx:
        raise ValueError(f"--from-stage {from_stage} cannot come after --to-stage {to_stage}")
    return list(PUBLIC_STAGE_ORDER[start_idx : end_idx + 1])


def _selected_sources(args: argparse.Namespace) -> list[str]:
    selected = list(args.sources or DEFAULT_SOURCE_SELECTION)
    if args.skip_guidelines:
        selected = [
            value for value in selected
            if value not in {"guidelines", "sages_guidelines", "tg18_guidelines", "wses_guidelines"}
        ]
    if args.skip_statpearls:
        selected = [value for value in selected if value not in {"statpearls"}]
    if args.skip_cases:
        selected = [value for value in selected if value not in {"cases", "cholect50_case_library"}]
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rebuild the KB-v2 staged ingest pipeline.")
    parser.add_argument(
        "--from-stage",
        default="stage1",
        help="First stage to run (default: stage1). Aliases: classify, layout, visual, chunk, embed, output/index.",
    )
    parser.add_argument(
        "--to-stage",
        default="output",
        help="Last stage to run (default: output).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help=(
            "Optional source subset. Examples: sages_guidelines tg18_guidelines "
            "statpearls books open_manual_surgery. The CholecT50 case library "
            "(cholect50_case_library, train split only) is opt-in; SurgWiki case "
            "records come from build_dataset_chunks.py + ingest_legacy_kb.py."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing stage artifacts where present.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=512,
        help="Target tokens per text chunk in stage 4 (default: 512).",
    )
    parser.add_argument(
        "--embed-model",
        default="jina-v4",
        choices=["medcpt", "text-embedding-3", "sentence-transformers", "jina-v4"],
        help="Embedding model used in stage 5 (default: jina-v4).",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Optional embedding dimension override.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Embedding batch size for stage 5.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Embedding device override (cuda, mps, cpu).",
    )
    parser.add_argument(
        "--remote-endpoint",
        default=None,
        help=(
            "Hosted embed-server URL (e.g. http://localhost:8080). When set, "
            "stage 5 routes all encoding through the server instead of loading "
            "the model locally (see scripts/embed_server.py)."
        ),
    )
    parser.add_argument(
        "--remote-api-key-env",
        default=None,
        help=(
            "Name of an env var holding a bearer token for the remote endpoint "
            "(e.g. EMBED_SERVER_API_KEY)."
        ),
    )
    parser.add_argument(
        "--table-text-mode",
        default="caption-first",
        choices=["legacy", "caption-first"],
        help="How table text is built for embeddings (default: caption-first).",
    )
    parser.add_argument(
        "--table-image-model",
        default="jina-v4",
        choices=["none", "jina-v4", "colpali"],
        help=(
            "Image embeddings for table and figure crops (default: jina-v4, "
            "the same vector space as the text). 'none' builds a text-only "
            "index without the image vector space."
        ),
    )
    parser.add_argument(
        "--table-image-model-name",
        default="vidore/colpali-v1.3",
        help="Hugging Face model id for legacy ColPali sidecars.",
    )
    parser.add_argument(
        "--table-image-batch-size",
        type=int,
        default=2,
        help="Batch size for visual image embedding.",
    )
    parser.add_argument(
        "--skip-guidelines",
        action="store_true",
        help="Compatibility flag: exclude guideline sources.",
    )
    parser.add_argument(
        "--skip-statpearls",
        action="store_true",
        help="Compatibility flag: exclude StatPearls sources.",
    )
    parser.add_argument(
        "--skip-cases",
        action="store_true",
        help="Exclude the opt-in case-library source if it was selected.",
    )
    parser.add_argument(
        "--stop-after",
        default=None,
        help="Compatibility alias for --to-stage.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.stop_after and args.to_stage == "output":
        args.to_stage = args.stop_after

    selected_sources = _selected_sources(args)
    stage_span = _resolve_stage_span(args.from_stage, args.to_stage)
    if stage_span[0] != "stage1":
        ensure_stage_dependencies(stage_span[0])

    started = time.time()
    print("KB-v2 rebuild")
    print(f"  stages : {' -> '.join(stage_span)}")
    print(f"  sources: {', '.join(selected_sources) if selected_sources else '(none)'}")
    print(f"  root   : {kb_v2_stage_dir('stage1').parent}")

    for stage in stage_span:
        print("\n" + "=" * 72)
        print(f"RUNNING {stage.upper()}")
        print("=" * 72)

        if stage == "stage1":
            classified_path, manifest_path = run_stage1_classification(
                selected_sources=selected_sources,
                resume=args.resume,
            )
            print(f"  classified: {classified_path}")
            print(f"  manifest  : {manifest_path}")
        elif stage == "stage2":
            out_root, manifest_path = run_stage2_layout(resume=args.resume)
            print(f"  layout root: {out_root}")
            print(f"  manifest   : {manifest_path}")
        elif stage == "stage3":
            out_root, manifest_path = run_stage3_visual_handling(resume=args.resume)
            print(f"  elements root: {out_root}")
            print(f"  manifest     : {manifest_path}")
        elif stage == "stage4":
            out_root, manifest_path = run_stage4_chunking(
                target_tokens=args.target_tokens,
                resume=args.resume,
            )
            print(f"  chunks root: {out_root}")
            print(f"  manifest   : {manifest_path}")
        elif stage == "stage5":
            remote_api_key: str | None = None
            if args.remote_api_key_env:
                import os as _os  # noqa: PLC0415
                remote_api_key = _os.environ.get(args.remote_api_key_env)
            out_root, manifest_path = run_stage5_metadata_embedding(
                embed_model=args.embed_model,
                embed_dim=args.embed_dim,
                batch_size=args.batch_size,
                device=args.device,
                table_text_mode=args.table_text_mode,
                table_image_model=args.table_image_model,
                table_image_model_name=args.table_image_model_name,
                table_image_batch_size=args.table_image_batch_size,
                remote_endpoint=args.remote_endpoint,
                remote_api_key=remote_api_key,
                resume=args.resume,
            )
            print(f"  embeddings root: {out_root}")
            print(f"  manifest       : {manifest_path}")
        elif stage == "output":
            manifest = build_stage_output_index(resume=args.resume)
            print(f"  output manifest: {kb_v2_stage_dir('output') / 'manifest.json'}")
            print(f"  output root    : {kb_v2_stage_dir('output')}")
            # On --resume the cached manifest is the prior index manifest itself
            # (no nested "index_manifest" key), so fall back to "num_records"
            # at the top level to stay compatible with both shapes.
            index_manifest = manifest.get("index_manifest", manifest)
            num_records = index_manifest.get("num_records")
            if num_records is not None:
                print(f"  num records    : {num_records}")

    elapsed = time.time() - started
    print(f"\nKB-v2 rebuild complete in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
