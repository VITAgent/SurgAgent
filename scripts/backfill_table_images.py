#!/usr/bin/env python3
"""CLI for table-image backfill over the MinerU-parsed KB source data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from surgagent.knowledge_base.ingest._paths import SOURCE_DATA_ROOT  # noqa: E402
from surgagent.knowledge_base.ingest.table_image_backfill import (  # noqa: E402
    DEFAULT_SOURCE_ORDER,
    export_markdown_versions,
    run_table_image_backfill,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill table markdown/html from saved table images.")
    parser.add_argument(
        "--root",
        type=Path,
        default=SOURCE_DATA_ROOT,
        help="KB source-data root with MinerU-parsed outputs (default: %(default)s)",
    )
    parser.add_argument("--source", action="append", dest="sources", help="Limit to one or more sources")
    parser.add_argument("--entry-id", default=None, help="Limit to a single document entry id")
    parser.add_argument("--limit", type=int, default=None, help="Stop after N processed documents")
    parser.add_argument("--dry-run", action="store_true", help="Do not write enriched JSON or manifest files")
    parser.add_argument(
        "--output-filename",
        default="parsed_elements.enriched.json",
        help="Per-document output filename",
    )
    parser.add_argument(
        "--write-markdown-versions",
        action="store_true",
        help="Write per-table markdown comparison files with image links and regenerated markdown v2",
    )
    parser.add_argument(
        "--markdown-input-filename",
        default="parsed_elements.enriched.json",
        help="JSON input filename used when writing markdown comparison files",
    )
    parser.add_argument(
        "--markdown-output-dirname",
        default="tables_md_agent_v2",
        help="Per-document directory name for markdown comparison files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root
    sources = tuple(args.sources) if args.sources else DEFAULT_SOURCE_ORDER
    if args.write_markdown_versions:
        manifest = export_markdown_versions(
            root=root,
            sources=sources,
            input_filename=args.markdown_input_filename,
            output_dirname=args.markdown_output_dirname,
            entry_id=args.entry_id,
            limit=args.limit,
        )
    else:
        manifest = run_table_image_backfill(
            root=root,
            sources=sources,
            dry_run=args.dry_run,
            entry_id=args.entry_id,
            limit=args.limit,
            output_filename=args.output_filename,
        )
    print(json.dumps(manifest["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
