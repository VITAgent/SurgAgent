#!/usr/bin/env python3
"""Build unified JSONL tasks via :mod:`benchmarks.task_builder`.

``--split pilot`` (default) for any dataset:

1. Runs preprocess in a temp dir, then copies only ``labels/``, ``templates/``,
   and capped ``pilot/*.jsonl`` into ``{output_root}``.  **Does not** keep
   ``train/`` / ``val`` / ``test`` under that dataset (removes stale dirs).
2. Default **20 lines per task** in ``pilot/``; ``--pilot-max-per-task 0`` = full
   lines.  Source: CholecT50 ``val``, HeiChole ``train``, Cholec80-CVS ``test``,
   Cataract-101 ``train``.
3. CholecT50 only: also merges ``pilot/*.jsonl`` into ``tasks/pilot.jsonl``.

For ``train`` / ``val`` / ``test`` splits, use ``--split <name>`` — output goes
directly under ``{output_root}/<dataset>/<split>/``.

Example::

    python scripts/build_tasks.py --dataset CholecT50 --split pilot \\
        --output-root data --cholect50-source raw_data/cholect50-challenge-val

See ``--help`` for dataset-specific flags.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.task_builder import TaskBuilder


def main() -> int:
    p = argparse.ArgumentParser(description="Build tasks JSONL via preprocess wrappers")
    p.add_argument("--dataset", required=True, help="e.g. CholecT50, heichole, cholec80-CVS, cataract101")
    p.add_argument(
        "--split",
        default="pilot",
        help=(
            "pilot: only labels + templates + pilot/ (no train|val|test dirs). "
            "Other values are dataset-specific splits (e.g., train, val, test, or all when supported) "
            "and are passed through to TaskBuilder; see dataset-specific flags for details."
        ),
    )
    p.add_argument("--output-root", type=Path, default=Path("data"), help="Dataset output root (default: data)")

    p.add_argument(
        "--cholect50-source",
        type=Path,
        default=None,
        help="CholecT50 raw root (required for CholecT50)",
    )
    p.add_argument("--cholect50-tasks", nargs="*", default=None, help="Subset of task names; default all four")
    p.add_argument(
        "--cholect50-media-mode",
        default="image",
        choices=["image", "video", "both"],
    )
    p.add_argument("--cholect50-max-tasks", type=int, default=None)
    p.add_argument("--pilot-out", type=Path, default=None, help="Override path for merged pilot.jsonl")
    p.add_argument(
        "--pilot-max-per-task",
        type=int,
        default=20,
        help="With --split pilot: max JSON lines per task file (default 20). Use 0 for full copy.",
    )

    p.add_argument("--heichole-source-dir", type=Path, default=None)
    p.add_argument("--heichole-require-frames", action="store_true")

    p.add_argument("--cholec80cvs-xlsx", type=Path, default=None)
    p.add_argument("--cholec80cvs-frames-root", type=Path, default=None)

    p.add_argument("--cataract101-videos-csv", type=Path, default=None)
    p.add_argument("--cataract101-annotations-csv", type=Path, default=None)

    p.add_argument("--json-summary", action="store_true", help="Print machine-readable summary to stdout")

    args = p.parse_args()
    builder = TaskBuilder(args.output_root)

    try:
        summary = builder.build(
            args.dataset,
            split=args.split,
            cholect50_source=args.cholect50_source,
            cholect50_tasks=list(args.cholect50_tasks) if args.cholect50_tasks else None,
            cholect50_media_mode=args.cholect50_media_mode,
            cholect50_max_tasks=args.cholect50_max_tasks,
            heichole_source_dir=args.heichole_source_dir,
            heichole_require_frames=args.heichole_require_frames,
            cholec80cvs_xlsx=args.cholec80cvs_xlsx,
            cholec80cvs_frames_root=args.cholec80cvs_frames_root,
            cataract101_videos_csv=args.cataract101_videos_csv,
            cataract101_annotations_csv=args.cataract101_annotations_csv,
            pilot_out=args.pilot_out,
            pilot_max_per_task=args.pilot_max_per_task,
        )
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        for k, v in summary.items():
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
