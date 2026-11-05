#!/usr/bin/env python3
"""Remove incomplete episodic records from result JSONLs.

This is useful before resuming a batch run: completed records remain in place
and can be skipped, while failed/incomplete records are removed so the runner
submits them again. A one-time backup is written before each modified file.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="Result JSONL files to clean")
    parser.add_argument("--write", action="store_true", help="Write cleaned files")
    parser.add_argument(
        "--backup-suffix",
        default=".before_incomplete_prune.bak",
        help="Suffix for one-time backup files when --write is set",
    )
    parser.add_argument(
        "--drop-missing-ground-truth",
        action="store_true",
        help="Also remove records without metadata.ground_truth",
    )
    return parser.parse_args()


def _is_complete(row: dict[str, Any], *, drop_missing_ground_truth: bool) -> bool:
    if not bool(row.get("terminated") or row.get("truncated")):
        return False
    if drop_missing_ground_truth and "ground_truth" not in (row.get("metadata") or {}):
        return False
    return True


def _task_name(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    return str(metadata.get("task") or "unknown")


def _clean_file(path: Path, *, write: bool, backup_suffix: str, drop_missing_ground_truth: bool) -> dict[str, Any]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if _is_complete(row, drop_missing_ground_truth=drop_missing_ground_truth):
                kept.append(row)
            else:
                dropped.append(row)

    if write and dropped:
        backup = path.with_suffix(path.suffix + backup_suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
        with path.open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    return {
        "path": str(path),
        "kept": len(kept),
        "dropped": len(dropped),
        "dropped_by_task": dict(Counter(_task_name(row) for row in dropped)),
        "write": write,
    }


def main() -> None:
    args = _parse_args()
    summaries = [
        _clean_file(
            Path(result),
            write=args.write,
            backup_suffix=args.backup_suffix,
            drop_missing_ground_truth=args.drop_missing_ground_truth,
        )
        for result in args.results
    ]
    print(json.dumps({"files": summaries}, indent=2))


if __name__ == "__main__":
    main()
