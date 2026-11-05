#!/usr/bin/env python3
"""Backfill missing ``metadata.ground_truth`` in episodic result JSONLs.

OpenAI batch-loop results produced before 2026-04-30 may have lost ground truth
when rebuilding records from ``TaskInstance.to_dict()`` payloads. This script
repairs only metadata by looking up each ``task_id`` in source task JSONLs.
Predictions, rewards, trajectories, usage, and chat history are left unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any


_PREFERRED_METADATA_ORDER = (
    "agent_config",
    "env_config",
    "dataset",
    "task",
    "task_level",
    "split",
    "source_split",
    "video_id",
    "frame_id",
    "sampled_index_1fps",
    "surgeon_id",
    "experience_level",
    "surgery_type",
    "ground_truth",
    "prediction",
    "model",
    "termination_task",
    "artifact_registry",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="Result JSONL files to repair")
    parser.add_argument("--data-path", default="data", help="Dataset root")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--task-source",
        default="downsample",
        choices=["debug", "main", "downsample"],
    )
    parser.add_argument("--write", action="store_true", help="Write repaired files")
    parser.add_argument(
        "--backup-suffix",
        default=".before_gt_backfill.bak",
        help="Suffix for one-time backup files when --write is set",
    )
    return parser.parse_args()


def _task_glob(data_path: Path, split: str, task_source: str) -> str:
    if task_source == "main":
        return f"*/{split}/*.jsonl"
    return f"*/{split}/*_{task_source}.jsonl"


def _load_ground_truths(data_path: Path, split: str, task_source: str) -> dict[str, Any]:
    ground_truths: dict[str, Any] = {}
    for path in sorted(data_path.glob(_task_glob(data_path, split, task_source))):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                task_id = str(payload.get("id", ""))
                if not task_id:
                    continue
                if "answer" in payload:
                    ground_truths[task_id] = payload["answer"]
                elif "ground_truth" in payload:
                    ground_truths[task_id] = payload["ground_truth"]
    return ground_truths


def _ordered_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    ordered = {key: metadata[key] for key in _PREFERRED_METADATA_ORDER if key in metadata}
    for key, value in metadata.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def _repair_file(path: Path, ground_truths: dict[str, Any], *, write: bool, backup_suffix: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total = missing_before = filled = unresolved = reordered = 0

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                row["metadata"] = metadata
            if "ground_truth" not in metadata:
                missing_before += 1
                task_id = str(row.get("task_id", ""))
                if task_id in ground_truths:
                    metadata["ground_truth"] = ground_truths[task_id]
                    filled += 1
                else:
                    unresolved += 1
            ordered_metadata = _ordered_metadata(metadata)
            if list(ordered_metadata.keys()) != list(metadata.keys()):
                reordered += 1
            row["metadata"] = ordered_metadata
            rows.append(row)

    if write and (filled or reordered):
        backup = path.with_suffix(path.suffix + backup_suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    return {
        "path": str(path),
        "total": total,
        "missing_before": missing_before,
        "filled": filled,
        "unresolved": unresolved,
        "reordered": reordered,
        "write": write,
    }


def main() -> None:
    args = _parse_args()
    ground_truths = _load_ground_truths(Path(args.data_path), args.split, args.task_source)
    summaries = [
        _repair_file(Path(result), ground_truths, write=args.write, backup_suffix=args.backup_suffix)
        for result in args.results
    ]
    print(json.dumps({"source_tasks": len(ground_truths), "files": summaries}, indent=2))


if __name__ == "__main__":
    main()
