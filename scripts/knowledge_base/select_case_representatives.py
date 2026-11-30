"""Select one representative case record per label set.

``build_dataset_chunks.py`` emits one chunk per label-run of the training
annotations, which repeats the same label set many times. SurgWiki keeps one
representative per ``(procedure, dataset, task, label set)`` cell, so every
label set observed in the training data is covered exactly once:

    for each (procedure, dataset, task) group:
        cluster chunks by their full label set (multi-label sets, or the
        CVS / skill score tuples)
        keep the chunk with the most frame_ids
        (ties: earliest video_id, then earliest start_sec)

Input rows must carry the ``labels`` field written by ``build_dataset_chunks.py``.
Relative paths are resolved against the repository root.

Examples:
    python scripts/knowledge_base/select_case_representatives.py
    python scripts/knowledge_base/select_case_representatives.py \\
        --input-dir raw_data/knowledge_base/chunks/case_record \\
        --output-dir raw_data/knowledge_base/chunks/case_record_curated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else (_REPO_ROOT / path).resolve()


def label_key(labels: Any) -> tuple:
    """Order-insensitive, hashable key of a label set.

    Mirrors the normalisation ``build_dataset_chunks._answer_key`` uses to
    collapse consecutive frames: multi-label lists compare as sets, score
    dicts by their (name, value) pairs, single labels case-insensitively.
    """
    if isinstance(labels, list):
        return ("set", tuple(sorted({str(v).strip().lower() for v in labels})))
    if isinstance(labels, dict):
        return ("scores", tuple(sorted((str(k), str(v)) for k, v in labels.items())))
    return ("label", str(labels).strip().lower())


def _procedure(row: dict[str, Any]) -> str:
    procedure = row.get("procedure")
    if isinstance(procedure, list):
        return "|".join(str(p) for p in procedure)
    return str(procedure or "")


def _video_id(row: dict[str, Any]) -> str:
    return str(row.get("video_id") or Path(str(row.get("url") or "")).parent.name)


def _preference(row: dict[str, Any]) -> tuple:
    """Sort key: most frames first, then earliest video id, then earliest start."""
    return (-len(row.get("frame_ids") or []), _video_id(row), float(row.get("start_sec") or 0.0))


def select_representatives(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row per (procedure, dataset, task, label set) cell."""
    cells: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        if "labels" not in row:
            raise ValueError(
                "Case-record row has no 'labels' field; regenerate the chunks with "
                "scripts/knowledge_base/build_dataset_chunks.py."
            )
        cell = (_procedure(row), str(row.get("dataset")), str(row.get("task")), label_key(row["labels"]))
        best = cells.get(cell)
        if best is None or _preference(row) < _preference(best):
            cells[cell] = row
    return [cells[cell] for cell in sorted(cells, key=repr)]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    inputs = sorted(input_dir.glob("*_chunks.jsonl"))
    if not inputs:
        raise FileNotFoundError(f"No *_chunks.jsonl files in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {"input_dir": str(input_dir), "files": {}, "cells": {}}
    total_in = total_out = 0
    for path in inputs:
        rows = _read_jsonl(path)
        selected = select_representatives(rows)
        with (output_dir / path.name).open("w", encoding="utf-8") as fh:
            for row in selected:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["files"][path.name] = {"input": len(rows), "selected": len(selected)}
        for row in selected:
            group = f"{_procedure(row)} / {row.get('dataset')} / {row.get('task')}"
            stats["cells"][group] = stats["cells"].get(group, 0) + 1
        total_in += len(rows)
        total_out += len(selected)

    stats["total_input"] = total_in
    stats["total_selected"] = total_out
    (output_dir / "selection_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input-dir",
        default="raw_data/knowledge_base/chunks/case_record",
        help="Label-run chunks from build_dataset_chunks.py (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        default="raw_data/knowledge_base/chunks/case_record_curated",
        help="Where to write the representative chunks (default: %(default)s)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stats = run(_resolve(args.input_dir), _resolve(args.output_dir))
    print(
        f"Selected {stats['total_selected']} of {stats['total_input']} case records "
        f"-> {_resolve(args.output_dir)}"
    )


if __name__ == "__main__":
    main()
