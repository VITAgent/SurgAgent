"""Validate canonical KB chunk folders.

Checks the SurgLaVi-only tutorial folder and the current-scope case-record
folder.  The validator is intentionally strict for tutorial chunks: canonical
tutorial rows must be local-only and must already have referenced frames.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent

_DEFAULT_TUTORIAL_DIR = "raw_data/knowledge_base/chunks/tutorial_video"
_DEFAULT_CASE_DIR = "raw_data/knowledge_base/chunks/case_record"


def _resolve(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _as_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else root / p


def _sample_append(samples: list[str], value: str, max_samples: int) -> None:
    if len(samples) < max_samples:
        samples.append(value)


def _count_missing_paths_by_parent(
    paths: list[Path],
    *,
    samples: list[str],
    max_samples: int,
) -> int:
    grouped: dict[Path, Counter[str]] = defaultdict(Counter)
    for path in paths:
        grouped[path.parent][path.name] += 1

    missing = 0
    for parent, names in grouped.items():
        if not parent.is_dir():
            for name, count in names.items():
                missing += count
                _sample_append(samples, str(parent / name), max_samples)
            continue

        present = {child.name for child in parent.iterdir()}
        for name, count in names.items():
            if name not in present:
                missing += count
                _sample_append(samples, str(parent / name), max_samples)
    return missing


def validate_tutorial(
    tutorial_dir: Path,
    *,
    data_root: Path,
    max_samples: int,
) -> dict[str, Any]:
    files = sorted(tutorial_dir.glob("*.jsonl"))
    stats: dict[str, Any] = {
        "files": [str(p) for p in files],
        "rows": 0,
        "remote_url_rows": 0,
        "missing_video_rows": 0,
        "empty_frame_rows": 0,
        "missing_frame_refs": 0,
        "samples": {},
    }
    remote_samples: list[str] = []
    missing_video_samples: list[str] = []
    empty_frame_samples: list[str] = []
    missing_frame_samples: list[str] = []
    frame_paths: list[Path] = []

    for path in files:
        for row in _read_jsonl(path):
            stats["rows"] += 1
            url = str(row.get("url", "")).strip()
            if url.startswith(("http://", "https://")):
                stats["remote_url_rows"] += 1
                _sample_append(remote_samples, url, max_samples)
            elif not _as_path(url, data_root).exists():
                stats["missing_video_rows"] += 1
                _sample_append(missing_video_samples, str(_as_path(url, data_root)), max_samples)

            frame_ids = [str(fid).strip() for fid in row.get("frame_ids", []) if str(fid).strip()]
            if not frame_ids:
                stats["empty_frame_rows"] += 1
                _sample_append(empty_frame_samples, url, max_samples)
            for frame_id in frame_ids:
                frame_paths.append(_as_path(frame_id, data_root))

    stats["missing_frame_refs"] = _count_missing_paths_by_parent(
        frame_paths,
        samples=missing_frame_samples,
        max_samples=max_samples,
    )

    stats["samples"] = {
        "remote_urls": remote_samples,
        "missing_videos": missing_video_samples,
        "empty_frame_rows": empty_frame_samples,
        "missing_frames": missing_frame_samples,
    }
    return stats


def validate_case(
    case_dir: Path,
    *,
    data_root: Path,
    max_samples: int,
) -> dict[str, Any]:
    files = sorted(case_dir.glob("*.jsonl"))
    stats: dict[str, Any] = {
        "files": [str(p) for p in files],
        "rows": 0,
        "missing_url_rows": 0,
        "empty_frame_rows": 0,
        "samples": {},
    }
    missing_url_samples: list[str] = []
    empty_frame_samples: list[str] = []

    for path in files:
        for row in _read_jsonl(path):
            stats["rows"] += 1
            url = str(row.get("url", "")).strip()
            url_path = _as_path(url, data_root)
            if not url_path.exists():
                stats["missing_url_rows"] += 1
                _sample_append(missing_url_samples, str(url_path), max_samples)
            if not [fid for fid in row.get("frame_ids", []) if str(fid).strip()]:
                stats["empty_frame_rows"] += 1
                _sample_append(empty_frame_samples, url, max_samples)

    stats["samples"] = {
        "missing_urls": missing_url_samples,
        "empty_frame_rows": empty_frame_samples,
    }
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate canonical KB chunk folders.")
    parser.add_argument(
        "--tutorial-dir",
        default=_DEFAULT_TUTORIAL_DIR,
        help=f"Canonical tutorial chunk directory. Default: {_DEFAULT_TUTORIAL_DIR}",
    )
    parser.add_argument(
        "--case-dir",
        default=_DEFAULT_CASE_DIR,
        help=f"Canonical case-record chunk directory. Default: {_DEFAULT_CASE_DIR}",
    )
    parser.add_argument(
        "--tutorial-data-root",
        default=".",
        help="Root for tutorial url/frame_ids paths. Default: repo root.",
    )
    parser.add_argument(
        "--case-data-root",
        default="data",
        help="Root for case url paths. Default: data.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10,
        help="Maximum sample paths to include per failure category.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    tutorial_dir = _resolve(args.tutorial_dir)
    case_dir = _resolve(args.case_dir)
    tutorial_data_root = _resolve(args.tutorial_data_root)
    case_data_root = _resolve(args.case_data_root)

    summary = {
        "tutorial": validate_tutorial(
            tutorial_dir,
            data_root=tutorial_data_root,
            max_samples=args.max_samples,
        ),
        "case_record": validate_case(
            case_dir,
            data_root=case_data_root,
            max_samples=args.max_samples,
        ),
    }

    failures = []
    t = summary["tutorial"]
    if t["remote_url_rows"]:
        failures.append(f"tutorial remote_url_rows={t['remote_url_rows']}")
    if t["missing_video_rows"]:
        failures.append(f"tutorial missing_video_rows={t['missing_video_rows']}")
    if t["empty_frame_rows"]:
        failures.append(f"tutorial empty_frame_rows={t['empty_frame_rows']}")
    if t["missing_frame_refs"]:
        failures.append(f"tutorial missing_frame_refs={t['missing_frame_refs']}")

    c = summary["case_record"]
    if c["missing_url_rows"]:
        failures.append(f"case missing_url_rows={c['missing_url_rows']}")
    if c["empty_frame_rows"]:
        failures.append(f"case empty_frame_rows={c['empty_frame_rows']}")

    print(json.dumps(summary, indent=2))
    if failures:
        print("[validate] FAILED: " + "; ".join(failures), file=sys.stderr)
        sys.exit(1)
    print("[validate] OK", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
