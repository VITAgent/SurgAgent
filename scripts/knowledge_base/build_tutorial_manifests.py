"""Build transfer manifests for canonical tutorial-video KB chunks.

The canonical tutorial KB currently uses SurgLaVi only.  This script reads the
final local-only tutorial chunk JSONL, collects the local video paths and the
frame paths referenced by ``frame_ids``, validates that they exist, and writes
newline-delimited manifests for rsync/scp workflows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path
from typing import Any, Iterable

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent

_DEFAULT_INPUT = "raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl"
_DEFAULT_OUTPUT_DIR = "raw_data/knowledge_base/surglavi"


def _resolve(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _path_from_chunk_value(raw: str, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else root / p


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _missing_samples_by_parent(
    values: Iterable[str],
    *,
    data_root: Path,
    max_samples: int,
) -> list[str]:
    grouped: dict[Path, set[str]] = defaultdict(set)
    for value in values:
        path = _path_from_chunk_value(value, data_root)
        grouped[path.parent].add(path.name)

    samples: list[str] = []
    for parent, names in grouped.items():
        if not parent.is_dir():
            for name in sorted(names):
                if len(samples) >= max_samples:
                    return samples
                samples.append(str(parent / name))
            continue

        present = {child.name for child in parent.iterdir()}
        for name in sorted(names):
            if name not in present:
                samples.append(str(parent / name))
                if len(samples) >= max_samples:
                    return samples
    return samples


def collect_references(
    chunk_paths: list[Path],
    *,
    data_root: Path,
) -> dict[str, Any]:
    videos: set[str] = set()
    frames: set[str] = set()
    remote_urls: list[str] = []
    empty_frame_rows = 0
    rows_read = 0

    for chunk_path in chunk_paths:
        for row in _read_jsonl(chunk_path):
            rows_read += 1

            url = str(row.get("url", "")).strip()
            if url.startswith(("http://", "https://")):
                remote_urls.append(url)
            elif url:
                videos.add(url)

            frame_ids = [str(fid).strip() for fid in row.get("frame_ids", []) if str(fid).strip()]
            if not frame_ids:
                empty_frame_rows += 1
            for frame_id in frame_ids:
                frames.add(frame_id)

    return {
        "rows_read": rows_read,
        "videos": sorted(videos),
        "frames": sorted(frames),
        "remote_url_count": len(remote_urls),
        "empty_frame_rows": empty_frame_rows,
        "missing_video_samples": _missing_samples_by_parent(
            videos,
            data_root=data_root,
            max_samples=20,
        ),
        "missing_frame_samples": _missing_samples_by_parent(
            frames,
            data_root=data_root,
            max_samples=20,
        ),
    }


def _write_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for value in values:
            fh.write(value + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build local video and referenced-frame manifests for tutorial KB chunks."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=[_DEFAULT_INPUT],
        help=f"Tutorial chunk JSONL(s). Default: {_DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output-dir",
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Directory for referenced_frames.txt and referenced_videos.txt. Default: {_DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--data-root",
        default=".",
        help="Root for resolving tutorial chunk url/frame_ids paths. Default: repo root.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    chunk_paths = [_resolve(p) for p in args.input]
    output_dir = _resolve(args.output_dir)
    data_root = _resolve(args.data_root)

    missing_inputs = [p for p in chunk_paths if not p.exists()]
    if missing_inputs:
        for p in missing_inputs:
            print(f"[manifest] ERROR: input not found: {p}", file=sys.stderr)
        sys.exit(1)

    refs = collect_references(chunk_paths, data_root=data_root)
    errors: list[str] = []
    if refs["remote_url_count"]:
        errors.append(f"{refs['remote_url_count']} remote URL rows found")
    if refs["empty_frame_rows"]:
        errors.append(f"{refs['empty_frame_rows']} rows have empty frame_ids")
    if refs["missing_video_samples"]:
        errors.append(f"{len(refs['missing_video_samples'])} sampled video paths missing")
    if refs["missing_frame_samples"]:
        errors.append(f"{len(refs['missing_frame_samples'])} sampled frame paths missing")
    if errors:
        print("[manifest] ERROR: " + "; ".join(errors), file=sys.stderr)
        print(json.dumps(refs, indent=2), file=sys.stderr)
        sys.exit(1)

    frames_path = output_dir / "referenced_frames.txt"
    videos_path = output_dir / "referenced_videos.txt"
    stats_path = output_dir / "referenced_manifest_stats.json"

    _write_lines(frames_path, refs["frames"])
    _write_lines(videos_path, refs["videos"])
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "rows_read": refs["rows_read"],
                "referenced_frames": len(refs["frames"]),
                "referenced_videos": len(refs["videos"]),
                "inputs": [str(p) for p in chunk_paths],
            },
            fh,
            indent=2,
        )

    print(f"[manifest] rows:   {refs['rows_read']}", file=sys.stderr)
    print(f"[manifest] frames: {len(refs['frames'])} -> {frames_path}", file=sys.stderr)
    print(f"[manifest] videos: {len(refs['videos'])} -> {videos_path}", file=sys.stderr)
    print(f"[manifest] stats:  {stats_path}", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
