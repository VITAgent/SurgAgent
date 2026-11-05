"""Extract 1 FPS frames for each tutorial video chunk and populate frame_ids.

Reads a tutorial chunks JSONL (produced by build_tutorial_chunks.py) where the
``url`` field holds a local video path relative to ``--data-root``.  For each
chunk, extracts one frame per second within [start_sec, end_sec] using ffmpeg,
saves the frames to ``--frames-dir``, and writes an updated JSONL with
``frame_ids`` populated.

Frame naming convention:
    {frames_dir}/{video_stem}/{abs_timestamp:.3f}.jpg

This is flat per video (no per-chunk subdirectories) so overlapping chunks
from the same video share frames naturally.  Re-runs skip already-extracted
frames (idempotent).

Examples:
    # Quick test: 5 chunks, dry-run
    python scripts/knowledge_base/extract_tutorial_frames.py \\
        --input  raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl \\
        --output raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl \\
        --limit 5 --dry-run

    # Full extraction
    python scripts/knowledge_base/extract_tutorial_frames.py \\
        --input  raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl \\
        --output raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl \\
        --data-root . \\
        --frames-dir raw_data/knowledge_base/surglavi/frames \\
        --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def resolve_path(path_str: str) -> Path:
    """Resolve a path string to an absolute Path, relative to CWD if not absolute."""
    return Path(path_str).expanduser().resolve()


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------


def _ffmpeg_extract(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    tmp_dir: Path,
) -> list[Path]:
    """Run ffmpeg and return sorted list of extracted frame paths."""
    cmd = [
        "ffmpeg",
        "-ss", str(start_sec),
        "-to", str(end_sec),
        "-i", str(video_path),
        "-vf", "fps=1",
        "-q:v", "3",
        str(tmp_dir / "frame_%06d.jpg"),
        "-y",
        "-loglevel", "error",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {video_path} [{start_sec:.1f}-{end_sec:.1f}]:\n{result.stderr}"
        )
    return sorted(tmp_dir.glob("frame_*.jpg"))


def extract_frames_for_chunk(
    row: dict[str, Any],
    *,
    data_root: Path,
    frames_dir: Path,
) -> list[str]:
    """Extract frames for one chunk and return list of relative frame_ids.

    Frames are named by their absolute timestamp in the source video so that
    multiple chunks from the same video share frames without duplication.
    Existing frames are not re-extracted.
    """
    url = str(row.get("url", "")).strip()
    if not url:
        return []

    abs_video = data_root / url
    if not abs_video.exists():
        print(f"  [warn] video not found: {abs_video}", file=sys.stderr)
        return []

    start_sec = float(row.get("start_sec", 0.0))
    end_sec = float(row.get("end_sec", 0.0))
    if end_sec <= start_sec:
        return []

    video_stem = abs_video.name.split(".")[0]
    out_dir = frames_dir / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine expected frame timestamps at 1 FPS.
    # ffmpeg outputs one frame per second starting at start_sec.
    n_frames = max(1, int(end_sec - start_sec))
    expected_timestamps = [start_sec + i for i in range(n_frames)]

    # Build expected output paths.
    expected_paths: list[Path] = [
        out_dir / f"{ts:.3f}.jpg" for ts in expected_timestamps
    ]

    # Check which frames already exist.
    missing = [p for p in expected_paths if not p.exists()]

    if missing:
        # Extract all frames for this segment into a temp directory, then
        # move them to the final location with timestamp-based names.
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp_str:
            tmp_dir = Path(tmp_str)
            try:
                extracted = _ffmpeg_extract(abs_video, start_sec, end_sec, tmp_dir)
            except RuntimeError as exc:
                print(f"  [error] {exc}", file=sys.stderr)
                return []

            for i, src in enumerate(extracted):
                if i >= len(expected_paths):
                    break
                dst = expected_paths[i]
                if not dst.exists():
                    src.rename(dst)

    # Build frame_ids as paths relative to data_root.
    frame_ids: list[str] = []
    for p in expected_paths:
        if p.exists():
            frame_ids.append(str(p.relative_to(data_root)))

    return frame_ids


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def process(
    input_path: Path,
    output_path: Path,
    *,
    data_root: Path,
    frames_dir: Path,
    workers: int,
    limit: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with input_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if limit is not None:
        rows = rows[:limit]

    stats: dict[str, Any] = {
        "total_chunks": len(rows),
        "frames_extracted": 0,
        "chunks_with_frames": 0,
        "chunks_skipped": 0,
    }

    if dry_run:
        print(
            f"[dry-run] Would process {len(rows)} chunks from {input_path}",
            file=sys.stderr,
        )
        print(
            f"[dry-run] frames-dir: {frames_dir}",
            file=sys.stderr,
        )
        return stats

    def _process_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        frame_ids = extract_frames_for_chunk(row, data_root=data_root, frames_dir=frames_dir)
        return row, frame_ids

    updated_rows: list[dict[str, Any]] = [None] * len(rows)  # type: ignore[list-item]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_row, row): i for i, row in enumerate(rows)}
        done = 0
        for future in as_completed(futures):
            idx = futures[future]
            try:
                row, frame_ids = future.result()
            except Exception as exc:
                print(f"  [error] chunk {idx}: {exc}", file=sys.stderr)
                row = rows[idx]
                frame_ids = []

            row = dict(row)
            row["frame_ids"] = frame_ids
            updated_rows[idx] = row

            if frame_ids:
                stats["chunks_with_frames"] += 1
                stats["frames_extracted"] += len(frame_ids)
            else:
                stats["chunks_skipped"] += 1

            done += 1
            if done % 100 == 0 or done == len(rows):
                print(
                    f"  [{done}/{len(rows)}] chunks processed, "
                    f"{stats['frames_extracted']} frames so far",
                    file=sys.stderr,
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in updated_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract 1 FPS frames for tutorial video chunks and populate frame_ids."
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Input chunks JSONL "
            "(e.g. raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl)"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL with frame_ids populated (may be the same as --input to overwrite)",
    )
    parser.add_argument(
        "--data-root",
        default=".",
        help=(
            "Base directory for resolving relative video paths from the url field, "
            "and for computing relative frame_ids paths. "
            "Default: . (repo root). Chunk URLs are repo-root-relative "
            "(e.g. raw_data/knowledge_base/surglavi/...)."
        ),
    )
    parser.add_argument(
        "--frames-dir",
        default=None,
        help=(
            "Directory to write extracted frames. "
            "Default: raw_data/knowledge_base/surglavi/frames (relative to data-root)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel ffmpeg workers (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N chunks — useful for quick testing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without extracting any frames",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    data_root = resolve_path(args.data_root)

    if args.frames_dir is not None:
        frames_dir = resolve_path(args.frames_dir)
    else:
        frames_dir = data_root / "raw_data" / "knowledge_base" / "surglavi" / "frames"

    if not input_path.exists():
        print(f"[error] input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"[extract] input:      {input_path}", file=sys.stderr)
    print(f"[extract] output:     {output_path}", file=sys.stderr)
    print(f"[extract] data-root:  {data_root}", file=sys.stderr)
    print(f"[extract] frames-dir: {frames_dir}", file=sys.stderr)
    print(f"[extract] workers:    {args.workers}", file=sys.stderr)

    stats = process(
        input_path,
        output_path,
        data_root=data_root,
        frames_dir=frames_dir,
        workers=args.workers,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    print("\n--- Stats ---", file=sys.stderr)
    print(json.dumps(stats, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
