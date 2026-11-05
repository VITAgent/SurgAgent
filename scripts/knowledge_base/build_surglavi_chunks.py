"""Build KB chunks from SurgLaVi revised captions.

Sources:
  - SurgLaVi revised captions (captions.csv): level_id=1, is_surgical_content=1,
    is_descriptive=1.  All rows in this filtered set have human-revised caption
    text (100% coverage confirmed).  quality=1.0.

URL resolution per chunk:
  - By default, only locally downloaded videos are emitted, and ``url`` points
    to the local file path relative to ``--data-root``.
  - Pass ``--include-remote-fallback`` to also emit not-yet-downloaded videos
    with their YouTube URL from videos.csv.  That mode is useful for staging,
    but is not the canonical KB output.

Frame extraction is a separate step — run extract_tutorial_frames.py after
this script once the videos are downloaded.

Video lists written to --lists-dir (unless --dry-run):
  - hq_video_list.csv  — all high-quality videos (revised captions), with
    download status and local path if present.
  - downloaded_video_list.txt — YouTube IDs of downloaded videos, one per line.

Output: surglavi_chunks.jsonl in --output-dir, one JSON row per caption:
    {"url": "raw_data/.../video.mp4",
     "start_sec": 4.3, "end_sec": 13.7, "transcript": "...",
     "procedure": "rectopexy", "source": "surglavi",
     "frame_ids": [], "phase": [], "quality": 1.0}

Examples:
    # Dry-run (first 10 videos)
    python scripts/knowledge_base/build_surglavi_chunks.py --limit 10 --dry-run

    # Full run
    python scripts/knowledge_base/build_surglavi_chunks.py \\
        --output-dir raw_data/knowledge_base/chunks/tutorial_video
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm")

_YT_ID_BARE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_ID_BRACKETED = re.compile(r"\[([A-Za-z0-9_-]{11})\]$")


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Chunk:
    url: str
    start_sec: float
    end_sec: float
    transcript: str
    procedure: str
    source: str = "surglavi"
    frame_ids: list[str] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)
    quality: float = 1.0


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def resolve_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    if path_str.startswith("../"):
        return (script_dir / path).resolve()
    return Path.cwd() / path


def youtube_id_from_path(video_path: Path) -> str | None:
    """Extract YouTube ID from a yt-dlp output filename.

    Handles:
      - ``<id>.ext``                     bare ID as stem
      - ``<id>.<title>.ext``             yt-dlp default with title
      - ``<title> [<id>].ext``           bracket suffix format
    """
    stem = video_path.stem
    if _YT_ID_BARE.match(stem):
        return stem
    # yt-dlp default: first dot-segment is the ID
    first = stem.split(".")[0]
    if _YT_ID_BARE.match(first):
        return first
    m = _YT_ID_BRACKETED.search(stem)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Video index
# ---------------------------------------------------------------------------


def build_video_index(videos_dir: Path) -> dict[str, Path]:
    """Scan videos_dir recursively and return ``{youtube_id: video_path}``."""
    index: dict[str, Path] = {}
    if not videos_dir.exists():
        return index
    for p in videos_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        yt_id = youtube_id_from_path(p)
        if yt_id and yt_id not in index:
            index[yt_id] = p
    return index


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_videos(videos_csv: Path) -> dict[str, dict[str, str]]:
    """Return ``{name_hash: {url, procedure_type, youtube_id}}``."""
    result: dict[str, dict[str, str]] = {}
    with videos_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.get("name", "").strip()
            if not name:
                continue
            result[name] = {
                "url": row.get("url", "").strip(),
                "procedure_type": row.get("procedure_type", "unknown").strip().lower(),
                "youtube_id": row.get("youtube_id", "").strip(),
            }
    return result


def load_captions(captions_csv: Path) -> dict[str, list[dict[str, str]]]:
    """Return ``{video_name: [caption_row, ...]}`` for high-quality fine-level captions.

    Filter: level_id=1, is_surgical_content=1, is_descriptive=1, caption non-empty.
    Rows are sorted by start_time within each video.
    """
    per_video: dict[str, list[dict[str, str]]] = defaultdict(list)
    with captions_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("level_id") != "1":
                continue
            if row.get("is_surgical_content") != "1":
                continue
            if row.get("is_descriptive") != "1":
                continue
            if not row.get("caption", "").strip():
                continue
            video_name = row.get("video_name", "").strip()
            if video_name:
                per_video[video_name].append(row)

    for rows in per_video.values():
        rows.sort(key=lambda r: float(r.get("start_time") or 0))

    return dict(per_video)


# ---------------------------------------------------------------------------
# Video lists
# ---------------------------------------------------------------------------


def write_hq_video_list(
    out_path: Path,
    videos: dict[str, dict[str, str]],
    captions: dict[str, list[dict[str, str]]],
    video_index: dict[str, Path],
) -> None:
    """Write hq_video_list.csv — one row per high-quality video."""
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["youtube_id", "youtube_url", "procedure_type",
                        "video_name", "caption_count", "downloaded", "local_path"],
        )
        writer.writeheader()
        for video_name, cap_rows in sorted(captions.items()):
            meta = videos.get(video_name)
            if meta is None:
                continue
            yt_id = meta.get("youtube_id", "")
            local = video_index.get(yt_id)
            writer.writerow({
                "youtube_id": yt_id,
                "youtube_url": meta["url"],
                "procedure_type": meta["procedure_type"],
                "video_name": video_name,
                "caption_count": len(cap_rows),
                "downloaded": "yes" if local else "no",
                "local_path": str(local) if local else "",
            })


def write_downloaded_list(out_path: Path, video_index: dict[str, Path]) -> None:
    """Write downloaded_video_list.txt — one YouTube ID per line."""
    with out_path.open("w", encoding="utf-8") as fh:
        for yt_id in sorted(video_index):
            fh.write(yt_id + "\n")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def captions_to_chunks(
    caption_rows: list[dict[str, str]],
    *,
    url: str,
    procedure: str,
    min_words: int,
) -> list[Chunk]:
    """Emit one Chunk per caption row (already expert-annotated segments)."""
    chunks: list[Chunk] = []
    for row in caption_rows:
        text = row.get("caption", "").strip()
        if not text or len(text.split()) < min_words:
            continue
        chunks.append(
            Chunk(
                url=url,
                start_sec=round(float(row["start_time"]), 3),
                end_sec=round(float(row["end_time"]), 3),
                transcript=text,
                procedure=procedure,
            )
        )
    return chunks


def _relative_or_absolute(path: Path, data_root: Path) -> str:
    try:
        return str(path.relative_to(data_root))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    surglavi_dir = resolve_path(args.surglavi_dir, script_dir)
    output_dir = resolve_path(args.output_dir, script_dir)
    videos_dir = resolve_path(args.videos_dir, script_dir)
    lists_dir = resolve_path(args.lists_dir, script_dir)
    data_root = resolve_path(args.data_root, script_dir) if args.data_root else Path.cwd()

    ide_exports = surglavi_dir / "ide_exports"
    videos_csv = ide_exports / "videos.csv"
    captions_csv = ide_exports / "captions.csv"
    for p in (videos_csv, captions_csv):
        if not p.exists():
            raise FileNotFoundError(
                f"Required SurgLaVi file not found: {p}\n"
                "Check --surglavi-dir points to SurgLaVi/SurgLaVi/data"
            )

    print(f"[surglavi] Loading videos from {videos_csv.name}", file=sys.stderr)
    videos = load_videos(videos_csv)
    print(f"[surglavi] {len(videos)} video records", file=sys.stderr)

    print(f"[surglavi] Loading captions from {captions_csv.name}", file=sys.stderr)
    captions = load_captions(captions_csv)
    print(f"[surglavi] {len(captions)} videos with high-quality captions", file=sys.stderr)

    print(f"[surglavi] Scanning downloaded videos in {videos_dir}", file=sys.stderr)
    video_index = build_video_index(videos_dir)
    n_pending = len(captions) - len(video_index)
    print(
        f"[surglavi] {len(video_index)} downloaded, {n_pending} still pending",
        file=sys.stderr,
    )

    stats: dict[str, Any] = {
        "videos_with_captions": len(captions),
        "videos_downloaded": len(video_index),
        "videos_pending_download": n_pending,
        "local_only": not args.include_remote_fallback,
        "skipped_no_meta": 0,
        "skipped_remote_url": 0,
        "skipped_too_short": 0,
        "videos_chunked": 0,
        "videos_with_local_url": 0,
        "chunks_written": 0,
        "by_procedure": {},
    }
    by_proc: dict[str, dict[str, int]] = defaultdict(lambda: {"videos": 0, "chunks": 0})

    all_chunks: list[Chunk] = []
    video_count = 0

    for video_name, caption_rows in captions.items():
        if args.limit is not None and video_count >= args.limit:
            break
        video_count += 1

        meta = videos.get(video_name)
        if meta is None:
            stats["skipped_no_meta"] += 1
            continue

        yt_id = meta.get("youtube_id", "")
        local_path = video_index.get(yt_id)
        procedure = meta["procedure_type"] or "unknown"

        if local_path is not None:
            url = _relative_or_absolute(local_path, data_root)
            stats["videos_with_local_url"] += 1
        else:
            if not args.include_remote_fallback:
                stats["skipped_remote_url"] += 1
                continue
            url = meta["url"]

        chunks = captions_to_chunks(
            caption_rows,
            url=url,
            procedure=procedure,
            min_words=args.min_words,
        )

        if not chunks:
            stats["skipped_too_short"] += 1
            continue

        all_chunks.extend(chunks)
        stats["videos_chunked"] += 1
        by_proc[procedure]["videos"] += 1
        by_proc[procedure]["chunks"] += len(chunks)

    stats["chunks_written"] = len(all_chunks)
    stats["by_procedure"] = dict(by_proc)

    print(
        f"[surglavi] {stats['videos_chunked']} videos → {len(all_chunks)} chunks "
        f"({stats['videos_with_local_url']} local URLs, "
        f"{stats['skipped_remote_url']} skipped remote URLs; "
        f"skipped: {stats['skipped_no_meta']} no meta, {stats['skipped_too_short']} too short)",
        file=sys.stderr,
    )

    if args.dry_run:
        print("\n--- DRY RUN STATS ---")
        print(json.dumps(stats, indent=2))
        if all_chunks:
            print("\nSample chunks (first 3):")
            for c in all_chunks[:3]:
                d = asdict(c)
                d["transcript"] = (
                    d["transcript"][:120] + "..."
                    if len(d["transcript"]) > 120
                    else d["transcript"]
                )
                print(json.dumps(d, ensure_ascii=False))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "surglavi_chunks.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    print(f"[surglavi] Written {len(all_chunks)} chunks to {out_jsonl}", file=sys.stderr)

    stats_path = output_dir / "surglavi_build_stats.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[surglavi] Stats written to {stats_path}", file=sys.stderr)

    lists_dir.mkdir(parents=True, exist_ok=True)
    write_hq_video_list(lists_dir / "hq_video_list.csv", videos, captions, video_index)
    print(f"[surglavi] HQ video list → {lists_dir / 'hq_video_list.csv'}", file=sys.stderr)
    write_downloaded_list(lists_dir / "downloaded_video_list.txt", video_index)
    print(
        f"[surglavi] Downloaded list ({len(video_index)}) → "
        f"{lists_dir / 'downloaded_video_list.txt'}",
        file=sys.stderr,
    )

    pending_note = (
        f" ({stats['skipped_remote_url']} captioned videos skipped because they are not local yet)"
        if stats["skipped_remote_url"] > 0
        else ""
    )
    print(
        f"\n[surglavi] HINT: run frame extraction for the {len(video_index)} downloaded videos"
        f"{pending_note}.\n"
        f"  Already-extracted frames are skipped, so re-running is safe:\n"
        f"    python scripts/knowledge_base/extract_tutorial_frames.py \\\n"
        f"        --input  {out_jsonl} \\\n"
        f"        --output {out_jsonl} \\\n"
        f"        --data-root . \\\n"
        f"        --frames-dir raw_data/knowledge_base/surglavi/frames \\\n"
        f"        --workers 8",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build KB chunks from SurgLaVi human-revised captions "
            "(level=1, surgical+descriptive). By default, only chunks with "
            "local downloaded videos are emitted. "
            "Run extract_tutorial_frames.py separately to populate frame_ids."
        )
    )
    parser.add_argument(
        "--surglavi-dir",
        default="../../SurgLaVi/SurgLaVi/data",
        help="SurgLaVi data directory containing ide_exports/",
    )
    parser.add_argument(
        "--videos-dir",
        default="../../raw_data/knowledge_base/surglavi/videos",
        help="Directory of downloaded SurgLaVi videos (scanned for local URL resolution)",
    )
    parser.add_argument(
        "--lists-dir",
        default="../../raw_data/knowledge_base/surglavi",
        help="Directory to write hq_video_list.csv and downloaded_video_list.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="../../raw_data/knowledge_base/chunks/tutorial_video",
        help="Directory to write surglavi_chunks.jsonl and surglavi_build_stats.json",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Base directory for relative paths stored in url. "
            "Defaults to the current working directory (project root)."
        ),
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=10,
        help="Minimum word count to keep a caption as a chunk (default: 10)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N videos — useful for quick testing",
    )
    parser.add_argument(
        "--include-remote-fallback",
        action="store_true",
        help=(
            "Also emit chunks for videos that are not downloaded locally, using "
            "their YouTube URLs. This is staging-only; canonical KB chunks should "
            "leave this unset."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats and sample output; do not write files",
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
