"""Link GenSurgery media into the canonical SurgLaVi video tree.

SurgLaVi captions are the canonical tutorial text source, but many SurgLaVi
YouTube IDs are already downloaded as GenSurgery videos.  This helper avoids
re-downloading those files by creating repo-local symlinks:

    raw_data/knowledge_base/surglavi/videos/<surglavi_procedure>/<video_file>
        -> ../../gensurgery/videos/<gensurgery_category>/<video_file>

The SurgLaVi chunk builder scans the SurgLaVi videos tree recursively, so these
symlinks make the canonical tutorial URLs stay under the SurgLaVi namespace.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm")
YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent


def _resolve(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "unknown"


def youtube_id_from_path(path: Path) -> str | None:
    stem = path.stem
    if YT_ID_RE.match(stem):
        return stem
    first = stem.split(".")[0]
    return first if YT_ID_RE.match(first) else None


def build_media_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not root.exists():
        return index
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        yt_id = youtube_id_from_path(path)
        if yt_id and yt_id not in index:
            index[yt_id] = path
    return index


def load_surglavi_hq_videos(surglavi_data_dir: Path) -> dict[str, dict[str, str]]:
    videos_csv = surglavi_data_dir / "ide_exports" / "videos.csv"
    captions_csv = surglavi_data_dir / "ide_exports" / "captions.csv"
    if not videos_csv.exists():
        raise FileNotFoundError(f"videos.csv not found: {videos_csv}")
    if not captions_csv.exists():
        raise FileNotFoundError(f"captions.csv not found: {captions_csv}")

    videos_by_id: dict[str, dict[str, str]] = {}
    with videos_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            video_id = row.get("video_id", "").strip()
            if video_id:
                videos_by_id[video_id] = row

    filtered_video_ids: set[str] = set()
    with captions_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (
                row.get("level_id") == "1"
                and row.get("is_surgical_content") == "1"
                and row.get("is_descriptive") == "1"
            ):
                video_id = row.get("video_id", "").strip()
                if video_id:
                    filtered_video_ids.add(video_id)

    result: dict[str, dict[str, str]] = {}
    for video_id in sorted(filtered_video_ids):
        row = videos_by_id.get(video_id)
        if not row:
            continue
        yt_id = row.get("youtube_id", "").strip()
        if not yt_id:
            continue
        result[yt_id] = {
            "procedure_type": row.get("procedure_type", "").strip() or "unknown",
            "video_id": video_id,
        }
    return result


def _candidate_dest(dest_dir: Path, source: Path, yt_id: str) -> Path:
    dest = dest_dir / source.name
    if not dest.exists() and not dest.is_symlink():
        return dest
    fallback = dest_dir / f"{yt_id}.gensurgery{source.suffix.lower()}"
    if not fallback.exists() and not fallback.is_symlink():
        return fallback
    return dest


def link_videos(
    *,
    surglavi_data_dir: Path,
    surglavi_videos_dir: Path,
    gensurgery_videos_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    hq = load_surglavi_hq_videos(surglavi_data_dir)
    surglavi_index = build_media_index(surglavi_videos_dir)
    gensurgery_index = build_media_index(gensurgery_videos_dir)

    overlap = set(hq) & set(gensurgery_index)
    to_link = sorted(overlap - set(surglavi_index))
    already_local = sorted(overlap & set(surglavi_index))

    created: list[str] = []
    skipped_existing_dest: list[str] = []
    for yt_id in to_link:
        source = gensurgery_index[yt_id]
        procedure = hq[yt_id]["procedure_type"]
        dest_dir = surglavi_videos_dir / _slugify(procedure)
        dest = _candidate_dest(dest_dir, source, yt_id)

        if dest.exists() or dest.is_symlink():
            skipped_existing_dest.append(str(dest))
            continue

        created.append(str(dest))
        if dry_run:
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        rel_source = os.path.relpath(source.resolve(), start=dest_dir.resolve())
        dest.symlink_to(rel_source)

    return {
        "surglavi_hq_videos": len(hq),
        "surglavi_local_media_before": len(surglavi_index),
        "gensurgery_local_media": len(gensurgery_index),
        "hq_overlap_gensurgery_media": len(overlap),
        "hq_overlap_already_local_in_surglavi": len(already_local),
        "links_created": 0 if dry_run else len(created),
        "links_to_create": len(created) if dry_run else 0,
        "skipped_existing_dest": len(skipped_existing_dest),
        "sample_links": created[:20],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Symlink local GenSurgery overlap videos into the canonical SurgLaVi video tree."
    )
    parser.add_argument(
        "--surglavi-dir",
        default="SurgLaVi/SurgLaVi/data",
        help="Path to the SurgLaVi data directory containing ide_exports/.",
    )
    parser.add_argument(
        "--surglavi-videos-dir",
        default="raw_data/knowledge_base/surglavi/videos",
        help="Canonical SurgLaVi videos directory to receive symlinks.",
    )
    parser.add_argument(
        "--gensurgery-videos-dir",
        default="raw_data/knowledge_base/gensurgery/videos",
        help="Local GenSurgery videos directory to link from.",
    )
    parser.add_argument(
        "--stats-file",
        default="raw_data/knowledge_base/surglavi/gensurgery_symlink_stats.json",
        help="Where to write symlink stats.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report links that would be created without writing symlinks.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    stats = link_videos(
        surglavi_data_dir=_resolve(args.surglavi_dir),
        surglavi_videos_dir=_resolve(args.surglavi_videos_dir),
        gensurgery_videos_dir=_resolve(args.gensurgery_videos_dir),
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2), file=sys.stderr)

    if not args.dry_run:
        stats_path = _resolve(args.stats_file)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with stats_path.open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)
        print(f"[link] stats written to {stats_path}", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
