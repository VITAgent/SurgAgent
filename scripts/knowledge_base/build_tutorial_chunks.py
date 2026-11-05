"""Convert narrated surgical tutorial videos into KnowledgeUnit-compatible JSONL chunks.

Reads two datasets:
  - GenSurgery: filters to narrated videos using the VAD audit JSONL, parses VTT subtitles.
  - SurgLaVi: reads pre-annotated captions.csv (fine-level, is_descriptive=1).

Output JSONL rows conform to the schema expected by
``surgagent.knowledge_base.ingest.pipeline._ingest_tutorial_jsonl``.

Examples:
    # Dry-run on 5 videos per dataset
    python scripts/knowledge_base/build_tutorial_chunks.py --limit 5 --dry-run

    # Full run
    python scripts/knowledge_base/build_tutorial_chunks.py \\
        --output-dir raw_data/knowledge_base/chunks
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm")

VTT_TAG_RE = re.compile(r"<[^>]+>")
WEBVTT_TIMESTAMP_RE = re.compile(r"([\d:]+\.[\d]+)\s*-->\s*([\d:]+\.[\d]+)")

# Cues shorter than this are YouTube "transition" frames in the rolling format.
_TRANSITION_CUE_THRESHOLD_SEC = 0.5

CATEGORY_TO_PROCEDURE: dict[str, str] = {
    "hernia": "hernia",
    "robotic_chole": "cholecystectomy",
    "cholestectomy": "cholecystectomy",
    "appendectomy": "appendectomy",
    "colectomy": "colectomy",
    "hemicolectomy": "colectomy",
    "sigmoidectomy": "sigmoidectomy",
    "rectal_cancer": "rectal_surgery",
    "rectal_prolapse": "rectal_surgery",
    "rectopexy": "rectopexy",
    "colon_cancer": "colorectal_surgery",
    "colorectal_disease": "colorectal_surgery",
    "IBS": "inflammatory_bowel",
    "anal_surgery": "anal_surgery",
    "gastrectomy": "gastrectomy",
    "gastrojejunostomy": "gastrojejunostomy",
    "esophagectomy": "esophagectomy",
    "fundoplication": "fundoplication",
    "heller_myotomy": "heller_myotomy",
    "cardiomytomy": "cardiomyotomy",
    "liver_resection": "liver_resection",
    "splenectomy": "splenectomy",
    "davinci_instructions": "robotic_training",
    "video_atlas": "general_surgery",
    "unsorted": "unknown",
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RawSegment:
    start_sec: float
    end_sec: float
    text: str


@dataclass(slots=True)
class Chunk:
    url: str
    start_sec: float
    end_sec: float
    transcript: str
    procedure: str
    phase: list[str] = field(default_factory=list)
    quality: float = 1.0


# ---------------------------------------------------------------------------
# Path helpers (mirrors transcribe_gensurgery_missing_subtitles.py)
# ---------------------------------------------------------------------------


def resolve_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return script_dir / path


def manual_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".en.vtt")


def asr_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".asr.en.vtt")


def category_for_video(video_path: Path, videos_dir: Path) -> str:
    parent = video_path.relative_to(videos_dir).parent
    return str(parent) if str(parent) != "." else "uncategorized"


# ---------------------------------------------------------------------------
# VTT timestamp parsing
# ---------------------------------------------------------------------------


def parse_vtt_timestamp(ts: str) -> float:
    """Parse ``HH:MM:SS.mmm`` or ``MM:SS.mmm`` into seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return int(parts[0]) * 60 + float(parts[1])


def clean_vtt_text(text: str) -> str:
    """Strip XML/HTML tags and collapse whitespace."""
    text = VTT_TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# VTT parsers
# ---------------------------------------------------------------------------


def parse_asr_vtt(vtt_text: str) -> list[RawSegment]:
    """Parse a clean Whisper-generated WebVTT (no rolling duplicates, no tags)."""
    segments: list[RawSegment] = []
    for block in re.split(r"\n{2,}", vtt_text.strip()):
        m = WEBVTT_TIMESTAMP_RE.search(block)
        if not m:
            continue
        start_sec = parse_vtt_timestamp(m.group(1))
        end_sec = parse_vtt_timestamp(m.group(2))
        lines_after = block[m.end() :].strip().splitlines()
        text = clean_vtt_text(" ".join(lines_after))
        if text:
            segments.append(RawSegment(start_sec=start_sec, end_sec=end_sec, text=text))
    return segments


def parse_manual_vtt(vtt_text: str) -> list[RawSegment]:
    """Parse YouTube's rolling-accumulation WebVTT format.

    YouTube emits many short "transition" cues (< 0.5 s) that duplicate the
    accumulated sentence so far, plus one long cue per spoken fragment whose
    *last non-empty line* carries only the newly added words.  We keep only the
    long cues and extract just that last line.
    """
    segments: list[RawSegment] = []
    prev_text = ""
    for block in re.split(r"\n{2,}", vtt_text.strip()):
        m = WEBVTT_TIMESTAMP_RE.search(block)
        if not m:
            continue
        start_sec = parse_vtt_timestamp(m.group(1))
        end_sec = parse_vtt_timestamp(m.group(2))
        if end_sec - start_sec < _TRANSITION_CUE_THRESHOLD_SEC:
            continue  # skip transition frame

        lines_after = [clean_vtt_text(ln) for ln in block[m.end() :].strip().splitlines()]
        non_empty = [ln for ln in lines_after if ln]
        if not non_empty:
            continue

        # Take the last non-empty line — it contains the new words added in
        # this cue (earlier lines repeat the prior cue's accumulation).
        last_line = non_empty[-1]
        if last_line == prev_text:
            continue  # deduplicate identical adjacent fragments
        prev_text = last_line
        segments.append(RawSegment(start_sec=start_sec, end_sec=end_sec, text=last_line))
    return segments


def load_vtt_segments(vtt_path: Path, *, is_manual: bool) -> list[RawSegment]:
    """Read a VTT file and return parsed segments, or [] on any problem."""
    try:
        text = vtt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    stripped = text.strip()
    if not stripped or stripped == "WEBVTT":
        return []
    return parse_manual_vtt(text) if is_manual else parse_asr_vtt(text)


# ---------------------------------------------------------------------------
# Chunking engine
# ---------------------------------------------------------------------------


def merge_segments_into_chunks(
    segments: list[RawSegment],
    *,
    url: str,
    procedure: str,
    quality: float,
    target_sec: float,
    max_sec: float,
    min_words: int,
) -> list[Chunk]:
    """Merge consecutive subtitle segments into time-bounded transcript chunks."""
    if not segments:
        return []

    chunks: list[Chunk] = []
    acc_start = segments[0].start_sec
    acc_end = segments[0].end_sec
    acc_texts: list[str] = [segments[0].text]

    def _emit() -> Chunk | None:
        transcript = " ".join(acc_texts)
        if len(transcript.split()) < min_words:
            return None
        return Chunk(
            url=url,
            start_sec=acc_start,
            end_sec=acc_end,
            transcript=transcript,
            procedure=procedure,
            quality=quality,
        )

    for seg in segments[1:]:
        acc_end = max(acc_end, seg.end_sec)
        acc_texts.append(seg.text)
        span = acc_end - acc_start

        if span >= max_sec:
            # Force-split: emit whatever we have, start fresh from this segment.
            chunk = _emit()
            if chunk:
                chunks.append(chunk)
            acc_start = seg.start_sec
            acc_end = seg.end_sec
            acc_texts = [seg.text]
        elif span >= target_sec:
            chunk = _emit()
            if chunk:
                chunks.append(chunk)
            # Reset accumulator — next segment starts a new chunk.
            acc_start = seg.end_sec  # no overlap
            acc_end = seg.end_sec
            acc_texts = []

    # Handle tail
    if acc_texts:
        tail_transcript = " ".join(acc_texts)
        if len(tail_transcript.split()) >= min_words:
            chunks.append(
                Chunk(
                    url=url,
                    start_sec=acc_start,
                    end_sec=acc_end,
                    transcript=tail_transcript,
                    procedure=procedure,
                    quality=quality,
                )
            )
        elif chunks:
            # Merge tail into the last chunk rather than discarding.
            last = chunks[-1]
            chunks[-1] = Chunk(
                url=url,
                start_sec=last.start_sec,
                end_sec=acc_end,
                transcript=last.transcript + " " + tail_transcript,
                procedure=last.procedure,
                quality=last.quality,
            )
        # else: tail too short and no prior chunk — discard silently

    return chunks


# ---------------------------------------------------------------------------
# GenSurgery pipeline
# ---------------------------------------------------------------------------


def load_vad_audit(audit_path: Path) -> dict[str, bool]:
    """Return ``{normpath(asr_output_path): is_valid}`` from the VAD audit JSONL.

    ``is_valid`` is ``True`` when ``low_value_caption`` is ``False`` (i.e. the
    video has substantive narration).
    """
    result: dict[str, bool] = {}
    with audit_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry: dict[str, Any] = json.loads(line)
            raw_path = entry.get("asr_output_path", "")
            if not raw_path:
                continue
            key = os.path.normpath(raw_path)
            result[key] = not bool(entry.get("low_value_caption", True))
    return result


def iter_gensurgery_sources(
    videos_dir: Path,
    vad_audit: dict[str, bool],
) -> Iterator[tuple[Path, Path, str, bool, float]]:
    """Yield ``(vtt_path, video_path, category, is_manual, quality)`` for valid narrated videos.

    Manual ``.en.vtt`` files are used unconditionally (not covered by the VAD
    audit).  ASR ``.asr.en.vtt`` files are used only when the VAD audit marks
    them as having substantive narration (``low_value_caption=false``).
    """
    for video_path in sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    ):
        category = category_for_video(video_path, videos_dir)
        manual = manual_subtitle_path(video_path)
        asr = asr_subtitle_path(video_path)

        if manual.exists():
            yield manual, video_path, category, True, 1.0
        elif asr.exists():
            key = os.path.normpath(str(asr))
            if vad_audit.get(key, False):
                yield asr, video_path, category, False, 0.8


def process_gensurgery(
    gensurgery_dir: Path,
    *,
    data_root: Path,
    target_sec: float,
    max_sec: float,
    min_words: int,
    limit: int | None,
    dry_run: bool,
) -> tuple[list[Chunk], dict[str, Any]]:
    videos_dir = gensurgery_dir / "videos"
    audit_candidates = sorted(gensurgery_dir.glob("vad_audit_*.jsonl"))
    if not audit_candidates:
        raise FileNotFoundError(
            f"No vad_audit_*.jsonl found under {gensurgery_dir}. Run the VAD audit script first."
        )
    audit_path = audit_candidates[-1]  # use the most recent audit
    print(f"[gensurgery] Using VAD audit: {audit_path.name}", file=sys.stderr)

    vad_audit = load_vad_audit(audit_path)
    print(f"[gensurgery] Loaded {len(vad_audit)} ASR audit entries", file=sys.stderr)

    stats: dict[str, Any] = {
        "total_videos_scanned": 0,
        "manual_vtt_used": 0,
        "asr_vtt_used": 0,
        "skipped_no_subtitle": 0,
        "skipped_empty_vtt": 0,
        "skipped_no_segments": 0,
        "chunks_written": 0,
        "by_category": defaultdict(lambda: {"videos": 0, "chunks": 0}),
    }

    all_chunks: list[Chunk] = []
    videos_seen: set[Path] = set()

    # Count skipped (no subtitle) by scanning all video files once.
    all_videos = sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    stats["total_videos_scanned"] = len(all_videos)

    video_count = 0
    for vtt_path, video_path, category, is_manual, quality in iter_gensurgery_sources(
        videos_dir, vad_audit
    ):
        if vtt_path in videos_seen:
            continue
        videos_seen.add(vtt_path)

        if limit is not None and video_count >= limit:
            break
        video_count += 1

        if is_manual:
            stats["manual_vtt_used"] += 1
        else:
            stats["asr_vtt_used"] += 1

        segments = load_vtt_segments(vtt_path, is_manual=is_manual)
        if not segments:
            stats["skipped_empty_vtt"] += 1
            continue
        if not any(s.text for s in segments):
            stats["skipped_no_segments"] += 1
            continue

        procedure = CATEGORY_TO_PROCEDURE.get(category, "unknown")
        url = str(video_path.relative_to(data_root))

        chunks = merge_segments_into_chunks(
            segments,
            url=url,
            procedure=procedure,
            quality=quality,
            target_sec=target_sec,
            max_sec=max_sec,
            min_words=min_words,
        )

        all_chunks.extend(chunks)
        cat_stats = stats["by_category"][category]
        cat_stats["videos"] += 1
        cat_stats["chunks"] += len(chunks)

    # Count videos with no subtitle at all.
    used_video_ids = {p.name.split(".")[0] for p in videos_seen}
    all_video_ids = {p.name.split(".")[0] for p in all_videos}
    stats["skipped_no_subtitle"] = len(all_video_ids - used_video_ids)
    stats["chunks_written"] = len(all_chunks)
    stats["by_category"] = dict(stats["by_category"])

    return all_chunks, stats


# ---------------------------------------------------------------------------
# SurgLaVi pipeline
# ---------------------------------------------------------------------------


def load_surglavi_videos(videos_csv: Path) -> dict[str, dict[str, str]]:
    """Return ``{name_hash: {"url": str, "procedure_type": str}}``."""
    result: dict[str, dict[str, str]] = {}
    with videos_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.get("name", "").strip()
            if not name:
                continue
            result[name] = {
                "url": row.get("url", "").strip(),
                "procedure_type": row.get("procedure_type", "unknown").strip().lower(),
            }
    return result


def load_surglavi_captions(
    captions_csv: Path,
) -> dict[str, list[dict[str, str]]]:
    """Return ``{video_name: [caption_row, ...]}`` filtered to fine-level descriptive captions.

    Only ``level_id == "1"`` (fine level) is used to avoid cross-level timestamp
    overlaps.  Rows are sorted by ``start_time`` within each video.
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
            caption_text = row.get("caption", "").strip()
            if not caption_text:
                continue
            video_name = row.get("video_name", "").strip()
            if not video_name:
                continue
            per_video[video_name].append(row)

    # Sort each video's captions by start_time.
    for rows in per_video.values():
        rows.sort(key=lambda r: float(r.get("start_time", 0)))

    return dict(per_video)


def process_surglavi(
    surglavi_dir: Path,
    *,
    min_words: int,
    limit: int | None,
    dry_run: bool,
) -> tuple[list[Chunk], dict[str, Any]]:
    ide_exports = surglavi_dir / "ide_exports"
    captions_csv = ide_exports / "captions.csv"
    videos_csv = ide_exports / "videos.csv"

    for p in (captions_csv, videos_csv):
        if not p.exists():
            raise FileNotFoundError(
                f"Required SurgLaVi file not found: {p}. "
                "Check --surglavi-dir points to SurgLaVi/SurgLaVi/data."
            )

    print(f"[surglavi] Loading videos metadata from {videos_csv.name}", file=sys.stderr)
    videos = load_surglavi_videos(videos_csv)
    print(f"[surglavi] Loaded {len(videos)} video records", file=sys.stderr)

    print(f"[surglavi] Loading captions from {captions_csv.name}", file=sys.stderr)
    captions = load_surglavi_captions(captions_csv)
    print(f"[surglavi] Loaded captions for {len(captions)} videos", file=sys.stderr)

    stats: dict[str, Any] = {
        "total_videos": len(captions),
        "skipped_no_video_meta": 0,
        "skipped_empty_segments": 0,
        "chunks_written": 0,
        "by_procedure_type": defaultdict(lambda: {"videos": 0, "chunks": 0}),
    }

    all_chunks: list[Chunk] = []
    video_count = 0

    for video_name, caption_rows in captions.items():
        if limit is not None and video_count >= limit:
            break
        video_count += 1

        video_meta = videos.get(video_name)
        if video_meta is None:
            stats["skipped_no_video_meta"] += 1
            continue

        url = video_meta["url"]
        procedure = video_meta["procedure_type"] or "unknown"

        # Each SurgLaVi caption row is already an expert-annotated, semantically
        # complete description of a specific surgical action — emit one chunk per row
        # rather than accumulating by time.
        chunks = []
        for r in caption_rows:
            text = r.get("caption", "").strip()
            if not text or len(text.split()) < min_words:
                continue
            chunks.append(
                Chunk(
                    url=url,
                    start_sec=float(r["start_time"]),
                    end_sec=float(r["end_time"]),
                    transcript=text,
                    procedure=procedure,
                    quality=0.9,
                )
            )
        if not chunks:
            stats["skipped_empty_segments"] += 1
            continue

        all_chunks.extend(chunks)
        pt_stats = stats["by_procedure_type"][procedure]
        pt_stats["videos"] += 1
        pt_stats["chunks"] += len(chunks)

    stats["chunks_written"] = len(all_chunks)
    stats["by_procedure_type"] = dict(stats["by_procedure_type"])

    return all_chunks, stats


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "url": chunk.url,
        "start_sec": round(chunk.start_sec, 3),
        "end_sec": round(chunk.end_sec, 3),
        "transcript": chunk.transcript,
        "frame_ids": [],
        "procedure": chunk.procedure,
        "phase": chunk.phase,
        "quality": chunk.quality,
    }


def write_jsonl(path: Path, chunks: list[Chunk], *, dry_run: bool) -> int:
    if dry_run:
        return len(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n")
    return len(chunks)


def write_stats(path: Path, stats: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Argument parser and entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert narrated surgical tutorial videos into JSONL chunks for KB ingest."
    )
    parser.add_argument(
        "--gensurgery-dir",
        default="../../raw_data/knowledge_base/gensurgery",
        help="Root of downloaded GenSurgery data (contains videos/ and vad_audit_*.jsonl)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Base directory for relative video paths written to the url field. "
            "Defaults to the parent of --gensurgery-dir (raw_data/knowledge_base/)."
        ),
    )
    parser.add_argument(
        "--surglavi-dir",
        default="../../SurgLaVi/SurgLaVi/data",
        help="Root of SurgLaVi data (contains ide_exports/captions.csv and ide_exports/videos.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="../../raw_data/knowledge_base/chunks",
        help="Directory to write gensurgery_chunks.jsonl, surglavi_chunks.jsonl, build_stats.json",
    )
    parser.add_argument(
        "--target-duration",
        type=float,
        default=60.0,
        metavar="SEC",
        help="Target chunk duration in seconds (default: 60)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=90.0,
        metavar="SEC",
        help="Hard cap on chunk duration before forced split (default: 90)",
    )
    parser.add_argument(
        "--min-transcript-words",
        type=int,
        default=30,
        help="Minimum word count to keep a chunk (default: 30)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N videos per dataset — useful for quick testing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats only; do not write output files",
    )
    parser.add_argument(
        "--skip-gensurgery",
        action="store_true",
        help="Skip the GenSurgery dataset",
    )
    parser.add_argument(
        "--skip-surglavi",
        action="store_true",
        help="Skip the SurgLaVi dataset",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    gensurgery_dir = resolve_path(args.gensurgery_dir, script_dir)
    surglavi_dir = resolve_path(args.surglavi_dir, script_dir)
    output_dir = resolve_path(args.output_dir, script_dir)

    if args.data_root is not None:
        data_root = resolve_path(args.data_root, script_dir)
    else:
        data_root = gensurgery_dir.parent  # raw_data/knowledge_base/

    combined_stats: dict[str, Any] = {}

    # --- GenSurgery ---
    if not args.skip_gensurgery:
        print("[gensurgery] Processing...", file=sys.stderr)
        gs_chunks, gs_stats = process_gensurgery(
            gensurgery_dir,
            data_root=data_root,
            target_sec=args.target_duration,
            max_sec=args.max_duration,
            min_words=args.min_transcript_words,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        n = write_jsonl(output_dir / "gensurgery_chunks.jsonl", gs_chunks, dry_run=args.dry_run)
        print(
            f"[gensurgery] {gs_stats['manual_vtt_used']} manual + "
            f"{gs_stats['asr_vtt_used']} ASR VTTs → {n} chunks",
            file=sys.stderr,
        )
        combined_stats["gensurgery"] = gs_stats
    else:
        print("[gensurgery] Skipped.", file=sys.stderr)

    # --- SurgLaVi ---
    if not args.skip_surglavi:
        print("[surglavi] Processing...", file=sys.stderr)
        sl_chunks, sl_stats = process_surglavi(
            surglavi_dir,
            min_words=args.min_transcript_words,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        n = write_jsonl(output_dir / "surglavi_chunks.jsonl", sl_chunks, dry_run=args.dry_run)
        print(
            f"[surglavi] {sl_stats['total_videos']} videos → {n} chunks",
            file=sys.stderr,
        )
        combined_stats["surglavi"] = sl_stats
    else:
        print("[surglavi] Skipped.", file=sys.stderr)

    write_stats(output_dir / "build_stats.json", combined_stats, dry_run=args.dry_run)

    if args.dry_run:
        print("\n--- DRY RUN STATS ---")
        print(json.dumps(combined_stats, indent=2))
    else:
        print(f"\nOutput written to: {output_dir}", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
