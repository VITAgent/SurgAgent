"""Build KB chunks from GenSurgery narrated surgical videos.

Sources:
  - GenSurgery downloaded videos (videos/): each video must have a companion
    subtitle file.  Manual ``.en.vtt`` files are used unconditionally (quality=1.0).
    ASR ``.asr.en.vtt`` files are used only when the VAD audit marks the video as
    having substantive narration (quality=0.8).
  - VAD audit JSONL (vad_audit_*.jsonl): identifies narrated ASR videos.

Output: gensurgery_chunks.jsonl in --output-dir, one JSON row per merged chunk:
    {"url": "raw_data/knowledge_base/gensurgery/videos/robotic_chole/foo.mp4",
     "start_sec": 12.0, "end_sec": 74.5, "transcript": "...",
     "procedure": "cholecystectomy", "source": "gensurgery",
     "frame_ids": [], "phase": [], "quality": 0.8}

Examples:
    # Dry-run (first 5 videos)
    python scripts/knowledge_base/build_gensurgery_chunks.py --limit 5 --dry-run

    # Full run
    python scripts/knowledge_base/build_gensurgery_chunks.py \\
        --gensurgery-dir raw_data/knowledge_base/gensurgery \\
        --output-dir raw_data/knowledge_base/chunks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm")

VTT_TAG_RE = re.compile(r"<[^>]+>")
WEBVTT_TIMESTAMP_RE = re.compile(r"([\d:]+\.[\d]+)\s*-->\s*([\d:]+\.[\d]+)")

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
    source: str = "gensurgery"
    frame_ids: list[str] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)
    quality: float = 0.8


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


def manual_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".en.vtt")


def asr_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".asr.en.vtt")


def category_for_video(video_path: Path, videos_dir: Path) -> str:
    parent = video_path.relative_to(videos_dir).parent
    return str(parent) if str(parent) != "." else "uncategorized"


# ---------------------------------------------------------------------------
# VTT parsing
# ---------------------------------------------------------------------------


def parse_vtt_timestamp(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return int(parts[0]) * 60 + float(parts[1])


def clean_vtt_text(text: str) -> str:
    text = VTT_TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_asr_vtt(vtt_text: str) -> list[RawSegment]:
    """Parse a clean Whisper-generated WebVTT (no rolling duplicates, no tags)."""
    segments: list[RawSegment] = []
    for block in re.split(r"\n{2,}", vtt_text.strip()):
        m = WEBVTT_TIMESTAMP_RE.search(block)
        if not m:
            continue
        start_sec = parse_vtt_timestamp(m.group(1))
        end_sec = parse_vtt_timestamp(m.group(2))
        lines_after = block[m.end():].strip().splitlines()
        text = clean_vtt_text(" ".join(lines_after))
        if text:
            segments.append(RawSegment(start_sec=start_sec, end_sec=end_sec, text=text))
    return segments


def parse_manual_vtt(vtt_text: str) -> list[RawSegment]:
    """Parse YouTube's rolling-accumulation WebVTT format.

    YouTube emits many short transition cues (< 0.5 s) that duplicate the
    accumulated sentence so far.  We keep only the long cues and take just the
    last non-empty line (the newly added words).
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
            continue
        lines_after = [clean_vtt_text(ln) for ln in block[m.end():].strip().splitlines()]
        non_empty = [ln for ln in lines_after if ln]
        if not non_empty:
            continue
        last_line = non_empty[-1]
        if last_line == prev_text:
            continue
        prev_text = last_line
        segments.append(RawSegment(start_sec=start_sec, end_sec=end_sec, text=last_line))
    return segments


def load_vtt_segments(vtt_path: Path, *, is_manual: bool) -> list[RawSegment]:
    try:
        text = vtt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    stripped = text.strip()
    if not stripped or stripped == "WEBVTT":
        return []
    return parse_manual_vtt(text) if is_manual else parse_asr_vtt(text)


# ---------------------------------------------------------------------------
# Chunking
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
            acc_start = seg.end_sec
            acc_end = seg.end_sec
            acc_texts = []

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
            last = chunks[-1]
            chunks[-1] = Chunk(
                url=url,
                start_sec=last.start_sec,
                end_sec=acc_end,
                transcript=last.transcript + " " + tail_transcript,
                procedure=last.procedure,
                quality=last.quality,
            )

    return chunks


# ---------------------------------------------------------------------------
# VAD audit
# ---------------------------------------------------------------------------


def load_vad_audit(audit_path: Path) -> dict[str, bool]:
    """Return ``{normpath(asr_output_path): is_valid}`` from the VAD audit JSONL."""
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


# ---------------------------------------------------------------------------
# Source iterator
# ---------------------------------------------------------------------------


def iter_gensurgery_sources(
    videos_dir: Path,
    vad_audit: dict[str, bool],
) -> Iterator[tuple[Path, Path, str, bool, float]]:
    """Yield ``(vtt_path, video_path, category, is_manual, quality)`` for narrated videos."""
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


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    gensurgery_dir = resolve_path(args.gensurgery_dir, script_dir)
    output_dir = resolve_path(args.output_dir, script_dir)

    if args.data_root is not None:
        data_root = resolve_path(args.data_root, script_dir)
    else:
        data_root = gensurgery_dir.parent  # raw_data/knowledge_base/

    videos_dir = gensurgery_dir / "videos"
    if not videos_dir.exists():
        raise FileNotFoundError(f"GenSurgery videos dir not found: {videos_dir}")

    audit_candidates = sorted(gensurgery_dir.glob("vad_audit_*.jsonl"))
    if not audit_candidates:
        raise FileNotFoundError(
            f"No vad_audit_*.jsonl found under {gensurgery_dir}. Run the VAD audit script first."
        )
    audit_path = audit_candidates[-1]
    print(f"[gensurgery] Using VAD audit: {audit_path.name}", file=sys.stderr)

    vad_audit = load_vad_audit(audit_path)
    print(f"[gensurgery] Loaded {len(vad_audit)} ASR audit entries", file=sys.stderr)

    all_videos = sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    print(f"[gensurgery] {len(all_videos)} total video files found", file=sys.stderr)

    stats: dict[str, Any] = {
        "total_videos_scanned": len(all_videos),
        "manual_vtt_used": 0,
        "asr_vtt_used": 0,
        "skipped_no_subtitle": 0,
        "skipped_empty_vtt": 0,
        "skipped_no_segments": 0,
        "chunks_written": 0,
        "by_category": {},
    }
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"videos": 0, "chunks": 0})

    all_chunks: list[Chunk] = []
    videos_seen: set[Path] = set()
    video_count = 0

    for vtt_path, video_path, category, is_manual, quality in iter_gensurgery_sources(
        videos_dir, vad_audit
    ):
        if vtt_path in videos_seen:
            continue
        videos_seen.add(vtt_path)

        if args.limit is not None and video_count >= args.limit:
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
            target_sec=args.target_duration,
            max_sec=args.max_duration,
            min_words=args.min_words,
        )

        all_chunks.extend(chunks)
        by_category[category]["videos"] += 1
        by_category[category]["chunks"] += len(chunks)

    used_video_ids = {p.name.split(".")[0] for p in videos_seen}
    all_video_ids = {p.name.split(".")[0] for p in all_videos}
    stats["skipped_no_subtitle"] = len(all_video_ids - used_video_ids)
    stats["chunks_written"] = len(all_chunks)
    stats["by_category"] = dict(by_category)

    print(
        f"[gensurgery] {stats['manual_vtt_used']} manual + {stats['asr_vtt_used']} ASR VTTs "
        f"→ {len(all_chunks)} chunks "
        f"(skipped: {stats['skipped_no_subtitle']} no subtitle, "
        f"{stats['skipped_empty_vtt']} empty VTT, {stats['skipped_no_segments']} no segments)",
        file=sys.stderr,
    )

    if args.dry_run:
        print("\n--- DRY RUN STATS ---")
        print(json.dumps(stats, indent=2))
        if all_chunks:
            print("\nSample chunks (first 3):")
            for c in all_chunks[:3]:
                d = asdict(c)
                d["transcript"] = d["transcript"][:120] + "..." if len(d["transcript"]) > 120 else d["transcript"]
                print(json.dumps(d, ensure_ascii=False))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "gensurgery_chunks.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    print(f"[gensurgery] Written {len(all_chunks)} chunks to {out_jsonl}", file=sys.stderr)

    stats_path = output_dir / "gensurgery_build_stats.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[gensurgery] Stats written to {stats_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build KB chunks from GenSurgery narrated surgical videos using VTT subtitles. "
            "Manual .en.vtt used at quality=1.0; ASR .asr.en.vtt used at quality=0.8 "
            "when the VAD audit marks the video as narrated."
        )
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
            "Base directory for relative paths written to the url field. "
            "Defaults to the parent of --gensurgery-dir (raw_data/knowledge_base/)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="../../raw_data/knowledge_base/chunks",
        help="Directory to write gensurgery_chunks.jsonl and gensurgery_build_stats.json",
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
        "--min-words",
        type=int,
        default=30,
        help="Minimum word count to keep a chunk (default: 30)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N videos — useful for quick testing",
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
