"""Generate draft ASR subtitles for GenSurgery videos without downloaded captions.

This script scans the local GenSurgery video tree, identifies video files missing
downloaded ``.en.vtt`` subtitles, extracts temporary 16 kHz mono WAV audio with
ffmpeg, and uses ``faster-whisper`` to create sidecar ``.asr.en.vtt`` drafts.

Examples:
    python scripts/knowledge_base/transcribe_gensurgery_missing_subtitles.py --count-only
    python scripts/knowledge_base/transcribe_gensurgery_missing_subtitles.py
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class SubtitleSegment:
    start_sec: float
    end_sec: float
    text: str


def resolve_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return script_dir / path


def with_timestamp_suffix(path: Path, stamp: str) -> Path:
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate .asr.en.vtt draft subtitles for GenSurgery videos that do not already "
            "have downloaded .en.vtt captions."
        )
    )
    parser.add_argument(
        "--videos-dir",
        default="../../raw_data/knowledge_base/gensurgery/videos",
        help="Root directory containing downloaded GenSurgery videos",
    )
    parser.add_argument(
        "--stats-file",
        default="../../raw_data/knowledge_base/gensurgery/asr_stats.json",
        help="Base path for JSON run statistics",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="faster-whisper model name or local path (default: large-v3)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Inference device passed to faster-whisper (default: cuda)",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        help="faster-whisper compute type (default: float16)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language hint passed to faster-whisper (default: en)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for transcription (default: 5)",
    )
    parser.add_argument(
        "--vad-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable faster-whisper VAD filtering (default: enabled)",
    )
    parser.add_argument(
        "--only-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip videos that already have manual .en.vtt subtitles (default: enabled)",
    )
    parser.add_argument(
        "--overwrite-asr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rewrite existing .asr.en.vtt drafts instead of skipping them",
    )
    parser.add_argument(
        "--count-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Scan and report subtitle/ASR counts without transcribing any videos",
    )
    return parser


def _resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install system ffmpeg or keep "
            "imageio-ffmpeg available in the environment."
        ) from exc
    return get_ffmpeg_exe()


def iter_video_paths(videos_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in videos_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )


def manual_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".en.vtt")


def asr_subtitle_path(video_path: Path) -> Path:
    return video_path.with_suffix(".asr.en.vtt")


def category_for_video(video_path: Path, videos_dir: Path) -> str:
    parent = video_path.relative_to(videos_dir).parent
    return str(parent) if str(parent) != "." else "uncategorized"


def should_process_video(
    video_path: Path,
    *,
    only_missing: bool,
    overwrite_asr: bool,
) -> tuple[bool, str]:
    manual_path = manual_subtitle_path(video_path)
    if only_missing and manual_path.exists():
        return (False, "manual_vtt_present")

    if asr_subtitle_path(video_path).exists() and not overwrite_asr:
        return (False, "skipped_existing_asr")

    return (True, "process")


def clean_subtitle_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def format_vtt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def write_webvtt(path: Path, segments: Sequence[SubtitleSegment]) -> int:
    kept: list[SubtitleSegment] = []
    for segment in segments:
        text = clean_subtitle_text(segment.text)
        if not text:
            continue
        start_sec = max(0.0, float(segment.start_sec))
        end_sec = max(start_sec, float(segment.end_sec))
        kept.append(SubtitleSegment(start_sec=start_sec, end_sec=end_sec, text=text))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("WEBVTT\n\n")
        for segment in kept:
            handle.write(
                f"{format_vtt_timestamp(segment.start_sec)} --> "
                f"{format_vtt_timestamp(segment.end_sec)}\n"
            )
            handle.write(f"{segment.text}\n\n")
    return len(kept)


def extract_audio_to_wav(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RuntimeError(f"ffmpeg failed for {video_path}: {stderr or 'unknown error'}")


def load_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is required for ASR drafts. Install with: pip install 'surgagent[asr]'"
        ) from exc
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def transcribe_audio(
    model: Any,
    audio_path: Path,
    *,
    language: str,
    beam_size: int,
    vad_filter: bool,
) -> list[SubtitleSegment]:
    segments_iter, _info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
    )
    segments: list[SubtitleSegment] = []
    for segment in segments_iter:
        segments.append(
            SubtitleSegment(
                start_sec=float(segment.start),
                end_sec=float(segment.end),
                text=str(segment.text),
            )
        )
    return segments


def _new_counter() -> dict[str, int]:
    return {
        "videos_seen": 0,
        "manual_vtt_present": 0,
        "existing_asr_vtt": 0,
        "eligible_for_processing": 0,
        "asr_written": 0,
        "skipped_existing_asr": 0,
        "failed": 0,
    }


def _new_category_stats() -> dict[str, Any]:
    return {
        **_new_counter(),
        "sample_failures": [],
    }


def collect_scan_stats(
    video_paths: Sequence[Path],
    *,
    videos_dir: Path,
    only_missing: bool,
    overwrite_asr: bool,
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    totals = _new_counter()
    categories: dict[str, dict[str, Any]] = {}

    for video_path in video_paths:
        category = category_for_video(video_path, videos_dir)
        category_stats = categories.setdefault(category, _new_category_stats())

        totals["videos_seen"] += 1
        category_stats["videos_seen"] += 1

        has_manual_vtt = manual_subtitle_path(video_path).exists()
        has_asr_vtt = asr_subtitle_path(video_path).exists()
        should_process, reason = should_process_video(
            video_path,
            only_missing=only_missing,
            overwrite_asr=overwrite_asr,
        )

        if has_manual_vtt:
            totals["manual_vtt_present"] += 1
            category_stats["manual_vtt_present"] += 1

        if has_asr_vtt:
            totals["existing_asr_vtt"] += 1
            category_stats["existing_asr_vtt"] += 1

        if should_process:
            totals["eligible_for_processing"] += 1
            category_stats["eligible_for_processing"] += 1
        elif reason == "skipped_existing_asr":
            totals["skipped_existing_asr"] += 1
            category_stats["skipped_existing_asr"] += 1

    return totals, categories


def print_stats_summary(
    *,
    heading: str,
    totals: dict[str, int],
    categories: dict[str, dict[str, Any]],
) -> None:
    print("\n" + "=" * 72)
    print(heading)
    for category in sorted(categories):
        stat = categories[category]
        print(
            f"{category}: videos_seen={stat['videos_seen']}, "
            f"manual_vtt_present={stat['manual_vtt_present']}, "
            f"existing_asr_vtt={stat['existing_asr_vtt']}, "
            f"eligible_for_processing={stat['eligible_for_processing']}, "
            f"asr_written={stat['asr_written']}, "
            f"skipped_existing_asr={stat['skipped_existing_asr']}, "
            f"failed={stat['failed']}"
        )
    print("-" * 72)
    print(
        f"TOTAL: videos_seen={totals['videos_seen']}, "
        f"manual_vtt_present={totals['manual_vtt_present']}, "
        f"existing_asr_vtt={totals['existing_asr_vtt']}, "
        f"eligible_for_processing={totals['eligible_for_processing']}, "
        f"asr_written={totals['asr_written']}, "
        f"skipped_existing_asr={totals['skipped_existing_asr']}, "
        f"failed={totals['failed']}"
    )


def write_stats_file(
    *,
    stats_path: Path,
    created_at_iso: str,
    videos_dir: Path,
    ffmpeg_bin: str | None,
    args: argparse.Namespace,
    totals: dict[str, int],
    categories: dict[str, dict[str, Any]],
) -> Path:
    stats_payload = {
        "created_at_utc": created_at_iso,
        "videos_dir": str(videos_dir),
        "ffmpeg": ffmpeg_bin,
        "config": {
            "model": args.model,
            "device": args.device,
            "compute_type": args.compute_type,
            "language": args.language,
            "beam_size": args.beam_size,
            "vad_filter": bool(args.vad_filter),
            "only_missing": bool(args.only_missing),
            "overwrite_asr": bool(args.overwrite_asr),
            "count_only": bool(args.count_only),
        },
        "totals": totals,
        "categories": categories,
    }

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, indent=2)

    print(f"Stats JSON saved to: {stats_path}")
    return stats_path


def run(args: argparse.Namespace) -> Path:
    script_dir = Path(__file__).resolve().parent
    videos_dir = resolve_path(args.videos_dir, script_dir)
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {videos_dir}")

    created_at = datetime.now(timezone.utc)
    created_at_iso = created_at.isoformat()
    stamp = created_at.strftime("%Y-%m-%d_%H-%M-%S_UTC")
    stats_path = with_timestamp_suffix(resolve_path(args.stats_file, script_dir), stamp)

    video_paths = iter_video_paths(videos_dir)
    model: Any | None = None

    print(f"Scanning videos under: {videos_dir}")
    print(f"Found {len(video_paths)} video files matching {VIDEO_SUFFIXES}")
    totals, categories = collect_scan_stats(
        video_paths,
        videos_dir=videos_dir,
        only_missing=args.only_missing,
        overwrite_asr=args.overwrite_asr,
    )
    print_stats_summary(
        heading="Preflight ASR scan summary",
        totals=totals,
        categories=categories,
    )

    ffmpeg_bin: str | None = None
    if args.count_only:
        print("Count-only mode enabled; skipping ffmpeg and faster-whisper transcription.")
        return write_stats_file(
            stats_path=stats_path,
            created_at_iso=created_at_iso,
            videos_dir=videos_dir,
            ffmpeg_bin=ffmpeg_bin,
            args=args,
            totals=totals,
            categories=categories,
        )
    elif totals["eligible_for_processing"] == 0:
        print("No videos match the current processing criteria; nothing to transcribe.")
        return write_stats_file(
            stats_path=stats_path,
            created_at_iso=created_at_iso,
            videos_dir=videos_dir,
            ffmpeg_bin=ffmpeg_bin,
            args=args,
            totals=totals,
            categories=categories,
        )

    ffmpeg_bin = _resolve_ffmpeg()

    for index, video_path in enumerate(video_paths, start=1):
        category = category_for_video(video_path, videos_dir)
        category_stats = categories[category]
        should_process, reason = should_process_video(
            video_path,
            only_missing=args.only_missing,
            overwrite_asr=args.overwrite_asr,
        )

        if not should_process:
            print(f"[{category}] ({index}/{len(video_paths)}) skip {video_path.name}: {reason}")
            continue

        if model is None:
            print(
                f"Loading faster-whisper model={args.model} device={args.device} "
                f"compute_type={args.compute_type}"
            )
            model = load_whisper_model(args.model, args.device, args.compute_type)

        output_path = asr_subtitle_path(video_path)
        print(f"[{category}] ({index}/{len(video_paths)}) transcribe {video_path.name}")

        try:
            with tempfile.TemporaryDirectory(prefix="gensurgery_asr_") as temp_dir:
                wav_path = Path(temp_dir) / f"{video_path.stem}.wav"
                extract_audio_to_wav(video_path, wav_path, ffmpeg_bin)
                segments = transcribe_audio(
                    model,
                    wav_path,
                    language=args.language,
                    beam_size=args.beam_size,
                    vad_filter=args.vad_filter,
                )
            cues_written = write_webvtt(output_path, segments)
        except Exception as exc:  # noqa: BLE001
            totals["failed"] += 1
            category_stats["failed"] += 1
            failure = {"video_path": str(video_path), "error": str(exc)}
            if len(category_stats["sample_failures"]) < 10:
                category_stats["sample_failures"].append(failure)
            print(f"[{category}] ERROR: {video_path.name}: {exc}")
            continue

        totals["asr_written"] += 1
        category_stats["asr_written"] += 1
        print(f"[{category}] wrote {output_path.name} ({cues_written} cues)")

    print_stats_summary(
        heading="Final ASR statistics",
        totals=totals,
        categories=categories,
    )
    return write_stats_file(
        stats_path=stats_path,
        created_at_iso=created_at_iso,
        videos_dir=videos_dir,
        ffmpeg_bin=ffmpeg_bin,
        args=args,
        totals=totals,
        categories=categories,
    )


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
