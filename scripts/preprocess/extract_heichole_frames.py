#!/usr/bin/env python3
"""Extract 1 Hz HeiChole JPEGs (frame indices 0, 25, 50, … at 25 fps).

Matches ``preprocess_heichole.py`` expectations::

    {output_root}/heichole/frames/{VideoStem}/frame_{index:06d}.jpg

``VideoStem`` is the basename of each video file, e.g. ``Hei-Chole10``.
This script processes only videos directly under ``--videos-dir`` (non-recursive),
so nested subfolders such as ``HD/`` are not included.

Requires OpenCV (``pip install opencv-python-headless``) or ffmpeg on PATH (fallback).

Example::

    python scripts/preprocess/extract_heichole_frames.py \\
        --videos-dir data/heichole/Videos/Full \\
        --output-root data
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}


def _resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # noqa: PLC0415

        return get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "Need ffmpeg on PATH or: pip install opencv-python-headless | imageio-ffmpeg"
        ) from exc


def _extract_cv2(
    video_path: Path,
    out_dir: Path,
    total_frames: int,
    fps: int,
    *,
    overwrite: bool,
) -> int:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open: {video_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    f = 0
    while f < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            print(f"  Warning: cannot read frame {f}", file=sys.stderr)
            break
        dst = out_dir / f"frame_{f:06d}.jpg"
        if dst.exists() and not overwrite:
            f += fps
            n += 1
            continue
        cv2.imwrite(str(dst), bgr)
        n += 1
        f += fps
    cap.release()
    return n


def _extract_ffmpeg(
    video_path: Path,
    out_dir: Path,
    total_frames: int,
    fps: int,
    *,
    overwrite: bool,
) -> int:
    ffmpeg = _resolve_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    f = 0
    while f < total_frames:
        dst = out_dir / f"frame_{f:06d}.jpg"
        if dst.exists() and not overwrite:
            f += fps
            n += 1
            continue
        ss = f / float(fps)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y" if overwrite else "-n",
            "-ss",
            str(ss),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dst),
        ]
        try:
            subprocess.run(cmd, check=True)
            n += 1
        except subprocess.CalledProcessError:
            print(f"  Warning: ffmpeg failed at frame {f}", file=sys.stderr)
            break
        f += fps
    return n


def _iter_videos(videos_dir: Path) -> list[Path]:
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Videos dir not found: {videos_dir}")
    videos = [
        p
        for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if not videos:
        raise FileNotFoundError(f"No video files found under {videos_dir}")
    return sorted(videos)


def _extract_one(video_path: Path, args: argparse.Namespace) -> int:
    stem = video_path.stem
    out_dir = args.output_root.resolve() / "heichole" / "frames" / stem

    use_cv2 = args.backend == "cv2"
    use_ffmpeg = args.backend == "ffmpeg"
    if args.backend == "auto":
        try:
            import cv2  # noqa: F401, PLC0415

            use_cv2 = True
        except ImportError:
            use_ffmpeg = True

    if use_cv2:
        import cv2  # noqa: PLC0415

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    else:
        total = 10**9  # ffmpeg loop breaks on failure

    if total <= 0:
        print("Could not read frame count; using ffmpeg until failure", file=sys.stderr)
        total = 10**9

    print(f"  Video stem: {stem}, ~{total} frames @ {args.video_fps} fps → 1 Hz under {out_dir}")
    if use_cv2:
        return _extract_cv2(video_path, out_dir, total, args.video_fps, overwrite=args.overwrite)
    if use_ffmpeg:
        return _extract_ffmpeg(video_path, out_dir, total, args.video_fps, overwrite=args.overwrite)
    raise AssertionError("No extraction backend selected.")


def main() -> int:
    p = argparse.ArgumentParser(description="HeiChole: extract 1 Hz frames to data/heichole/frames/<stem>/")
    p.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("data/heichole/Videos/Full"),
        help="Batch mode: process only top-level videos under this folder (default Full).",
    )
    p.add_argument("--output-root", type=Path, default=Path("data"))
    p.add_argument("--video-fps", type=int, default=25, help="Source FPS (default 25)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--backend", choices=("auto", "cv2", "ffmpeg"), default="auto")
    args = p.parse_args()

    try:
        targets = _iter_videos(args.videos_dir.resolve())
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Found {len(targets)} top-level videos under {args.videos_dir.resolve()}")

    total_written = 0
    processed = 0
    for video_path in targets:
        try:
            n = _extract_one(video_path, args)
            print(f"Done {video_path.name}. Wrote {n} JPEGs.")
            total_written += n
            processed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  Warning: failed {video_path}: {exc}", file=sys.stderr)
    if processed == 0:
        print("No videos were processed successfully.", file=sys.stderr)
        return 1
    print(f"Finished. Processed {processed}/{len(targets)} videos. Total JPEGs written: {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
