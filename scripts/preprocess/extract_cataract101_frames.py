#!/usr/bin/env python3
"""Extract 1 Hz frames (indices 0, 25, 50, … at 25 fps) for Cataract-101 videos.

Reads ``videos.csv`` (semicolon-separated: VideoID;Frames;FPS;Surgeon;Experience),
finds each ``{VideoID}.mp4`` (or ``--video-ext``) under ``--videos-dir``, and writes::

    {output_root}/cataract-101/frames/video/{VideoID}/frame_{index:06d}.jpg

Requires **OpenCV** (``pip install opencv-python-headless``) or **ffmpeg** on PATH
(used as fallback: one subprocess per frame, slower).

Example::

    python scripts/preprocess/extract_cataract101_frames.py \\
        --videos-csv raw_data/cataract101/videos.csv \\
        --videos-dir raw_data/cataract101/videos \\
        --output-root data
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


def _read_videos_csv(path: Path) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    text = path.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("videoid"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "video_id": int(parts[0]),
                "frames": int(parts[1]),
                "fps": int(parts[2]),
                "surgeon": int(parts[3]),
                "experience": int(parts[4]),
            }
        )
    return rows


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


def _extract_with_cv2(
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
    n = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    f = 0
    while f < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            print(f"  Warning: cannot read frame {f} from {video_path.name}", file=sys.stderr)
            f += fps
            continue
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


def _extract_with_ffmpeg(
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
            print(f"  Warning: ffmpeg failed at frame {f} {video_path.name}", file=sys.stderr)
        f += fps
    return n


def main() -> int:
    p = argparse.ArgumentParser(description="Cataract-101: extract 1 Hz JPEGs aligned to frame indices")
    p.add_argument("--videos-csv", type=Path, required=True, help="videos.csv (VideoID;Frames;FPS;...)")
    p.add_argument("--videos-dir", type=Path, required=True, help="Directory containing {VideoID}.mp4")
    p.add_argument("--output-root", type=Path, default=Path("data"), help="Creates cataract-101/frames/video/…")
    p.add_argument("--video-ext", default=".mp4", help="Video file extension (default .mp4)")
    p.add_argument(
        "--video-stem-prefix",
        default="",
        help="Filename prefix before VideoID, e.g. ``case_`` for ``case_269.mp4``",
    )
    p.add_argument("--max-videos", type=int, default=None, help="Process only first N rows (debug)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing JPEGs")
    p.add_argument(
        "--backend",
        choices=("auto", "cv2", "ffmpeg"),
        default="auto",
        help="Frame extraction backend (default: try cv2 then ffmpeg)",
    )
    args = p.parse_args()

    if not args.videos_csv.is_file():
        print(f"Missing CSV: {args.videos_csv}", file=sys.stderr)
        return 1
    if not args.videos_dir.is_dir():
        print(f"Missing videos dir: {args.videos_dir}", file=sys.stderr)
        return 1

    rows = _read_videos_csv(args.videos_csv)
    if args.max_videos is not None:
        rows = rows[: args.max_videos]

    out_root = args.output_root.resolve()
    use_cv2 = args.backend == "cv2"
    use_ffmpeg = args.backend == "ffmpeg"
    if args.backend == "auto":
        try:
            import cv2  # noqa: F401, PLC0415

            use_cv2 = True
        except ImportError:
            use_ffmpeg = True

    total_written = 0
    for row in rows:
        vid = row["video_id"]
        nframes = row["frames"]
        fps = row["fps"]
        if fps != 25:
            print(f"  Warning: video {vid} FPS={fps}, expected 25; still using step {fps} for 1 Hz", file=sys.stderr)
        vpath = args.videos_dir / f"{args.video_stem_prefix}{vid}{args.video_ext}"
        if not vpath.is_file():
            print(f"  Skip {vid}: missing {vpath.name}", file=sys.stderr)
            continue
        dest = out_root / "cataract-101" / "frames" / "video" / str(vid)
        if use_cv2:
            n = _extract_with_cv2(
                vpath, dest, nframes, fps, overwrite=args.overwrite
            )
        else:
            n = _extract_with_ffmpeg(
                vpath, dest, nframes, fps, overwrite=args.overwrite
            )
        print(f"  Video {vid}: wrote ~{n} frames under {dest.relative_to(out_root)}")
        total_written += n

    print(f"Done. Total frames written (approx): {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
