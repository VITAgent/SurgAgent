#!/usr/bin/env python3
"""Extract 1 Hz JPEG frames from PitVis pituitary surgery videos.

Reads ``video_{01-25}.mp4`` from the PitVis directory (24 fps constant
framerate per ``video_encoder_details.txt``) and writes::

    {output_root}/pitvis/frames/video_{id:02d}/frame_{index:06d}.jpg

where ``index`` is the actual video frame index (0, 24, 48, … at 24 fps).

Requires **OpenCV** (``pip install opencv-python-headless``) or **ffmpeg** on
PATH.

Example::

    python scripts/preprocess/extract_pitvis_frames.py \\
        --data-root data \\
        --output-root data

    # or explicitly:
    python scripts/preprocess/extract_pitvis_frames.py \\
        --videos-dir data/pitvis \\
        --output-root data
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

# PitVis videos are 24 fps constant (from video_encoder_details.txt)
DEFAULT_FPS = 24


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
    fps: int,
    *,
    overwrite: bool,
) -> int:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    f = 0
    while f < total_frames:
        dst = out_dir / f"frame_{f:06d}.jpg"
        if dst.exists() and not overwrite:
            f += fps
            n += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            print(f"  Warning: cannot read frame {f} from {video_path.name}", file=sys.stderr)
            f += fps
            continue
        cv2.imwrite(str(dst), bgr)
        n += 1
        f += fps
    cap.release()
    return n


def _extract_with_ffmpeg(
    video_path: Path,
    out_dir: Path,
    fps: int,
    *,
    overwrite: bool,
) -> int:
    ffmpeg = _resolve_ffmpeg()
    # Get total frame count via ffprobe
    try:
        import json as _json
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(video_path)]
        out = subprocess.check_output(cmd)
        streams = _json.loads(out).get("streams", [])
        vs = next((s for s in streams if s.get("codec_type") == "video"), {})
        total_frames = int(vs.get("nb_frames", 0))
        if total_frames == 0:
            dur = float(vs.get("duration", 0))
            total_frames = int(dur * fps)
    except Exception:
        total_frames = 999999  # fallback: iterate until failure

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
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n",
            "-ss", str(ss), "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2", str(dst),
        ]
        try:
            subprocess.run(cmd, check=True)
            if dst.exists():
                n += 1
            else:
                break  # past end of video
        except subprocess.CalledProcessError:
            break
        f += fps
    return n


def main() -> int:
    p = argparse.ArgumentParser(
        description="PitVis: extract 1 Hz JPEGs from video_01.mp4 … video_25.mp4"
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Dataset root; used to infer --videos-dir as {data_root}/pitvis when omitted",
    )
    p.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help="Directory containing video_01.mp4 … video_25.mp4 (default: {data_root}/pitvis)",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output root; writes pitvis/frames/video_{id:02d}/frame_{f:06d}.jpg",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Video framerate (default: {DEFAULT_FPS}); frame step = fps for 1 Hz",
    )
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing JPEGs")
    p.add_argument(
        "--backend",
        choices=("auto", "cv2", "ffmpeg"),
        default="auto",
    )
    p.add_argument("--max-videos", type=int, default=None, help="Process only first N videos (debug)")
    args = p.parse_args()

    videos_dir = (
        args.videos_dir.resolve()
        if args.videos_dir is not None
        else (args.data_root / "pitvis").resolve()
    )
    if not videos_dir.is_dir():
        print(f"Missing videos dir: {videos_dir}", file=sys.stderr)
        return 1

    use_cv2 = args.backend == "cv2"
    use_ffmpeg = args.backend == "ffmpeg"
    if args.backend == "auto":
        try:
            import cv2  # noqa: F401, PLC0415
            use_cv2 = True
        except ImportError:
            use_ffmpeg = True

    # Collect video_{01-25}.mp4
    pattern = re.compile(r"^video_(\d{2})\.mp4$")
    videos: list[tuple[int, Path]] = []
    for f in sorted(videos_dir.glob("video_*.mp4")):
        m = pattern.match(f.name)
        if m:
            videos.append((int(m.group(1)), f))
    videos.sort()

    if args.max_videos is not None:
        videos = videos[: args.max_videos]

    if not videos:
        print("No video_XX.mp4 files found in --videos-dir.", file=sys.stderr)
        return 1

    out_root = args.output_root.resolve()
    fps = args.fps
    total_written = 0

    for vid_id, vpath in videos:
        dest = out_root / "pitvis" / "frames" / f"video_{vid_id:02d}"
        print(f"  video_{vid_id:02d}: extracting at 1 Hz (step={fps}) → {dest.relative_to(out_root)}")
        if use_cv2:
            n = _extract_with_cv2(vpath, dest, fps, overwrite=args.overwrite)
        else:
            n = _extract_with_ffmpeg(vpath, dest, fps, overwrite=args.overwrite)
        print(f"    wrote ~{n} frames")
        total_written += n

    print(f"\nDone. Total frames written (approx): {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
