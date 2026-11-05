#!/usr/bin/env python3
"""Extract 1 Hz JPEG frames from MultiBypass140 videos.

Reads all MP4 files under BernBypass70/videos/ (BBP01–BBP70) and
StrasBypass70/videos/ (SBP01–SBP70), extracts one frame per second, and
writes::

    {output_root}/multibypass140/frames/{video_stem}/frame_{index:06d}.jpg

where ``index`` is the actual video frame index (0, fps, 2*fps, …).

Requires **OpenCV** (``pip install opencv-python-headless``) or **ffmpeg** on
PATH (slower fallback, one subprocess per frame).

Example::

    python scripts/preprocess/extract_multibypass140_frames.py \\
        --videos-root data/multibypass140 \\
        --output-root data

The script reads the native FPS from each video via OpenCV / ffprobe so no
FPS argument is required. Typical MultiBypass140 videos are 25 fps.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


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


def _get_video_info_cv2(video_path: Path) -> tuple[int, float]:
    """Return (total_frames, fps) using OpenCV."""
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total, fps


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
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n",
            "-ss", str(ss), "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2", str(dst),
        ]
        try:
            subprocess.run(cmd, check=True)
            n += 1
        except subprocess.CalledProcessError:
            print(f"  Warning: ffmpeg failed at frame {f} {video_path.name}", file=sys.stderr)
        f += fps
    return n


def _collect_videos(videos_root: Path) -> list[tuple[str, Path]]:
    """Collect (video_stem, path) for all BBP/SBP MP4s."""
    pairs: list[tuple[str, Path]] = []
    for sub in ("BernBypass70/videos", "StrasBypass70/videos"):
        vdir = videos_root / sub
        if not vdir.is_dir():
            print(f"  Warning: not found: {vdir}", file=sys.stderr)
            continue
        for mp4 in sorted(vdir.glob("*.mp4")):
            pairs.append((mp4.stem, mp4))
    return pairs


def main() -> int:
    p = argparse.ArgumentParser(
        description="MultiBypass140: extract 1 Hz JPEGs from BBP/SBP videos"
    )
    p.add_argument(
        "--videos-root",
        type=Path,
        required=True,
        help="Root of MultiBypass140 data (contains BernBypass70/ and StrasBypass70/)",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output root; writes multibypass140/frames/{stem}/frame_{f:06d}.jpg",
    )
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing JPEGs")
    p.add_argument(
        "--backend",
        choices=("auto", "cv2", "ffmpeg"),
        default="auto",
        help="Frame extraction backend (default: try cv2 then ffmpeg)",
    )
    p.add_argument("--max-videos", type=int, default=None, help="Process only first N videos (debug)")
    args = p.parse_args()

    videos_root = args.videos_root.resolve()
    if not videos_root.is_dir():
        print(f"Missing videos root: {videos_root}", file=sys.stderr)
        return 1

    use_cv2 = args.backend == "cv2"
    use_ffmpeg = args.backend == "ffmpeg"
    if args.backend == "auto":
        try:
            import cv2  # noqa: F401, PLC0415
            use_cv2 = True
        except ImportError:
            use_ffmpeg = True

    pairs = _collect_videos(videos_root)
    if args.max_videos is not None:
        pairs = pairs[: args.max_videos]

    if not pairs:
        print("No videos found. Check --videos-root path.", file=sys.stderr)
        return 1

    out_root = args.output_root.resolve()
    total_written = 0

    for stem, vpath in pairs:
        dest = out_root / "multibypass140" / "frames" / stem
        try:
            if use_cv2:
                total_frames, fps_f = _get_video_info_cv2(vpath)
            else:
                # Use ffprobe to get frame count / fps
                import json as _json
                cmd = [
                    "ffprobe", "-v", "quiet", "-print_format", "json",
                    "-show_streams", str(vpath),
                ]
                out = subprocess.check_output(cmd)
                streams = _json.loads(out).get("streams", [])
                vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
                fps_str = vstream.get("r_frame_rate", "25/1")
                num, den = fps_str.split("/")
                fps_f = float(num) / float(den)
                total_frames = int(vstream.get("nb_frames", 0))
                if total_frames == 0:
                    dur = float(vstream.get("duration", 0))
                    total_frames = int(dur * fps_f)
        except Exception as exc:
            print(f"  Skip {stem}: cannot read video info: {exc}", file=sys.stderr)
            continue

        fps = max(1, round(fps_f))
        print(f"  {stem}: {total_frames} frames @ {fps_f:.2f} fps → step={fps}")
        if use_cv2:
            n = _extract_with_cv2(vpath, dest, total_frames, fps, overwrite=args.overwrite)
        else:
            n = _extract_with_ffmpeg(vpath, dest, total_frames, fps, overwrite=args.overwrite)
        print(f"    wrote ~{n} frames → {dest.relative_to(out_root)}")
        total_written += n

    print(f"\nDone. Total frames written (approx): {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
