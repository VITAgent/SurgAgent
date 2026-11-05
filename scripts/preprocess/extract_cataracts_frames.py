#!/usr/bin/env python3
"""Extract 1 Hz JPEG frames from CATARACTS surgical videos.

Reads ``videos/micro/train{01-25}.mp4`` and ``videos/micro/test{01-25}.mp4``
from ``data/cataracts/videos.zip`` (or an extracted directory) and writes::

    {output_root}/cataracts/frames/train{01-25}/{frame_idx:06d}.jpg
    {output_root}/cataracts/frames/test{01-25}/{frame_idx:06d}.jpg

where ``frame_idx`` is the 0-based 1-fps index (0, 1, 2, ...).

Only the micro-camera view is extracted (used for CATARACTS 2017 tool detection).
The tray-view videos are not extracted here.

When ``--cataracts-dir`` points at an archive-backed dataset, the matching mp4 is
also materialized under ``{cataracts_dir}/videos/micro/`` before frame extraction,
so subsequent runs can reuse the extracted video file directly.

Requires **OpenCV** or **ffmpeg** on PATH.

Example::

    python scripts/preprocess/extract_cataracts_frames.py \\
        --cataracts-dir data/cataracts \\
        --output-root data

Or if videos are already extracted to a folder::

    python scripts/preprocess/extract_cataracts_frames.py \\
        --videos-dir /path/to/extracted/videos/micro \\
        --output-root data
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DEFAULT_FPS = 25  # typical CATARACTS video framerate


def _resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # noqa: PLC0415
        return get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "Need ffmpeg on PATH or: pip install imageio-ffmpeg"
        ) from exc


def _detect_fps_cv2(video_path: str) -> float:
    import cv2  # noqa: PLC0415
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else DEFAULT_FPS


def _detect_fps_ffprobe(video_path: str) -> float:
    import json as _json
    try:
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_streams", video_path]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        streams = _json.loads(out).get("streams", [])
        vs = next((s for s in streams if s.get("codec_type") == "video"), {})
        r_frame_rate = vs.get("r_frame_rate", "")
        if "/" in r_frame_rate:
            num, den = r_frame_rate.split("/")
            return float(num) / float(den) if float(den) > 0 else DEFAULT_FPS
    except Exception:
        pass
    return DEFAULT_FPS


def _extract_with_cv2(
    video_source,  # Path or bytes-like
    out_dir: Path,
    fps: float,
    *,
    overwrite: bool,
) -> int:
    import cv2  # noqa: PLC0415
    tmp_name: str | None = None
    if isinstance(video_source, (str, Path)):
        cap = cv2.VideoCapture(str(video_source))
    else:
        # bytes-like: write to temp file
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp.write(video_source.read() if hasattr(video_source, "read") else video_source)
        tmp.close()
        tmp_name = tmp.name
        cap = cv2.VideoCapture(tmp_name)

    if not cap.isOpened():
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)
        raise RuntimeError("OpenCV cannot open video")

    fps_step = int(round(fps))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    idx_1fps = 0
    f = 0
    while f < total_frames:
        dst = out_dir / f"{idx_1fps:06d}.jpg"
        if dst.exists() and not overwrite:
            f += fps_step
            idx_1fps += 1
            n += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        cv2.imwrite(str(dst), bgr)
        n += 1
        f += fps_step
        idx_1fps += 1
    cap.release()
    if tmp_name is not None:
        Path(tmp_name).unlink(missing_ok=True)
    return n


def _extract_with_ffmpeg(
    video_path: str,
    out_dir: Path,
    fps: float,
    *,
    overwrite: bool,
) -> int:
    ffmpeg = _resolve_ffmpeg()
    fps_step = int(round(fps))

    # Estimate total frames
    try:
        import json as _json
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_streams", video_path]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        streams = _json.loads(out).get("streams", [])
        vs = next((s for s in streams if s.get("codec_type") == "video"), {})
        total_frames = int(vs.get("nb_frames", 0))
        if total_frames == 0:
            dur = float(vs.get("duration", 0))
            total_frames = int(dur * fps)
    except Exception:
        total_frames = 999999

    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    idx_1fps = 0
    f = 0
    while f < total_frames:
        dst = out_dir / f"{idx_1fps:06d}.jpg"
        if dst.exists() and not overwrite:
            f += fps_step
            idx_1fps += 1
            n += 1
            continue
        ss = f / float(fps)
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n",
            "-ss", str(ss), "-i", video_path,
            "-frames:v", "1", "-q:v", "2", str(dst),
        ]
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
            if dst.exists():
                n += 1
            else:
                break
        except subprocess.CalledProcessError:
            break
        f += fps_step
        idx_1fps += 1
    return n


def _iter_micro_videos(cataracts_dir: Path | None, videos_dir: Path | None):
    """Yield (video_id, video_source) where video_source is a Path or bytes."""
    pattern = re.compile(r"^(train|test)(\d{2})$")

    if videos_dir is not None and videos_dir.is_dir():
        for mp4 in sorted(videos_dir.glob("*.mp4")):
            stem = mp4.stem
            m = pattern.match(stem)
            if m:
                yield stem, mp4
        return

    if cataracts_dir is None:
        raise ValueError("Either --cataracts-dir or --videos-dir must be provided")

    zip_path = cataracts_dir / "videos.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"videos.zip not found at {zip_path}")

    zf = zipfile.ZipFile(zip_path)
    for entry in sorted(zf.namelist()):
        if not entry.startswith("videos/micro/") or not entry.endswith(".mp4"):
            continue
        stem = Path(entry).stem  # e.g. "train01"
        m = pattern.match(stem)
        if not m:
            continue
        yield stem, (zf, entry)


def _materialize_zip_video(zf: zipfile.ZipFile, entry: str, cataracts_dir: Path) -> Path:
    """Extract one mp4 from ``videos.zip`` into ``{cataracts_dir}/videos/micro/``."""
    dest = cataracts_dir / entry
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return dest
    with zf.open(entry) as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return dest


def main() -> int:
    p = argparse.ArgumentParser(
        description="CATARACTS: extract 1 Hz JPEGs from micro-camera videos"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--cataracts-dir",
        type=Path,
        help="CATARACTS data directory containing videos.zip",
    )
    group.add_argument(
        "--videos-dir",
        type=Path,
        help="Directory containing train01.mp4 … test25.mp4 (already extracted)",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output root; writes cataracts/frames/{video_id}/{frame_idx:06d}.jpg",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--backend",
        choices=("auto", "cv2", "ffmpeg"),
        default="auto",
    )
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help=f"Override video FPS (default: auto-detect, fallback {DEFAULT_FPS})",
    )
    args = p.parse_args()

    cataracts_dir = args.cataracts_dir.resolve() if args.cataracts_dir else None
    videos_dir = args.videos_dir.resolve() if args.videos_dir else None
    out_root = args.output_root.resolve()

    if cataracts_dir is None and videos_dir is None:
        cataracts_dir = Path("data/cataracts").resolve()

    use_cv2 = args.backend == "cv2"
    use_ffmpeg = args.backend == "ffmpeg"
    if args.backend == "auto":
        try:
            import cv2  # noqa: F401, PLC0415
            use_cv2 = True
        except ImportError:
            use_ffmpeg = True

    try:
        video_iter = list(_iter_micro_videos(cataracts_dir, videos_dir))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.max_videos is not None:
        video_iter = video_iter[: args.max_videos]

    if not video_iter:
        print("No micro video files found.", file=sys.stderr)
        return 1

    total_written = 0
    for video_id, source in video_iter:
        dest = out_root / "cataracts" / "frames" / video_id
        print(f"  {video_id}: extracting at 1 Hz → {dest.relative_to(out_root)}")

        if isinstance(source, Path):
            # File on disk
            if use_cv2:
                fps = args.fps if args.fps > 0 else _detect_fps_cv2(str(source))
                n = _extract_with_cv2(source, dest, fps, overwrite=args.overwrite)
            else:
                fps = args.fps if args.fps > 0 else _detect_fps_ffprobe(str(source))
                n = _extract_with_ffmpeg(str(source), dest, fps, overwrite=args.overwrite)
        else:
            # (ZipFile, entry_name) — materialize under data/cataracts/videos/micro/
            zf, entry = source
            if cataracts_dir is None:
                fps = args.fps if args.fps > 0 else DEFAULT_FPS
                print(f"    reading from zip (using fps={fps}; pass --fps to override)")
                video_bytes = zf.read(entry)
                if use_cv2:
                    n = _extract_with_cv2(
                        io.BytesIO(video_bytes), dest, fps, overwrite=args.overwrite
                    )
                else:
                    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                    tmp.write(video_bytes)
                    tmp.close()
                    tmp_path = Path(tmp.name)
                    n = _extract_with_ffmpeg(str(tmp_path), dest, fps, overwrite=args.overwrite)
                    tmp_path.unlink(missing_ok=True)
            else:
                local_video = _materialize_zip_video(zf, entry, cataracts_dir)
                rel_video = local_video.relative_to(cataracts_dir)
                print(f"    cached video under {rel_video}")
                if use_cv2:
                    fps = args.fps if args.fps > 0 else _detect_fps_cv2(str(local_video))
                    n = _extract_with_cv2(local_video, dest, fps, overwrite=args.overwrite)
                else:
                    fps = args.fps if args.fps > 0 else _detect_fps_ffprobe(str(local_video))
                    n = _extract_with_ffmpeg(str(local_video), dest, fps, overwrite=args.overwrite)

        print(f"    wrote ~{n} frames")
        total_written += n

    print(f"\nDone. Total frames written (approx): {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
