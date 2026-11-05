#!/usr/bin/env python3
"""Extract 1 fps Cholec80 frames aligned with tool annotations."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 1 fps Cholec80 frames corresponding to tool annotations"
    )
    parser.add_argument(
        "--data-root",
        default="data/cholec80",
        help="Root directory of the Cholec80 dataset",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for extracted frames. "
            "Defaults to <data-root>/frames."
        ),
    )
    parser.add_argument(
        "--video-ids",
        nargs="*",
        type=int,
        default=None,
        help="Optional subset of video ids to extract, e.g. --video-ids 1 2 3",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract frames even if the output files already exist",
    )
    return parser.parse_args()


def load_tool_frame_indices(annotation_path: Path) -> list[int]:
    """Return the frame indices listed in a Cholec80 tool annotation file."""
    frame_indices: list[int] = []
    with annotation_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            frame_indices.append(int(row["Frame"]))
    return frame_indices


def resolve_ffmpeg() -> str:
    """Return a usable ffmpeg executable path."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        return ffmpeg

    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install system ffmpeg or install "
            "the Python fallback with: pip install imageio-ffmpeg"
        ) from exc

    return get_ffmpeg_exe()


def extract_video_frames(video_path: Path, temp_dir: Path, overwrite: bool) -> None:
    """Extract one frame per second from ``video_path`` into ``temp_dir``."""
    ffmpeg = resolve_ffmpeg()
    temp_dir.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-i",
        str(video_path),
        "-vf",
        "fps=1",
        str(temp_dir / "frame_%06d.jpg"),
    ]
    subprocess.run(command, check=True)


def rename_frames_to_annotation_indices(
    temp_dir: Path,
    output_dir: Path,
    frame_indices: list[int],
    overwrite: bool,
) -> int:
    """Rename sequential 1 fps frames to the original annotation frame indices."""
    extracted = sorted(temp_dir.glob("frame_*.jpg"))
    if len(extracted) != len(frame_indices):
        raise ValueError(
            "Number of extracted 1 fps frames does not match annotation rows: "
            f"{len(extracted)} != {len(frame_indices)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for src, frame_index in zip(extracted, frame_indices, strict=True):
        dst = output_dir / f"frame_{frame_index:06d}.jpg"
        if dst.exists():
            if overwrite:
                dst.unlink()
            else:
                continue
        src.rename(dst)

    return len(frame_indices)


def iter_video_ids(data_root: Path, selected: list[int] | None) -> list[int]:
    if selected:
        return sorted(selected)
    return sorted(
        int(path.stem.replace("video", "").replace("-tool", ""))
        for path in (data_root / "tool_annotations").glob("video*-tool.txt")
    )


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_root = Path(args.output_dir) if args.output_dir else data_root / "frames"
    output_root.mkdir(parents=True, exist_ok=True)

    for video_id in iter_video_ids(data_root, args.video_ids):
        video_name = f"video{video_id:02d}"
        video_path = data_root / "videos" / f"{video_name}.mp4"
        annotation_path = data_root / "tool_annotations" / f"{video_name}-tool.txt"

        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not annotation_path.exists():
            raise FileNotFoundError(f"Tool annotation file not found: {annotation_path}")

        frame_indices = load_tool_frame_indices(annotation_path)

        output_dir = output_root / video_name
        # Keep the staging directory on the same filesystem as the final frames.
        with tempfile.TemporaryDirectory(
            prefix=f"{video_name}_fps1_",
            dir=str(output_root),
        ) as tmp:
            temp_dir = Path(tmp)
            extract_video_frames(video_path, temp_dir, overwrite=True)
            n_frames = rename_frames_to_annotation_indices(
                temp_dir=temp_dir,
                output_dir=output_dir,
                frame_indices=frame_indices,
                overwrite=args.overwrite,
            )

        print(f"{video_name}: wrote {n_frames} frames to {output_dir}")


if __name__ == "__main__":
    main()