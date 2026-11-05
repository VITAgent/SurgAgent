#!/usr/bin/env python3
"""Extract AutoLaparo Task3 images and segmentation masks from zip archives.

Task3 contains instrument segmentation annotations for laparoscopic hysterectomy.
The data is distributed as two zip archives::

    {task3_dir}/imgs.zip   → 1800 JPEG images
    {task3_dir}/masks.zip  → 1800 PNG segmentation masks

Naming convention: ``{clip_id:03d}{frame_num:03d}.{ext}``
  e.g. ``001025.jpg`` = clip 001, frame 25 (6 frames per clip at
  frame numbers 1, 25, 50, 75, 100, 125 sampled from 25 fps video).

This script unzips both archives in-place under the Task3 directory::

    {task3_dir}/imgs/001001.jpg … 300125.jpg
    {task3_dir}/masks/001001.png … 300125.png

Already-extracted files are skipped unless --overwrite is passed.

Example::

    python scripts/preprocess/extract_autolaparo_task3.py \\
        --data-root data
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def _extract_zip(zip_path: Path, out_dir: Path, *, overwrite: bool) -> int:
    """Extract all files from zip_path into out_dir. Returns count extracted."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Not found: {zip_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for entry in zf.namelist():
            if entry.endswith("/"):
                continue
            fname = Path(entry).name
            if not fname:
                continue
            dst = out_dir / fname
            if dst.exists() and not overwrite:
                n += 1
                continue
            data = zf.read(entry)
            dst.write_bytes(data)
            n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser(
        description="Extract AutoLaparo Task3 imgs.zip and masks.zip"
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Project data root containing autolaparo/AutoLaparo_Task3/",
    )
    p.add_argument("--overwrite", action="store_true", help="Re-extract existing files")
    args = p.parse_args()

    data_root = args.data_root.resolve()
    task3_dir = data_root / "autolaparo" / "AutoLaparo_Task3"

    if not task3_dir.is_dir():
        print(f"Task3 directory not found: {task3_dir}", file=sys.stderr)
        print(
            "  Make sure data/autolaparo is symlinked to the SurgICL autolaparo data.",
            file=sys.stderr,
        )
        return 1

    for archive_name, out_subdir in (("imgs.zip", "imgs"), ("masks.zip", "masks")):
        zip_path = task3_dir / archive_name
        out_dir = task3_dir / out_subdir

        already = sum(1 for _ in out_dir.glob("*")) if out_dir.exists() else 0
        if already > 0 and not args.overwrite:
            print(
                f"  {out_subdir}/: {already} files already present — skipping "
                f"(use --overwrite to re-extract)"
            )
            continue

        print(f"  Extracting {archive_name} → {out_subdir}/ ...")
        try:
            n = _extract_zip(zip_path, out_dir, overwrite=args.overwrite)
            print(f"    Wrote {n} files to {out_dir.relative_to(data_root)}")
        except FileNotFoundError as exc:
            print(f"  Error: {exc}", file=sys.stderr)
            return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
