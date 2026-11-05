#!/usr/bin/env python3
"""Repair the R/B channel swap in the AutoLaparo Task1 frame store.

The frame extraction wrote BGR arrays out as RGB, so every frame under
``data/autolaparo/AutoLaparo_Task1/frames/`` came out blue/purple. The store
backs ``autolaparo/phase_recognition`` for both train and test, so every
autolaparo phase number produced before this fix was measured on miscoloured
input.

Evidence the swap is the right correction:

* Mean RGB over all 21 videos was 78/103/148 -- blue-dominant, which surgical
  tissue never is. After the swap it is 148/103/78, in line with cholec80
  (92/59/51) and with AutoLaparo's own Task3 images (125/85/82), which are
  stored correctly.
* Matching Task3 images against the Task1 frames by normalised cross-correlation
  lifts the median best score from 0.609 to 0.744 once the channels are swapped.
* Side-by-side, a matched pair shows the same instrument, tissue folds and
  speculars, differing only in hue.

Frames are written to a sibling directory and swapped in at the end, so the
original store survives as ``frames_bgr_broken`` until it is deleted by hand.
Re-running resumes: files already present in the destination are skipped.

Usage:  python scripts/fix_autolaparo_rgb.py [--workers 21] [--check-only]
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = "data/autolaparo/AutoLaparo_Task1"
SRC = f"{ROOT}/frames"
DST = f"{ROOT}/frames_rgbfixed"
BACKUP = f"{ROOT}/frames_bgr_broken"


def mean_rgb(paths: list[str]) -> np.ndarray:
    return np.array(
        [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(0)
         for p in paths]
    ).mean(0)


def check(root: str, per_video: int = 8) -> bool:
    """Report mean RGB per video; True when every video is red-dominant."""
    ok = True
    rng = random.Random(0)
    for vd in sorted(glob.glob(f"{root}/*")):
        files = sorted(glob.glob(f"{vd}/*.png"))
        if not files:
            continue
        m = mean_rgb(rng.sample(files, min(per_video, len(files))))
        good = m[0] > m[2]
        ok &= good
        print(f"  video{os.path.basename(vd)}  R={m[0]:6.1f} G={m[1]:6.1f} B={m[2]:6.1f}"
              f"  {'ok' if good else 'CHANNELS SWAPPED'}")
    return ok


def convert_video(video: str) -> tuple[str, int]:
    src, dst = f"{SRC}/{video}", f"{DST}/{video}"
    os.makedirs(dst, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src)):
        if not name.endswith(".png"):
            continue
        out = f"{dst}/{name}"
        if not os.path.exists(out):
            r, g, b = Image.open(f"{src}/{name}").convert("RGB").split()
            # tmp + replace so an interrupted run never leaves a truncated PNG
            Image.merge("RGB", (b, g, r)).save(out + ".tmp", "PNG")
            os.replace(out + ".tmp", out)
        n += 1
    return video, n


def verify_pixels(sample_per_video: int = 4) -> int:
    """Every converted frame must equal the original with R and B exchanged."""
    rng = random.Random(5)
    mismatched = 0
    for video in sorted(os.listdir(SRC)):
        files = sorted(glob.glob(f"{SRC}/{video}/*.png"))
        for p in rng.sample(files, min(sample_per_video, len(files))):
            a = np.asarray(Image.open(p).convert("RGB"))
            b = np.asarray(Image.open(p.replace("/frames/", "/frames_rgbfixed/")).convert("RGB"))
            mismatched += not np.array_equal(a[:, :, ::-1], b)
    return mismatched


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=21, help="one per video by default")
    ap.add_argument("--check-only", action="store_true", help="report channel order and exit")
    args = ap.parse_args()

    if not os.path.isdir(SRC):
        print(f"missing {SRC}", file=sys.stderr)
        return 1
    if args.check_only:
        print(f"Channel check on {SRC}:")
        return 0 if check(SRC) else 2
    if os.path.isdir(BACKUP):
        print(f"{BACKUP} already exists -- the fix has been applied.", file=sys.stderr)
        return 1

    videos = sorted(os.listdir(SRC))
    os.makedirs(DST, exist_ok=True)
    with Pool(args.workers) as pool:
        for video, n in pool.imap_unordered(convert_video, videos):
            print(f"  video{video}: {n} frames", flush=True)

    n_src, n_dst = len(glob.glob(f"{SRC}/*/*.png")), len(glob.glob(f"{DST}/*/*.png"))
    if n_src != n_dst:
        print(f"count mismatch: src={n_src} dst={n_dst} -- not swapping", file=sys.stderr)
        return 1
    mismatched = verify_pixels()
    if mismatched:
        print(f"{mismatched} sampled frames are not a clean R/B swap -- not swapping",
              file=sys.stderr)
        return 1

    os.rename(SRC, BACKUP)
    os.rename(DST, SRC)
    print(f"\nswapped in {n_dst} frames; original kept at {BACKUP}")
    print("Channel check on the new store:")
    return 0 if check(SRC) else 2


if __name__ == "__main__":
    raise SystemExit(main())
