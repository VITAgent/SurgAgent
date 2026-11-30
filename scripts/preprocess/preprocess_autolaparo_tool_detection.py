#!/usr/bin/env python3
"""Build tool_detection JSONL for AutoLaparo Task3 (laparoscopic hysterectomy).

Reads segmentation masks from AutoLaparo Task3::

    {data_root}/autolaparo/AutoLaparo_Task3/masks/{clip_id:03d}{frame_num:03d}.png

Each mask is a grayscale-encoded RGB PNG where pixel values encode instrument
identity (same value in all 3 channels):

    0   → background
    20  → grasping_forceps (manipulator)
    40  → grasping_forceps (shaft)
    60  → ligasure (manipulator)
    80  → ligasure (shaft)
    100 → dissecting_grasping_forceps (manipulator)
    120 → dissecting_grasping_forceps (shaft)
    140 → electric_hook (manipulator)
    160 → electric_hook (shaft)
    180 → uterus (anatomy, not a tool)

An instrument is considered **present** if any pixel in its value range
(manipulator or shaft) appears in the mask.

Frame naming: ``{clip_id:03d}{frame_num:03d}.jpg/png``
  6 frames per clip at frame_num ∈ {1, 25, 50, 75, 100, 125} (~1 fps from 25 fps video).

Split rule (Task3 official):
  * clips 001–170 → train
  * clips 171–227 → train (val merged)
  * clips 228–300 → test

Prerequisite: run extract_autolaparo_task3.py first to unzip imgs.zip and masks.zip.

Writes::

    {output_root}/autolaparo/labels/tool_detection.txt
    {output_root}/autolaparo/templates/tool_detection.txt
    {output_root}/autolaparo/train/tool_detection.jsonl
    {output_root}/autolaparo/test/tool_detection.jsonl
    {output_root}/autolaparo/test/tool_detection_debug.jsonl   (--debug only)

Example::

    python scripts/preprocess/preprocess_autolaparo_tool_detection.py \\
        --data-root data \\
        --output-root data \\
        --debug
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "tool_detection"
DATASET_META = "autolaparo"
DATASET_FOLDER = "autolaparo"
TASK_LEVEL = "L1"
SURGERY_TYPE = "laparoscopic hysterectomy"
TASK3_SUBDIR = "AutoLaparo_Task3"

# Pixel value groups → instrument name
# Both manipulator and shaft pixels indicate the instrument is present.
PIXEL_TO_INSTRUMENT: dict[int, str] = {
    20: "grasping forceps",
    40: "grasping forceps",
    60: "ligasure",
    80: "ligasure",
    100: "dissecting grasping forceps",
    120: "dissecting grasping forceps",
    140: "electric hook",
    160: "electric hook",
}

LABEL_LINES = sorted(set(PIXEL_TO_INSTRUMENT.values()))

# 6 frames sampled per clip at ~1 fps (from 25 fps video)
CLIP_FRAME_NUMS = [1, 25, 50, 75, 100, 125]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "Identify every distinct surgical instrument type visible in this frame. "
    "Multiple visible instances may belong to the same type, but list each visible type only once. "
    "Choose labels only from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written. "
    "If no instrument is visible, the answer should contain no labels."
)


def _assign_split(clip_id: int) -> str:
    if 228 <= clip_id <= 300:
        return "test"
    return "train"  # 001-170 (train) + 171-227 (val → train)


def _instruments_from_mask(mask_path: Path) -> list[str]:
    """Return sorted list of instrument names present in the segmentation mask."""
    try:
        from PIL import Image  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        mask = np.array(Image.open(mask_path).convert("L"))
    except ImportError:
        try:
            import cv2  # noqa: PLC0415
            import numpy as np  # noqa: PLC0415
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return []
        except ImportError:
            raise ImportError(
                "Requires either Pillow or OpenCV: "
                "pip install Pillow  OR  pip install opencv-python-headless"
            )
    import numpy as np  # noqa: PLC0415 (re-import for type narrowing)
    unique_vals = set(np.unique(mask).tolist())
    present: set[str] = set()
    for val in unique_vals:
        name = PIXEL_TO_INSTRUMENT.get(int(val))
        if name:
            present.add(name)
    return sorted(present)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AutoLaparo Task3 → tool_detection JSONL (mask-based)"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a record if the JPEG image path does not exist",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write tool_detection_debug.jsonl for the test split",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    task3_dir = data_root / DATASET_FOLDER / TASK3_SUBDIR
    masks_dir = task3_dir / "masks"

    if not masks_dir.is_dir():
        print(
            f"Missing masks directory: {masks_dir}\n"
            "  Run extract_autolaparo_task3.py first to unzip masks.zip.",
            file=sys.stderr,
        )
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    records: dict[str, list[dict]] = {"train": [], "test": []}
    n_missing_mask = 0
    n_missing_frame = 0

    for clip_id in range(1, 301):
        split = _assign_split(clip_id)
        for frame_num in CLIP_FRAME_NUMS:
            stem = f"{clip_id:03d}{frame_num:03d}"
            mask_path = masks_dir / f"{stem}.png"

            if not mask_path.is_file():
                n_missing_mask += 1
                continue

            rel_img = (
                f"{DATASET_FOLDER}/{TASK3_SUBDIR}/imgs/{stem}.jpg"
            )
            if args.require_frames and not (out_root / rel_img).is_file():
                n_missing_frame += 1
                continue

            try:
                answer = _instruments_from_mask(mask_path)
            except ImportError as exc:
                print(str(exc), file=sys.stderr)
                return 1

            # timestamp: frame_num is the original 25fps frame index → ts in seconds
            ts = float(frame_num) / 25.0
            rec_id = (
                f"{DATASET_META}-{TASK}-{split}"
                f"-clip{clip_id:03d}-{frame_num:06d}"
            )
            rec = {
                "id": rec_id,
                "answer": answer,
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel_img,
                        "mime_type": "image/jpeg",
                        "frame_index": frame_num,
                        "timestamp_sec": round(ts, 3),
                    }
                ],
                "metadata": {
                    "dataset": DATASET_META,
                    "task": TASK,
                    "task_level": TASK_LEVEL,
                    "split": split,
                    "video_id": f"clip{clip_id:03d}",
                    "frame_id": frame_num,
                    "surgery_type": SURGERY_TYPE,
                },
            }
            records[split].append(rec)

    for split_name, recs in records.items():
        if args.max_rows is not None:
            recs = recs[: args.max_rows]

        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for r in recs:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: {len(recs)} rows "
            f"(missing_mask: {n_missing_mask}, missing_frame: {n_missing_frame})"
        )

        if args.debug and split_name == "test" and recs:
            seen_sizes: set[int] = set()
            picks = []
            for r in recs:
                n = len(r["answer"])
                if n not in seen_sizes and len(picks) < 10:
                    seen_sizes.add(n)
                    picks.append(r)
            dbg = ds_dir / split_name / f"{TASK}_debug.jsonl"
            dbg.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in picks) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {dbg.relative_to(out_root)}: {len(picks)} records (debug)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
