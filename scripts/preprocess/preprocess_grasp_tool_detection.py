#!/usr/bin/env python3
"""Build tool_detection JSONL for GraSP (robot-assisted radical prostatectomy).

Reads short-term COCO-style annotations that contain per-frame instrument
instance annotations::

    {data_root}/grasp/GraSP/GraSP_1fps/annotations/grasp_short-term_train.json
    {data_root}/grasp/GraSP/GraSP_1fps/annotations/grasp_short-term_test.json

Short-term frames are annotated at ~35 s intervals (every 35 keyframes at 1 fps).

JSON structure relevant to tool detection::

    {
      "categories": [
        {"id": 1, "name": "Bipolar Forceps", "supercategory": "Instrument"},
        ...  # 7 instrument categories (IDs 1–7)
      ],
      "images":      [{"id": N, "file_name": "CASE002/00001.jpg", ...}],
      "annotations": [{"image_id": N, "category_id": K, ...}]
    }

For each image: collect all unique ``category_id`` values from its annotations
and map them to normalised instrument names.  The answer is a sorted list
(empty list if no instrument annotations exist for the frame).

Frames are already extracted at 1 fps under::

    {data_root}/grasp/GraSP/GraSP_1fps/frames/{file_name}

Short-term frames (at 35 s intervals) are a subset of the 1-fps frame files.

Split: official GraSP train/test (training cases 1–21, test cases 41–53).

Writes::

    {output_root}/grasp/labels/tool_detection.txt
    {output_root}/grasp/templates/tool_detection.txt
    {output_root}/grasp/train/tool_detection.jsonl
    {output_root}/grasp/test/tool_detection.jsonl
    {output_root}/grasp/test/tool_detection_debug.jsonl   (--debug only)

Example::

    python scripts/preprocess/preprocess_grasp_tool_detection.py \\
        --data-root data \\
        --output-root data \\
        --debug
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "tool_detection"
DATASET_META = "grasp"
DATASET_FOLDER = "grasp"
TASK_LEVEL = "L1"
SURGERY_TYPE = "robot-assisted radical prostatectomy"
FRAMES_SUBDIR = "GraSP/GraSP_1fps/frames"
ANN_SUBDIR = "GraSP/GraSP_1fps/annotations"

# GraSP instrument category IDs → canonical normalised names.
# Used only as aliases/fallbacks; the annotation JSON remains the source of truth.
CATEGORY_ID_TO_NAME: dict[int, str] = {
    1: "bipolar forceps",
    2: "prograsp forceps",
    3: "large needle driver",
    4: "monopolar curved scissors",
    5: "suction instrument",
    6: "clip applier",
    7: "laparoscopic grasper",
}

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "Identify every distinct surgical instrument type visible in this frame. "
    "Multiple visible instances may belong to the same type, but list each visible type only once. "
    "Choose labels only from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written. "
    "If no instrument is visible, the answer should contain no labels."
)


def _normalize_category_name(name: str) -> str:
    """Normalize annotation category names while keeping official semantics."""
    normalized = re.sub(r"\s+", " ", name.strip().replace("_", " ").lower()).strip()
    for fallback in CATEGORY_ID_TO_NAME.values():
        if normalized == fallback:
            return fallback
    return normalized


def _load_short_term_split(
    json_path: Path,
) -> tuple[dict[int, dict], dict[int, list[str]], list[str]]:
    """Return image metadata, per-image instrument names, and split label order."""
    data = json.loads(json_path.read_text(encoding="utf-8"))

    categories = sorted(
        (cat for cat in data.get("categories", []) if "id" in cat and "name" in cat),
        key=lambda cat: int(cat["id"]),
    )
    cat_map: dict[int, str] = {}
    label_lines: list[str] = []
    for cat in categories:
        cat_id = int(cat["id"])
        name = _normalize_category_name(str(cat["name"]))
        canonical = CATEGORY_ID_TO_NAME.get(cat_id, name)
        cat_map[cat_id] = canonical if name == canonical else name
        label_lines.append(cat_map[cat_id])

    images = {img["id"]: img for img in data.get("images", [])}

    # Group instrument names by image_id
    img_to_names: dict[int, set[str]] = {img_id: set() for img_id in images}
    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        cat_id = ann.get("category_id")
        if img_id not in img_to_names or cat_id is None:
            continue
        name = cat_map.get(int(cat_id))
        if name:
            img_to_names[img_id].add(name)

    return images, {k: sorted(v) for k, v in img_to_names.items()}, label_lines


def main() -> int:
    parser = argparse.ArgumentParser(description="GraSP → tool_detection JSONL")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the JPEG path does not exist",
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
    ann_dir = data_root / DATASET_FOLDER / ANN_SUBDIR

    if not ann_dir.is_dir():
        print(f"Missing annotation dir: {ann_dir}", file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    split_files = {
        "train": ann_dir / "grasp_short-term_train.json",
        "test":  ann_dir / "grasp_short-term_test.json",
    }
    label_lines: list[str] = []

    for json_path in split_files.values():
        if not json_path.is_file():
            continue
        _, _, discovered_labels = _load_short_term_split(json_path)
        for label in discovered_labels:
            if label not in label_lines:
                label_lines.append(label)
    if not label_lines:
        label_lines = [CATEGORY_ID_TO_NAME[i] for i in range(1, 8)]

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(label_lines) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    for split_name, json_path in split_files.items():
        if not json_path.is_file():
            print(f"  Missing: {json_path.name}", file=sys.stderr)
            continue

        images, img_to_names, _ = _load_short_term_split(json_path)
        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        n_written = n_skipped = 0
        debug_seen: set[int] = set()  # keyed by answer-list length
        debug_picks: list[dict] = []

        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for img_id, img_info in sorted(images.items(), key=lambda x: x[0]):
                file_name = img_info["file_name"]        # e.g. "CASE002/00001.jpg"
                video_name = img_info.get("video_name", file_name.split("/")[0])
                frame_num = img_info.get("frame_num", 0)

                rel = f"{DATASET_FOLDER}/{FRAMES_SUBDIR}/{file_name}"
                if args.require_frames and not (out_root / rel).is_file():
                    n_skipped += 1
                    continue

                answer = list(img_to_names.get(img_id, []))

                ts = float(frame_num)
                rec_id = (
                    f"{DATASET_META}-{TASK}-{split_name}"
                    f"-{video_name}-{frame_num:06d}"
                )
                rec = {
                    "id": rec_id,
                    "answer": answer,
                    "media": [
                        {
                            "kind": "image",
                            "role": "primary",
                            "path": rel,
                            "mime_type": "image/jpeg",
                            "frame_index": frame_num,
                            "timestamp_sec": round(ts, 3),
                        }
                    ],
                    "metadata": {
                        "dataset": DATASET_META,
                        "task": TASK,
                        "task_level": TASK_LEVEL,
                        "split": split_name,
                        "video_id": video_name,
                        "frame_id": frame_num,
                        "surgery_type": SURGERY_TYPE,
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1

                if (
                    args.debug
                    and split_name == "test"
                    and len(answer) not in debug_seen
                    and len(debug_picks) < 10
                ):
                    debug_seen.add(len(answer))
                    debug_picks.append(rec)

                if args.max_rows is not None and n_written >= args.max_rows:
                    break

        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: "
            f"{n_written} rows (skipped {n_skipped})"
        )

        if args.debug and split_name == "test" and debug_picks:
            dbg = ds_dir / split_name / f"{TASK}_debug.jsonl"
            dbg.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in debug_picks) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {dbg.relative_to(out_root)}: {len(debug_picks)} records (debug)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
