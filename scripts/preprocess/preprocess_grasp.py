#!/usr/bin/env python3
"""Build unified JSONL for GraSP phase recognition (robot-assisted prostatectomy).

Reads COCO-style JSON annotations::

    {data_root}/grasp/GraSP/GraSP_1fps/annotations/
        grasp_long-term_train.json
        grasp_long-term_test.json

JSON structure::

    {
      "phases_categories": [{"id": 0, "name": "Idle", "description": "..."}],
      "images": [{"id": 1, "file_name": "CASE001/00001.jpg",
                  "video_name": "CASE001", "frame_num": 1}],
      "annotations": [{"id": 1, "image_id": 1, "phases": 0, "steps": 0}]
    }

Frames are pre-extracted at 1 fps under::

    {data_root}/grasp/GraSP/GraSP_1fps/frames/{file_name}

Writes::

    {output_root}/grasp/labels/phase_recognition.txt
    {output_root}/grasp/templates/phase_recognition.txt
    {output_root}/grasp/train/phase_recognition.jsonl
    {output_root}/grasp/test/phase_recognition.jsonl

Media paths (relative to output-root)::

    grasp/GraSP/GraSP_1fps/frames/{file_name}

Example::

    python scripts/preprocess/preprocess_grasp.py \\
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

TASK = "phase_recognition"
DATASET_META = "grasp"
DATASET_FOLDER = "grasp"
TASK_LEVEL = "L2"
SURGERY_TYPE = "robot-assisted radical prostatectomy"
FRAMES_SUBDIR = "GraSP/GraSP_1fps/frames"
ANN_SUBDIR = "GraSP/GraSP_1fps/annotations"

# Phase id → normalised answer text (from phases_categories descriptions)
PHASE_ID_TO_TEXT: dict[int, str] = {
    0: "idle",
    1: "left pelvic isolated lymphadenectomy",
    2: "right pelvic isolated lymphadenectomy",
    3: "developing the space of retzius",
    4: "ligation of the deep dorsal venous complex",
    5: "bladder neck identification and transection",
    6: "seminal vesicle dissection",
    7: "development of the plane between the prostate and rectum",
    8: "prostatic pedicle control",
    9: "severing of the prostate from the urethra",
    10: "bladder neck reconstruction",
}

LABEL_LINES = [PHASE_ID_TO_TEXT[i] for i in range(11)]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)


def _load_json_split(json_path: Path) -> tuple[dict[int, dict], dict[int, int]]:
    """Return (image_id_to_info, image_id_to_phase_id)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in data.get("images", [])}
    phase_map = {ann["image_id"]: ann["phases"] for ann in data.get("annotations", [])}
    return images, phase_map


def main() -> int:
    parser = argparse.ArgumentParser(description="GraSP → phase_recognition JSONL")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the JPEG path does not exist",
    )
    parser.add_argument("--debug", action="store_true")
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

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    split_files = {
        "train": ann_dir / "grasp_long-term_train.json",
        "test": ann_dir / "grasp_long-term_test.json",
    }

    for split_name, json_path in split_files.items():
        if not json_path.is_file():
            print(f"  Missing: {json_path.name}", file=sys.stderr)
            continue

        images, phase_map = _load_json_split(json_path)
        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        n_written = n_skipped = 0
        debug_seen: set[str] = set()
        debug_picks: list[dict] = []

        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for img_id, img_info in sorted(images.items(), key=lambda x: x[0]):
                phase_id = phase_map.get(img_id)
                if phase_id is None:
                    continue
                answer = PHASE_ID_TO_TEXT.get(int(phase_id), f"phase_{phase_id}")
                file_name = img_info["file_name"]  # e.g. "CASE001/00001.jpg"
                video_name = img_info.get("video_name", file_name.split("/")[0])
                frame_num = img_info.get("frame_num", 0)

                rel = f"{DATASET_FOLDER}/{FRAMES_SUBDIR}/{file_name}"
                if args.require_frames and not (out_root / rel).is_file():
                    n_skipped += 1
                    continue

                # frame_num is 1fps frame index; timestamp = frame_num seconds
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
                    and answer not in debug_seen
                    and len(debug_picks) < 11
                ):
                    debug_seen.add(answer)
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
