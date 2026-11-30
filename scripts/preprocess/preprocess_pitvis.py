#!/usr/bin/env python3
"""Build unified JSONL for PitVis step recognition (pituitary surgery).

Reads per-video CSV annotation files::

    {data_root}/pitvis/annotations_{01-25}.csv

CSV format (no header in some versions; columns below are positional)::

    int_video, int_time, int_step, int_instrument1, int_instrument2

- ``int_time``:  frame number (starting from 0 or 1; we normalise to 0-based)
- ``int_step``:  step ID (-1 = out of patient / not annotated; 1–14 = steps)
- FPS: 24 fps constant (see video_encoder_details.txt)

Sampling: 1 Hz → sample every 24 frames (int_time % 24 == 0).
Frames are produced by extract_pitvis_frames.py::

    {data_root}/pitvis/frames/video_{id:02d}/frame_{f:06d}.jpg

Split rule (official public recommendation; exported as train/test):
  * train videos: 02, 03, 04, 05, 06, 07, 08, 09, 10, 11,
                  13, 14, 15, 16, 17, 18, 19, 20, 22, 23
  * validation videos: 01, 12, 21, 24, 25 → test

The original challenge also used a separate blind test set. Since only the
25 public videos are available here, we export the suggested public validation
split as ``test``.

Note: PitVis uses "surgical steps" not "phases", but we use the
``phase_recognition`` task key for consistency. The prompt template is
adjusted to say "surgical step".

Writes::

    {output_root}/pitvis/labels/phase_recognition.txt
    {output_root}/pitvis/templates/phase_recognition.txt
    {output_root}/pitvis/train/phase_recognition.jsonl
    {output_root}/pitvis/test/phase_recognition.jsonl

Example::

    python scripts/preprocess/preprocess_pitvis.py \\
        --data-root data \\
        --output-root data \\
        --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "phase_recognition"
DATASET_META = "pitvis"
DATASET_FOLDER = "pitvis"
TASK_LEVEL = "L2"
SURGERY_TYPE = "endoscopic pituitary surgery"
FPS = 24  # constant framerate per video_encoder_details.txt

# Step ID (1-indexed in source) → normalised answer text
STEP_ID_TO_TEXT: dict[int, str] = {
    1: "nasal corridor creation",
    2: "anterior sphenoidotomy",
    3: "septum displacement",
    4: "sphenoid sinus clearance",
    5: "sellotomy",
    6: "durotomy",
    7: "tumour excision",
    8: "haemostasis",
    9: "synthetic graft placement",
    10: "fat graft placement",
    11: "gasket seal construct",
    12: "dural sealant",
    13: "nasal packing",
    14: "debris clearance",
}

LABEL_LINES = [STEP_ID_TO_TEXT[i] for i in range(1, 15)]

# Template says "surgical step" rather than "surgical phase"
GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical step shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)

TEST_IDS = [1, 12, 21, 24, 25]
TEST_ID_SET = set(TEST_IDS)
TRAIN_IDS = [vid_id for vid_id in range(1, 26) if vid_id not in TEST_ID_SET]


def _assign_split(vid_id: int) -> str:
    return "test" if vid_id in TEST_ID_SET else "train"


def main() -> int:
    parser = argparse.ArgumentParser(description="PitVis → phase_recognition JSONL (step labels)")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the JPEG path does not exist",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--align-frames-to-seconds",
        action="store_true",
        help=(
            "Attach each annotation (one row per second of video) to the frame of "
            "that second (frame = 24 x second). Without this flag the record uses "
            "frame index = second, which reproduces the paper's SurgKnowBench files "
            "exactly but shows the frame at second/24 (docs/known_issues.md). Ids, "
            "labels and the 1-in-24-seconds sampling are identical either way."
        ),
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    ann_dir = data_root / DATASET_FOLDER

    if not ann_dir.is_dir():
        print(f"Missing pitvis dir: {ann_dir}", file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    records: dict[str, list[dict]] = {"train": [], "test": []}
    split_stats: dict[str, dict[str, int]] = {
        split: {
            "unlabeled_or_invalid": 0,
            "dropped_non_1hz": 0,
            "missing_frame": 0,
            "malformed": 0,
        }
        for split in records
    }

    all_vid_ids = TRAIN_IDS + TEST_IDS
    for vid_id in all_vid_ids:
        ann_file = ann_dir / f"annotations_{vid_id:02d}.csv"
        if not ann_file.is_file():
            print(f"  Missing: {ann_file.name}", file=sys.stderr)
            continue

        split = _assign_split(vid_id)
        stats = split_stats[split]

        # Read all rows first so we can detect 0/1-based int_time offset.
        with ann_file.open(encoding="utf-8") as f:
            raw_rows = list(csv.reader(f))

        valid_times = [int(r[1]) for r in raw_rows if r and len(r) >= 3 and r[1].strip().lstrip("-").isdigit()]
        time_offset = min(valid_times) if valid_times else 0

        for row in raw_rows:
                if not row or len(row) < 3:
                    stats["malformed"] += 1
                    continue
                try:
                    int_time = int(row[1]) - time_offset
                    int_step = int(row[2])
                except ValueError:
                    stats["malformed"] += 1
                    continue

                # Skip unannotated frames
                if int_step < 0:
                    stats["unlabeled_or_invalid"] += 1
                    continue

                # Sample at 1 Hz: only frames where int_time % FPS == 0
                if int_time % FPS != 0:
                    stats["dropped_non_1hz"] += 1
                    continue

                answer = STEP_ID_TO_TEXT.get(int_step)
                if answer is None:
                    stats["unlabeled_or_invalid"] += 1
                    continue

                # frame_index = normalised int_time (0-based actual frame number)
                # Paper files: frame index = int_time (the annotation's second),
                # i.e. the image shown is at second int_time / FPS.
                frame_idx = int_time * FPS if args.align_frames_to_seconds else int_time
                rel = f"{DATASET_FOLDER}/frames/video_{vid_id:02d}/frame_{frame_idx:06d}.jpg"
                if args.require_frames and not (out_root / rel).is_file():
                    stats["missing_frame"] += 1
                    continue

                ts = float(frame_idx) / float(FPS)
                rec_id = (
                    f"{DATASET_META}-{TASK}-{split}"
                    f"-video{vid_id:02d}-{int_time:06d}"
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
                            "frame_index": frame_idx,
                            "timestamp_sec": round(ts, 3),
                        }
                    ],
                    "metadata": {
                        "dataset": DATASET_META,
                        "task": TASK,
                        "task_level": TASK_LEVEL,
                        "split": split,
                        "video_id": f"video_{vid_id:02d}",
                        "frame_id": frame_idx,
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
            "("
            f"unlabeled_or_invalid: {split_stats[split_name]['unlabeled_or_invalid']}, "
            f"dropped_non_1hz: {split_stats[split_name]['dropped_non_1hz']}, "
            f"missing_frame: {split_stats[split_name]['missing_frame']}, "
            f"malformed: {split_stats[split_name]['malformed']}"
            ")"
        )

        if args.debug and split_name == "test" and recs:
            seen: set[str] = set()
            picks = []
            for r in recs:
                ans = r["answer"]
                if ans not in seen and len(picks) < 14:
                    seen.add(ans)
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
