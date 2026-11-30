#!/usr/bin/env python3
"""Build tool_detection JSONL for PitVis (endoscopic pituitary surgery).

Reads per-video CSV annotation files::

    {data_root}/pitvis/annotations_{01-25}.csv

CSV format (positional columns)::

    int_video, int_time, int_step, int_instrument1, int_instrument2

Instrument IDs from ``map_instruments.csv``::

    -1 = out_of_patient (skip frame)
    -2 = no_secondary_instrument
     0 = no_visible_instrument / occluded_image_inside_patient
     1–18 = named instruments

Answer: sorted list of unique instrument names present in the frame.
Empty list when int_instrument1 == 0 (no visible tool).
Frames where int_instrument1 == -1 are skipped entirely.

Sampling: 1 Hz → every 24 frames (int_time % 24 == 0).
Frames are produced by extract_pitvis_frames.py::

    {data_root}/pitvis/frames/video_{id:02d}/frame_{f:06d}.jpg

Split rule (official public recommendation):
  * train: videos 02–11, 13–20, 22–23
  * test:  videos 01, 12, 21, 24, 25

Writes::

    {output_root}/pitvis/labels/tool_detection.txt
    {output_root}/pitvis/templates/tool_detection.txt
    {output_root}/pitvis/train/tool_detection.jsonl
    {output_root}/pitvis/test/tool_detection.jsonl
    {output_root}/pitvis/test/tool_detection_debug.jsonl   (--debug only)

Example::

    python scripts/preprocess/preprocess_pitvis_tool_detection.py \\
        --data-root data \\
        --output-root data \\
        --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "tool_detection"
DATASET_META = "pitvis"
DATASET_FOLDER = "pitvis"
TASK_LEVEL = "L1"
SURGERY_TYPE = "endoscopic pituitary surgery"
FPS = 24  # constant framerate per video_encoder_details.txt

# Instrument ID (1-indexed) → canonical normalised name.
# The official map_instruments.csv remains the primary source; this table is a
# fallback for environments where only the annotation CSVs are available.
FALLBACK_INSTRUMENT_ID_TO_NAME: dict[int, str] = {
    1: "bipolar forceps",
    2: "cottle",
    3: "cup forceps",
    4: "dural scissors",
    5: "freer elevator",
    6: "haemostatic foam",
    7: "irrigation syringe",
    8: "kerrisons",
    9: "micro doppler",
    10: "nasal cutting forceps",
    11: "pituitary rongeurs",
    12: "retractable knife",
    13: "ring curette",
    14: "spatula dissector",
    15: "stealth pointer",
    16: "suction",
    17: "surgical drill",
    18: "tissue glue",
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

TEST_IDS = {1, 12, 21, 24, 25}
TRAIN_IDS = [vid_id for vid_id in range(1, 26) if vid_id not in TEST_IDS]
ALL_VID_IDS = TRAIN_IDS + sorted(TEST_IDS)


def _assign_split(vid_id: int) -> str:
    return "test" if vid_id in TEST_IDS else "train"


def _normalize_instrument_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().replace("_", " ").lower()).strip()


def _load_instrument_map(ann_dir: Path) -> dict[int, str]:
    """Load the official PitVis instrument map when available."""
    map_path = ann_dir / "map_instruments.csv"
    if not map_path.is_file():
        print(
            f"  Warning: {map_path.name} not found, using built-in PitVis labels.",
            file=sys.stderr,
        )
        return dict(FALLBACK_INSTRUMENT_ID_TO_NAME)

    mapping: dict[int, str] = {}
    with map_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if len(row) >= 2:
                raw_id, raw_name = row[0].strip(), row[1].strip()
            else:
                continue
            try:
                instrument_id = int(raw_id)
            except ValueError:
                # Skip header rows.
                continue
            if instrument_id <= 0 or not raw_name:
                continue
            mapping[instrument_id] = _normalize_instrument_name(raw_name)

    if not mapping:
        print(
            f"  Warning: {map_path.name} was empty or malformed, using built-in PitVis labels.",
            file=sys.stderr,
        )
        return dict(FALLBACK_INSTRUMENT_ID_TO_NAME)
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description="PitVis → tool_detection JSONL")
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

    instrument_id_to_name = _load_instrument_map(ann_dir)
    label_lines = [instrument_id_to_name[i] for i in sorted(instrument_id_to_name)]

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(label_lines) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    records: dict[str, list[dict]] = {"train": [], "test": []}
    stats: dict[str, dict[str, int]] = {
        split: {
            "out_of_patient": 0,
            "dropped_non_1hz": 0,
            "missing_frame": 0,
            "malformed": 0,
        }
        for split in records
    }

    for vid_id in ALL_VID_IDS:
        ann_file = ann_dir / f"annotations_{vid_id:02d}.csv"
        if not ann_file.is_file():
            print(f"  Missing: {ann_file.name}", file=sys.stderr)
            continue

        split = _assign_split(vid_id)
        st = stats[split]

        # Read all rows first so we can detect 0/1-based int_time offset.
        with ann_file.open(encoding="utf-8") as f:
            raw_rows = list(csv.reader(f))

        valid_times = [int(r[1]) for r in raw_rows if r and len(r) >= 5 and r[1].strip().lstrip("-").isdigit()]
        time_offset = min(valid_times) if valid_times else 0

        for row in raw_rows:
                if not row or len(row) < 5:
                    st["malformed"] += 1
                    continue
                try:
                    int_time = int(row[1]) - time_offset
                    int_instr1 = int(row[3])
                    int_instr2 = int(row[4])
                except ValueError:
                    st["malformed"] += 1
                    continue

                # Skip out-of-patient frames entirely
                if int_instr1 == -1:
                    st["out_of_patient"] += 1
                    continue

                # Sample at 1 Hz
                if int_time % FPS != 0:
                    st["dropped_non_1hz"] += 1
                    continue

                # Build answer: collect unique instrument names (skip 0/-1/-2)
                present: set[str] = set()
                for iid in (int_instr1, int_instr2):
                    if iid > 0:
                        name = instrument_id_to_name.get(iid)
                        if name:
                            present.add(name)
                answer = sorted(present)

                # Paper files: frame index = int_time (the annotation's second),
                # i.e. the image shown is at second int_time / FPS.
                frame_idx = int_time * FPS if args.align_frames_to_seconds else int_time
                rel = f"{DATASET_FOLDER}/frames/video_{vid_id:02d}/frame_{frame_idx:06d}.jpg"
                if args.require_frames and not (out_root / rel).is_file():
                    st["missing_frame"] += 1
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

        st = stats[split_name]
        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: {len(recs)} rows "
            f"(out_of_patient: {st['out_of_patient']}, "
            f"dropped_non_1hz: {st['dropped_non_1hz']}, "
            f"missing_frame: {st['missing_frame']}, "
            f"malformed: {st['malformed']})"
        )

        if args.debug and split_name == "test" and recs:
            # Pick one frame with each unique answer-set size (0, 1, 2-tool examples)
            seen: set[int] = set()
            picks = []
            for r in recs:
                n = len(r["answer"])
                if n not in seen and len(picks) < 10:
                    seen.add(n)
                    picks.append(r)
                if len(seen) >= 3:
                    break
            dbg = ds_dir / split_name / f"{TASK}_debug.jsonl"
            dbg.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in picks) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {dbg.relative_to(out_root)}: {len(picks)} records (debug)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
