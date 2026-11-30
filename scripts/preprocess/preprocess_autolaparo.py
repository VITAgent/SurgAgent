#!/usr/bin/env python3
"""Build unified JSONL for AutoLaparo Task 1 phase recognition.

Reads the official packaged per-frame metadata CSVs when available::

    {data_root}/autolaparo/AutoLaparo_Task1/train/metadata.csv
    {data_root}/autolaparo/AutoLaparo_Task1/val/metadata.csv
    {data_root}/autolaparo/AutoLaparo_Task1/test/metadata.csv

Falls back to the consolidated metadata file if the packaged split CSVs are
not present::

    {data_root}/autolaparo/AutoLaparo_Task1/metadata_all.csv

Columns (relevant)::

    split, video_id, frame_path, phase_id, phase_name, timestamp_sec,
    source_frame_index_0based, video_fps_reported

``frame_path`` is relative to the AutoLaparo_Task1 directory
(e.g. ``frames/15/0001.png``).  Frames are PNG at 1 fps.

Split rule (official packaged split; exported as train/test):
  * train → train
  * val   → train
  * test  → test

Writes::

    {output_root}/autolaparo/labels/phase_recognition.txt
    {output_root}/autolaparo/templates/phase_recognition.txt
    {output_root}/autolaparo/train/phase_recognition.jsonl
    {output_root}/autolaparo/test/phase_recognition.jsonl

Media paths (relative to output-root)::

    autolaparo/AutoLaparo_Task1/{frame_path}

Example::

    python scripts/preprocess/preprocess_autolaparo.py \\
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
DATASET_META = "autolaparo"
DATASET_FOLDER = "autolaparo"
TASK_LEVEL = "L2"
SURGERY_TYPE = "laparoscopic hysterectomy"

# phase_id (0-indexed) → normalised answer text (official 7 phases)
PHASE_ID_TO_TEXT: dict[int, str] = {
    0: "preparation",
    1: "dividing ligament and peritoneum",
    2: "dividing uterine vessels and ligament",
    3: "transecting the vagina",
    4: "specimen removal",
    5: "suturing",
    6: "washing",
}

LABEL_LINES = [PHASE_ID_TO_TEXT[i] for i in range(7)]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)

# official source split mapping: video_id (int) → split
def _infer_source_split(video_id: int) -> str:
    if 1 <= video_id <= 10:
        return "train"
    if 11 <= video_id <= 14:
        return "val"
    if 15 <= video_id <= 21:
        return "test"
    raise ValueError(f"Unexpected AutoLaparo video_id: {video_id}")


SOURCE_TO_TARGET_SPLIT = {
    "train": "train",
    "val": "train",
    "test": "test",
}


def _iter_metadata_rows(task_dir: Path):
    split_csvs = {
        split_name: task_dir / split_name / "metadata.csv"
        for split_name in ("train", "val", "test")
    }
    if all(path.is_file() for path in split_csvs.values()):
        for source_split, csv_path in split_csvs.items():
            with csv_path.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    yield SOURCE_TO_TARGET_SPLIT[source_split], source_split, row
        return

    meta_csv = task_dir / "metadata_all.csv"
    if not meta_csv.is_file():
        raise FileNotFoundError(
            "Missing AutoLaparo metadata. Expected packaged split CSVs under "
            f"{task_dir} or fallback file {meta_csv}."
        )

    with meta_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_split = str(row.get("split", "")).strip().lower()
            if raw_split not in SOURCE_TO_TARGET_SPLIT:
                try:
                    raw_split = _infer_source_split(int(row["video_id"]))
                except (KeyError, ValueError) as exc:
                    print(f"  Malformed row: {exc}", file=sys.stderr)
                    continue
            yield SOURCE_TO_TARGET_SPLIT[raw_split], raw_split, row


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoLaparo Task1 → phase_recognition JSONL")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the PNG path does not exist",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    task_dir = data_root / DATASET_FOLDER / "AutoLaparo_Task1"

    if not task_dir.is_dir():
        print(f"Missing AutoLaparo dir: {task_dir}", file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    # Collect records per split
    records: dict[str, list[dict]] = {"train": [], "test": []}
    n_skipped = 0

    try:
        row_iter = _iter_metadata_rows(task_dir)
        for split, source_split, row in row_iter:
            try:
                vid_id = int(row["video_id"])
                phase_id = int(row["phase_id"])
                frame_path = row["frame_path"].strip()
                ts = float(row["timestamp_sec"])
                frame_idx = int(row["source_frame_index_0based"])
                sampled_idx = int(row["sampled_index_1fps"])
            except (KeyError, ValueError) as exc:
                print(f"  Malformed row: {exc}", file=sys.stderr)
                continue

            answer = PHASE_ID_TO_TEXT.get(phase_id)
            if answer is None:
                answer = f"phase_{phase_id}"

            rel = f"autolaparo/AutoLaparo_Task1/{frame_path}"
            if args.require_frames and not (out_root / rel).is_file():
                n_skipped += 1
                continue

            rec_id = f"{DATASET_META}-{TASK}-{split}-{vid_id:02d}-{frame_idx:06d}"
            rec = {
                "id": rec_id,
                "answer": answer,
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel,
                        "mime_type": "image/png",
                        "frame_index": frame_idx,
                        "timestamp_sec": round(ts, 3),
                    }
                ],
                "metadata": {
                    "dataset": DATASET_META,
                    "task": TASK,
                    "task_level": TASK_LEVEL,
                    "split": split,
                    "source_split": source_split,
                    "video_id": f"video{vid_id:02d}",
                    "frame_id": frame_idx,
                    "sampled_index_1fps": sampled_idx,
                    "surgery_type": SURGERY_TYPE,
                },
            }
            records[split].append(rec)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for split_name, recs in records.items():
        if args.max_rows is not None:
            recs = recs[: args.max_rows]

        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for rec in recs:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: {len(recs)} rows "
            f"(skipped {n_skipped})"
        )

        if args.debug and split_name == "test":
            seen: set[str] = set()
            picks = []
            for rec in recs:
                ans = rec["answer"]
                if ans not in seen and len(picks) < 10:
                    seen.add(ans)
                    picks.append(rec)
            dbg = ds_dir / split_name / f"{TASK}_debug.jsonl"
            dbg.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in picks) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {dbg.relative_to(out_root)}: {len(picks)} records (debug)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
