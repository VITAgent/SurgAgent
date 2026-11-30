#!/usr/bin/env python3
"""Build unified JSONL for HeiCo phase recognition (laparoscopic colorectal surgery).

Reads pre-built per-split metadata CSVs::

    {data_root}/heico/train/metadata.csv
    {data_root}/heico/test/metadata.csv

CSV columns::

    split, procedure_type, intervention_id, video_stem,
    frame_index, frame_path, source_raw_path,
    phase_id, timestamp_sec, fps_assumed

- ``frame_path``: relative within the heico dir
  (e.g. ``frames/proctocolectomy_01/Proctocolectomy_1_frame001500.png``)
- ``frame_index``: in milliseconds (0, 1500, 3000, …) — 1.5 s intervals
- ``phase_id``: 0–13

Procedure types: Proctocolectomy, Rectal Resection, Sigmoid Resection
(Sigmoid Resection appears only in test → zero-shot evaluation split).

Split: follow official train/test CSVs.

Phase names below are the paper labels from Maier-Hein et al. 2021
(Scientific Data / HeiCo Online-only Table 1), already expanded into
human-readable answer text.

Writes::

    {output_root}/heico/labels/phase_recognition.txt
    {output_root}/heico/templates/phase_recognition.txt
    {output_root}/heico/train/phase_recognition.jsonl
    {output_root}/heico/test/phase_recognition.jsonl

Media paths (relative to output-root)::

    heico/{frame_path}

Example::

    python scripts/preprocess/preprocess_heico.py \\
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
DATASET_META = "heico"
DATASET_FOLDER = "heico"
TASK_LEVEL = "L2"

# Phase IDs 0–13 from HeiCo Online-only Table 1 (Maier-Hein et al. 2021,
# Nature Scientific Data, arXiv:2005.03501).
# ID 13 ("exception") is the catch-all for frames outside standard definitions.
PHASE_ID_TO_TEXT: dict[int, str] = {
    0: "general preparation and orientation in the abdomen",
    1: "dissection of lymph nodes and blood vessels en bloc",
    2: "retroperitoneal preparation towards lower pancreatic border",
    3: "retroperitoneal preparation of duodenum and pancreatic head",
    4: "mobilization of sigmoid colon and descending colon",
    5: "mobilization of splenic flexure",
    6: "mobilization of transverse colon",
    7: "mobilization of ascending colon",
    8: "dissection and resection of the rectum",
    9: "extra-abdominal preparation of anastomosis",
    10: "intra-abdominal preparation of anastomosis",
    11: "creation of stoma",
    12: "finalization of operation",
    13: "exception",
}

LABEL_LINES = [PHASE_ID_TO_TEXT[i] for i in range(14)]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)

PROCEDURE_TO_SURGERY_TYPE: dict[str, str] = {
    "Proctocolectomy": "laparoscopic proctocolectomy",
    "Rectal Resection": "laparoscopic rectal resection",
    "Sigmoid Resection": "laparoscopic sigmoid resection",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="HeiCo → phase_recognition JSONL")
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

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    for split_name in ("train", "test"):
        meta_csv = data_root / DATASET_FOLDER / split_name / "metadata.csv"
        if not meta_csv.is_file():
            print(f"  Missing: {meta_csv}", file=sys.stderr)
            continue

        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        n_written = n_skipped = 0
        debug_seen: set[str] = set()
        debug_picks: list[dict] = []

        with meta_csv.open(encoding="utf-8") as f_in, jsonl_path.open("w", encoding="utf-8") as out_f:
            reader = csv.DictReader(f_in)
            for row in reader:
                try:
                    proc_type = row["procedure_type"].strip()
                    intervention_id = int(row["intervention_id"])
                    video_stem = row["video_stem"].strip()
                    frame_index = int(row["frame_index"])   # milliseconds
                    frame_path = row["frame_path"].strip()
                    phase_id = int(row["phase_id"])
                    ts = float(row["timestamp_sec"])
                except (KeyError, ValueError) as exc:
                    print(f"  Malformed row: {exc}", file=sys.stderr)
                    continue

                answer = PHASE_ID_TO_TEXT.get(phase_id, f"phase_{phase_id}")
                surgery_type = PROCEDURE_TO_SURGERY_TYPE.get(proc_type, proc_type.lower())

                rel = f"{DATASET_FOLDER}/{frame_path}"
                if args.require_frames and not (out_root / rel).is_file():
                    n_skipped += 1
                    continue

                rec_id = (
                    f"{DATASET_META}-{TASK}-{split_name}"
                    f"-{video_stem}-{frame_index:07d}"
                )
                rec = {
                    "id": rec_id,
                    "answer": answer,
                    "media": [
                        {
                            "kind": "image",
                            "role": "primary",
                            "path": rel,
                            "mime_type": "image/png",
                            "frame_index": frame_index,
                            "timestamp_sec": round(ts, 3),
                        }
                    ],
                    "metadata": {
                        "dataset": DATASET_META,
                        "task": TASK,
                        "task_level": TASK_LEVEL,
                        "split": split_name,
                        "video_id": video_stem,
                        "frame_id": frame_index,
                        "procedure_type": proc_type,
                        "intervention_id": intervention_id,
                        "surgery_type": surgery_type,
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1

                if (
                    args.debug
                    and split_name == "test"
                    and answer not in debug_seen
                    and len(debug_picks) < 14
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
