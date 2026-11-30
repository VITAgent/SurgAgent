#!/usr/bin/env python3
"""Build unified JSONL for Cholec80 phase recognition.

Reads per-video phase annotation files::

    {data_root}/cholec80/phase_annotations/video{id:02d}-phase.txt

Format: tab-separated ``Frame\\tPhase`` (one row per video frame, 0-indexed,
Phase is a text label such as ``Preparation``).

Frames are already extracted at 1 Hz under::

    {data_root}/cholec80/frames/video{id:02d}/frame_{f:06d}.jpg

where ``f`` is the actual frame index (0, 25, 50, … at 25 fps).

Split policy (aligned with Cholec80-CVS; CAMMA overlap-adjusted):

  - Train: train_adjusted (36 videos) + val_adjusted (7 videos) = 43 videos
  - Test:  test_adjusted (15 videos)

Videos outside these adjusted splits are skipped so the Cholec80 phase export
uses the same overlap-aware protocol as Cholec80-CVS.

Writes::

    {output_root}/cholec80/labels/phase_recognition.txt
    {output_root}/cholec80/templates/phase_recognition.txt
    {output_root}/cholec80/train/phase_recognition.jsonl
    {output_root}/cholec80/test/phase_recognition.jsonl

Example::

    python scripts/preprocess/preprocess_cholec80.py \\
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
DATASET_META = "cholec80"
DATASET_FOLDER = "cholec80"
TASK_LEVEL = "L2"
SURGERY_TYPE = "laparoscopic cholecystectomy"
FRAME_STEP = 25  # 25 fps → 1 Hz

# Raw annotation labels → normalised answer text
PHASE_TEXT_MAP: dict[str, str] = {
    "Preparation": "preparation",
    "CalotTriangleDissection": "calot triangle dissection",
    "ClippingCutting": "clipping and cutting",
    "GallbladderDissection": "gallbladder dissection",
    "GallbladderPackaging": "gallbladder packaging",
    "CleaningCoagulation": "cleaning and coagulation",
    "GallbladderRetraction": "gallbladder retraction",
}

LABEL_LINES = [
    "preparation",
    "calot triangle dissection",
    "clipping and cutting",
    "gallbladder dissection",
    "gallbladder packaging",
    "cleaning and coagulation",
    "gallbladder retraction",
]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)

# CAMMA overlap-adjusted split, aligned with preprocess_cholec80cvs.py:
# train_adjusted + val_adjusted merged into our single train split.
TRAIN_IDS = [
    1, 2, 3, 4, 5, 7, 8, 9, 11, 12,
    13, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 33, 34,
    35, 36, 37, 38, 39, 40,
    41, 43, 44, 45, 46, 47, 48,
]
TEST_IDS = [51, 53, 54, 55, 58, 59, 61, 63, 64, 69, 73, 74, 76, 77, 80]


def _read_phase_annotations(ann_file: Path) -> dict[int, str]:
    """Return {frame_index: normalised_phase_text}."""
    result: dict[int, str] = {}
    for line in ann_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2 or parts[0].lower() == "frame":
            continue
        try:
            frame_idx = int(parts[0])
        except ValueError:
            continue
        raw = parts[1].strip()
        text = PHASE_TEXT_MAP.get(raw)
        if text is None:
            # Fallback: lowercase, strip spaces
            text = raw.lower()
        result[frame_idx] = text
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Cholec80 → phase_recognition JSONL")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Root containing cholec80/ (default: data)",
    )
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the JPEG path does not exist",
    )
    parser.add_argument("--debug", action="store_true", help="Write phase_recognition_debug.jsonl")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    ann_dir = data_root / DATASET_FOLDER / "phase_annotations"

    if not ann_dir.is_dir():
        print(f"Missing annotation dir: {ann_dir}", file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    splits = {"train": TRAIN_IDS, "test": TEST_IDS}

    for split_name, vid_ids in splits.items():
        if args.max_videos is not None:
            vid_ids = vid_ids[: args.max_videos]

        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        n_written = n_skipped = n_unlabeled = 0
        debug_seen: set[str] = set()
        debug_picks: list[dict] = []

        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for vid_id in vid_ids:
                vid_str = f"video{vid_id:02d}"
                ann_file = ann_dir / f"{vid_str}-phase.txt"
                if not ann_file.is_file():
                    print(f"  Missing annotation: {ann_file.name}", file=sys.stderr)
                    continue

                phase_map = _read_phase_annotations(ann_file)
                if not phase_map:
                    continue

                max_frame = max(phase_map)
                annotated_frames = sorted(phase_map)
                ann_idx = 0
                last_answer: str | None = None
                f = 0
                while f <= max_frame:
                    # Advance pointer through annotations that have occurred by frame f
                    while ann_idx < len(annotated_frames) and annotated_frames[ann_idx] <= f:
                        last_answer = phase_map[annotated_frames[ann_idx]]
                        ann_idx += 1

                    answer = phase_map.get(f, last_answer)
                    # Use the phase at frame f; if not present, carry forward
                    if answer is None:
                        f += FRAME_STEP
                        n_unlabeled += 1
                        continue

                    rel = f"{DATASET_FOLDER}/frames/{vid_str}/frame_{f:06d}.jpg"
                    if args.require_frames and not (out_root / rel).is_file():
                        f += FRAME_STEP
                        n_skipped += 1
                        continue

                    ts = float(f) / 25.0
                    rec_id = f"{DATASET_META}-{TASK}-{split_name}-{vid_str}-{f:06d}"
                    rec = {
                        "id": rec_id,
                        "answer": answer,
                        "media": [
                            {
                                "kind": "image",
                                "role": "primary",
                                "path": rel,
                                "mime_type": "image/jpeg",
                                "frame_index": f,
                                "timestamp_sec": round(ts, 3),
                            }
                        ],
                        "metadata": {
                            "dataset": DATASET_META,
                            "task": TASK,
                            "task_level": TASK_LEVEL,
                            "split": split_name,
                            "video_id": vid_str,
                            "frame_id": f,
                            "surgery_type": SURGERY_TYPE,
                        },
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1

                    if (
                        args.debug
                        and split_name == "test"
                        and answer not in debug_seen
                        and len(debug_picks) < 10
                    ):
                        debug_seen.add(answer)
                        debug_picks.append(rec)

                    if args.max_rows is not None and n_written >= args.max_rows:
                        break
                    f += FRAME_STEP

                if args.max_rows is not None and n_written >= args.max_rows:
                    break

        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: "
            f"{n_written} rows (skipped {n_skipped}, unlabeled {n_unlabeled})"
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
