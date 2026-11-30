#!/usr/bin/env python3
"""Build unified JSONL for MultiBypass140 phase recognition.

Reads one official corrected cross-validation fold from annotation pickles::

    {data_root}/multibypass140/multibypass06_corrected/labels/
        bern/labels/train/1fps_100_{fold}[_with_iae].pickle
        bern/labels/val/1fps_{fold}[_with_iae].pickle
        bern/labels/test/1fps_{fold}[_with_iae].pickle
        strasbourg/labels/train/1fps_100_{fold}[_with_iae].pickle
        strasbourg/labels/val/1fps_{fold}[_with_iae].pickle
        strasbourg/labels/test/1fps_{fold}[_with_iae].pickle

Pickle structure::

    dict[video_id: str → list[{
        'Frame_id':      str   # 1-based sampled frame counter at 1 fps
        'Original_frame_id': int  # 0-based sampled frame index at 1 fps
        'Phase_gt':      int   # 0–11 (0-indexed phase)
        'Step_gt':       int   # 0–14 (0-indexed step)
        ...
    }]]

Split rule (official 5-fold CV + user rule):
  * choose one official fold (default: fold 0)
  * train + val → train
  * test → test

Frames (produced by extract_multibypass140_frames.py)::

    {data_root}/multibypass140/frames/{video_id}/frame_{f:06d}.jpg

where ``f`` is the actual raw video frame index (0, fps, 2*fps, …). The
official labels are sampled at 1 fps, so this script maps each sampled second
back to the extracted JPEG naming using the inferred frame step (default 25).

Writes::

    {output_root}/multibypass140/labels/phase_recognition.txt
    {output_root}/multibypass140/templates/phase_recognition.txt
    {output_root}/multibypass140/train/phase_recognition.jsonl
    {output_root}/multibypass140/test/phase_recognition.jsonl

Example::

    python scripts/preprocess/preprocess_multibypass140.py \\
        --data-root data \\
        --output-root data \\
        --fold 0 \\
        --debug
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "phase_recognition"
DATASET_META = "multibypass140"
DATASET_FOLDER = "multibypass140"
TASK_LEVEL = "L2"
SURGERY_TYPE = "laparoscopic roux-en-y gastric bypass"
DEFAULT_VIDEO_FPS = 25

# Phase_gt (0-indexed) → normalised answer text.
# Source: tables/phase.csv in https://github.com/CAMMA-public/MultiBypass140
# IDs 0–11 are the 12 real LRYGB surgical phases; 12 = out_of_body,
# 13 = severe_index (meta/sentinel — not observed in corrected label pickles).
PHASE_ID_TO_TEXT: dict[int, str] = {
    0: "preparation",
    1: "gastric pouch creation",
    2: "omentum division",
    3: "gastrojejunal anastomosis",
    4: "anastomosis test",
    5: "jejunal separation",
    6: "closure petersen space",
    7: "jejunojejunal anastomosis",
    8: "closure mesenteric defect",
    9: "cleaning and coagulation",
    10: "disassembling",
    11: "other intervention",
    12: "out of body",
    13: "severe index",
}

# Label space: only the 12 real surgical phases (IDs 0–11)
LABEL_LINES = [PHASE_ID_TO_TEXT[i] for i in range(12)]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)


def _resolve_fold_pickle(labels_root: Path, site: str, src_split: str, fold: int) -> Path:
    split_dir = labels_root / site / "labels" / src_split
    if src_split == "train":
        candidates = [
            split_dir / f"1fps_100_{fold}_with_iae.pickle",
            split_dir / f"1fps_100_{fold}.pickle",
        ]
    else:
        candidates = [
            split_dir / f"1fps_{fold}_with_iae.pickle",
            split_dir / f"1fps_{fold}.pickle",
        ]

    for path in candidates:
        if path.is_file():
            return path

    candidate_names = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(
        f"Missing {site}/{src_split} fold {fold} pickle under {split_dir} "
        f"(looked for: {candidate_names})"
    )


def _load_site_fold(labels_root: Path, site: str, src_split: str, fold: int) -> dict[str, list[dict]]:
    pkl_path = _resolve_fold_pickle(labels_root, site, src_split, fold)
    with pkl_path.open("rb") as f:
        data: dict[str, list[dict]] = pickle.load(f)
    return data


def _sampled_index_1fps(rec: dict) -> int | None:
    original = rec.get("Original_frame_id")
    if original is not None:
        try:
            return int(original)
        except (TypeError, ValueError):
            return None

    frame_id = rec.get("Frame_id")
    if frame_id is None:
        return None
    try:
        return max(0, int(str(frame_id).strip()) - 1)
    except ValueError:
        return None


def _infer_video_fps(frame_dir: Path, default_fps: int) -> int:
    if not frame_dir.is_dir():
        return default_fps

    indices: list[int] = []
    for frame_path in sorted(frame_dir.glob("frame_*.jpg")):
        stem = frame_path.stem.removeprefix("frame_")
        try:
            indices.append(int(stem))
        except ValueError:
            continue
        if len(indices) >= 2:
            break

    if len(indices) >= 2:
        step = indices[1] - indices[0]
        if step > 0:
            return step
    return default_fps


def main() -> int:
    parser = argparse.ArgumentParser(description="MultiBypass140 → phase_recognition JSONL")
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
        "--fold",
        type=int,
        default=0,
        choices=range(5),
        help="Official MultiBypass140 cross-validation fold to export (default: 0)",
    )
    parser.add_argument(
        "--default-video-fps",
        type=int,
        default=DEFAULT_VIDEO_FPS,
        help=(
            "Fallback FPS used to map 1 fps annotation indices onto extracted raw-frame "
            f"JPEG names when frames are unavailable for inference (default: {DEFAULT_VIDEO_FPS})"
        ),
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    labels_root = data_root / DATASET_FOLDER / "multibypass06_corrected" / "labels"
    frames_root = out_root / DATASET_FOLDER / "frames"

    if not labels_root.is_dir():
        print(f"Missing labels dir: {labels_root}", file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    split_src: dict[str, list[str]] = {
        "train": ["train", "val"],   # val → train per user rule
        "test": ["test"],
    }
    all_sites = ["bern", "strasbourg"]

    records: dict[str, list[dict]] = {"train": [], "test": []}
    video_fps_cache: dict[str, int] = {}

    for split_name, src_splits in split_src.items():
        for site in all_sites:
            for source_split in src_splits:
                try:
                    site_data = _load_site_fold(labels_root, site, source_split, args.fold)
                except FileNotFoundError as exc:
                    print(str(exc), file=sys.stderr)
                    return 1

                for vid_id, frame_recs in sorted(site_data.items()):
                    video_fps = video_fps_cache.setdefault(
                        vid_id,
                        _infer_video_fps(frames_root / vid_id, args.default_video_fps),
                    )
                    for rec in frame_recs:
                        sampled_idx_1fps = _sampled_index_1fps(rec)
                        if sampled_idx_1fps is None:
                            continue

                        official_frame_id = rec.get("Frame_id")
                        try:
                            official_frame_id = int(str(official_frame_id).strip())
                        except (TypeError, ValueError):
                            official_frame_id = sampled_idx_1fps + 1

                        frame_idx = sampled_idx_1fps * video_fps
                        phase_gt = rec.get("Phase_gt")
                        if phase_gt is None:
                            continue
                        phase_gt = int(phase_gt)
                        if phase_gt not in range(12):
                            continue
                        answer = PHASE_ID_TO_TEXT[phase_gt]

                        rel = f"{DATASET_FOLDER}/frames/{vid_id}/frame_{frame_idx:06d}.jpg"
                        if args.require_frames and not (out_root / rel).is_file():
                            continue

                        rec_id = (
                            f"{DATASET_META}-{TASK}-{split_name}"
                            f"-f{args.fold}-{site[:4]}-{vid_id}-{frame_idx:06d}"
                        )
                        out_rec = {
                            "id": rec_id,
                            "answer": answer,
                            "media": [
                                {
                                "kind": "image",
                                "role": "primary",
                                "path": rel,
                                "mime_type": "image/jpeg",
                                "frame_index": frame_idx,
                                "timestamp_sec": round(float(sampled_idx_1fps), 3),
                            }
                        ],
                        "metadata": {
                                "dataset": DATASET_META,
                                "task": TASK,
                                "task_level": TASK_LEVEL,
                                "split": split_name,
                                "source_split": source_split,
                                "fold": args.fold,
                                "video_id": vid_id,
                                "frame_id": frame_idx,
                                "sampled_index_1fps": sampled_idx_1fps,
                                "official_frame_id_1based": official_frame_id,
                                "video_fps_assumed": video_fps,
                                "site": site,
                                "surgery_type": SURGERY_TYPE,
                            },
                        }
                        records[split_name].append(out_rec)

    for split_name, recs in records.items():
        if args.max_rows is not None:
            recs = recs[: args.max_rows]

        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for r in recs:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {jsonl_path.relative_to(out_root)}: {len(recs)} rows (fold {args.fold})")

        if args.debug and split_name == "test" and recs:
            seen: set[str] = set()
            picks = []
            for r in recs:
                ans = r["answer"]
                if ans not in seen and len(picks) < 12:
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
