#!/usr/bin/env python3
"""Build unified JSONL for Cataract-101 phase recognition.

Reads:
  - ``videos.csv``: ``VideoID;Frames;FPS;Surgeon;Experience``
  - ``annotations.csv``: ``VideoID;FrameNo;Phase`` (segment starts; phase 1–10)

Converts segment boundaries to per **sample frame** labels (1 Hz: 0, fps, 2*fps, …):
for sample frame ``f``, take the **last** annotation row with ``FrameNo <= f``. Frames
before the first annotation of a video are skipped because they do not have a valid
phase label in the source data. Phase IDs are mapped to lowercase human-readable
``answer`` strings.

Cataract-101 does not publish an official train/test split. This script therefore
uses a deterministic repo-local convention: sort all Video IDs ascending, assign
the last 20 videos to ``test``, and use the remaining videos for ``train``.

Writes::
  {output_root}/cataract-101/labels/phase_recognition.txt
  {output_root}/cataract-101/templates/phase_recognition.txt
  {output_root}/cataract-101/train/phase_recognition.jsonl
  {output_root}/cataract-101/test/phase_recognition.jsonl

Media paths (relative to output-root)::

  cataract-101/frames/video/{VideoID}/frame_{frame:06d}.jpg

Example::

    python scripts/preprocess/preprocess_cataract101.py \\
        --videos-csv raw_data/cataract101/videos.csv \\
        --annotations-csv raw_data/cataract101/annotations.csv \\
        --output-root data \\
        --debug

``--debug`` writes ``phase_recognition_debug.jsonl`` for the ``test`` split only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "phase_recognition"
TRAIN_SPLIT = "train"
TEST_SPLIT = "test"
DATASET_FOLDER = "cataract-101"
DATASET_META = "cataract101"
TASK_LEVEL = "L2"
SURGERY_TYPE = "cataract phacoemulsification"
DEFAULT_TEST_VIDEO_COUNT = 20

# Phase ID from annotations.csv -> JSON answer text (lowercase, prompt-facing)
PHASE_ID_TO_TEXT: dict[int, str] = {
    1: "incision",
    2: "viscous agent injection",
    3: "rhexis",
    4: "hydrodissection",
    5: "phacoemulsification",
    6: "irrigation and aspiration",
    7: "capsule polishing",
    8: "lens implant setting up",
    9: "viscous agent removal",
    10: "tonifying and antibiotics",
}

# Label file order (dataset phases only)
LABEL_LINES = [PHASE_ID_TO_TEXT[i] for i in range(1, 11)]

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "What is the current surgical phase shown in this frame? "
    "Reply with exactly one label copied verbatim from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written."
)


def _read_videos_csv(path: Path) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("videoid"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 5:
            continue
        vid = int(parts[0])
        out[vid] = {
            "frames": int(parts[1]),
            "fps": int(parts[2]),
            "surgeon_id": int(parts[3]),
            "experience_level": int(parts[4]),
        }
    return out


def _read_annotations_csv(path: Path) -> dict[int, list[tuple[int, int]]]:
    """video_id -> sorted list of (frame_no, phase_id)."""
    by_vid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("videoid"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 3:
            continue
        vid = int(parts[0])
        fno = int(parts[1])
        phase = int(parts[2])
        by_vid[vid].append((fno, phase))
    for vid in by_vid:
        by_vid[vid].sort(key=lambda x: x[0])
    return by_vid


def _phase_at_sample_frame(
    segments: list[tuple[int, int]],
    sample_frame: int,
) -> str | None:
    """Last segment start <= sample_frame defines phase; else no label."""
    if not segments:
        return None
    if sample_frame < segments[0][0]:
        return None
    current_phase_id: int | None = None
    for fno, phase_id in segments:
        if fno <= sample_frame:
            current_phase_id = phase_id
        else:
            break
    if current_phase_id is None:
        return None
    return PHASE_ID_TO_TEXT.get(current_phase_id)


def _rel_media_path(video_id: int, frame_index: int) -> str:
    return f"{DATASET_FOLDER}/frames/video/{video_id}/frame_{frame_index:06d}.jpg"


def _split_video_ids(video_ids: list[int], test_video_count: int) -> dict[str, list[int]]:
    if test_video_count < 0:
        raise ValueError("--test-video-count must be >= 0")
    if test_video_count >= len(video_ids):
        raise ValueError(
            f"--test-video-count ({test_video_count}) must be smaller than "
            f"the number of videos ({len(video_ids)})"
        )
    if test_video_count == 0:
        return {TRAIN_SPLIT: list(video_ids), TEST_SPLIT: []}
    return {
        TRAIN_SPLIT: video_ids[:-test_video_count],
        TEST_SPLIT: video_ids[-test_video_count:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cataract-101 → phase_recognition JSONL")
    parser.add_argument("--videos-csv", type=Path, required=True)
    parser.add_argument("--annotations-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a row if the JPEG path does not exist under output-root",
    )
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None, help="Cap total JSONL lines (debug)")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also write phase_recognition_debug.jsonl for the test split only",
    )
    parser.add_argument(
        "--test-video-count",
        type=int,
        default=DEFAULT_TEST_VIDEO_COUNT,
        help=(
            "Number of videos assigned to the test split after sorting Video IDs "
            f"ascending (default: {DEFAULT_TEST_VIDEO_COUNT})."
        ),
    )
    args = parser.parse_args()

    if not args.videos_csv.is_file() or not args.annotations_csv.is_file():
        print("Missing videos.csv or annotations.csv", file=sys.stderr)
        return 1

    videos = _read_videos_csv(args.videos_csv)
    annotations = _read_annotations_csv(args.annotations_csv)
    out_root = args.output_root.resolve()
    ds_dir = out_root / DATASET_FOLDER
    labels_dir = ds_dir / "labels"
    tmpl_dir = ds_dir / "templates"
    train_dir = ds_dir / TRAIN_SPLIT
    test_dir = ds_dir / TEST_SPLIT
    for d in (labels_dir, tmpl_dir, train_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(labels_dir / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(tmpl_dir / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    vid_list = sorted(videos.keys())
    if args.max_videos is not None:
        vid_list = vid_list[: args.max_videos]
    split_video_ids = _split_video_ids(vid_list, args.test_video_count)

    for split_name, split_vids in split_video_ids.items():
        jsonl_path = ds_dir / split_name / f"{TASK}.jsonl"
        n_written = 0
        n_skipped = 0
        n_unlabeled = 0
        debug_seen: set = set()
        debug_picks: list[dict] = []
        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for vid in split_vids:
                info = videos[vid]
                fps = info["fps"]
                nframes = info["frames"]
                segs = annotations.get(vid, [])
                for f in range(0, nframes, fps):
                    answer = _phase_at_sample_frame(segs, f)
                    if answer is None:
                        n_unlabeled += 1
                        continue
                    rel = _rel_media_path(vid, f)
                    if args.require_frames:
                        if not (out_root / rel).is_file():
                            n_skipped += 1
                            continue
                    ts = float(f) / float(fps) if fps else float(f)
                    rec_id = f"{DATASET_META}-{TASK}-{split_name}-{vid}-{f:06d}"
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
                                "timestamp_sec": ts,
                            }
                        ],
                        "metadata": {
                            "dataset": DATASET_META,
                            "task": TASK,
                            "task_level": TASK_LEVEL,
                            "split": split_name,
                            "video_id": str(vid),
                            "frame_id": f,
                            "surgeon_id": info["surgeon_id"],
                            "experience_level": info["experience_level"],
                            "surgery_type": SURGERY_TYPE,
                        },
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1
                    if (
                        args.debug
                        and split_name == TEST_SPLIT
                        and answer not in debug_seen
                        and len(debug_picks) < 10
                    ):
                        debug_seen.add(answer)
                        debug_picks.append(rec)
                    if args.max_rows is not None and n_written >= args.max_rows:
                        break
                if args.max_rows is not None and n_written >= args.max_rows:
                    break

        print(
            f"Wrote {jsonl_path.relative_to(out_root)}: "
            f"{n_written} rows (skipped {n_skipped}, unlabeled {n_unlabeled})"
        )

        if args.debug and split_name == TEST_SPLIT and debug_picks:
            debug_path = ds_dir / split_name / f"{TASK}_debug.jsonl"
            with debug_path.open("w", encoding="utf-8") as f:
                for r in debug_picks:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Wrote {debug_path.relative_to(out_root)}: {len(debug_picks)} records (debug)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
