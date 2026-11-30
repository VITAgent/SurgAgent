#!/usr/bin/env python3
"""Build tool_detection JSONL for CATARACTS tool detection (cataract surgery).

Reads ground truth from ``data/cataracts/ground_truth.zip``.

Supports both archive layouts that appear in the public release bundle::

    ground_truth/CATARACTS_2017/train_gt/train{01-25}.csv
    ground_truth/CATARACTS_2017/test_gt/test{01-25}.csv
    ground_truth/CATARACTS_2020/train_gt/train{01-25}.csv
    ground_truth/CATARACTS_2020/dev_gt/test{01-25}.csv
    ground_truth/CATARACTS_2020/test_gt/test{01-25}.csv

CSV format (per-frame at native video FPS)::

    Frame, biomarker, <20 tool columns>

Where frame is 1-indexed, biomarker is an expert-consensus marker (not a tool),
and each tool column contains 0 (absent), 1 (present), or 0.5 (uncertain).
Uncertainty (0.5) is treated as absent, consistent with the challenge evaluation.

Sampling at 1 Hz: take rows where (Frame - 1) % fps == 0.
Default fps = 25 (typical CATARACTS video framerate). The frame_id in JSONL
is the 0-based 1-fps index: (Frame - 1) // fps.

Frames must be extracted in advance by extract_cataracts_frames.py::

    {output_root}/cataracts/frames/train{01-25}/{frame_id:06d}.jpg
    {output_root}/cataracts/frames/test{01-25}/{frame_id:06d}.jpg

Split policy:
  * 2017 release: official train_gt → train, test_gt → test.
  * 2020 release: official train_gt + dev_gt → train, test_gt → test.

Use ``--release`` to select a specific release. ``auto`` prefers 2017 when both
are present, preserving the original benchmark by default.

Writes::

    {output_root}/cataracts/labels/tool_detection.txt
    {output_root}/cataracts/templates/tool_detection.txt
    {output_root}/cataracts/train/tool_detection.jsonl
    {output_root}/cataracts/test/tool_detection.jsonl
    {output_root}/cataracts/test/tool_detection_debug.jsonl   (--debug only)

Example::

    python scripts/preprocess/preprocess_cataracts.py \\
        --data-root data \\
        --output-root data \\
        --fps 25 \\
        --debug
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASK = "tool_detection"
DATASET_META = "cataracts"
DATASET_FOLDER = "cataracts"
TASK_LEVEL = "L1"
SURGERY_TYPE = "cataract surgery"
DEFAULT_FPS = 25

# Official 20 tool names from the CATARACTS 2017 CSV header
# (column names normalised: lowercase, spaces/slashes → underscore)
TOOL_COLUMN_TO_NAME: dict[str, str] = {
    "Charleux canula":              "charleux canula",
    "hydrodissection canula":       "hydrodissection canula",
    "Rycroft canula":               "rycroft canula",
    "viscoelastic cannula":         "viscoelastic cannula",
    "cotton":                       "cotton",
    "capsulorhexis cystotome":      "capsulorhexis cystotome",
    "Bonn forceps":                 "bonn forceps",
    "capsulorhexis forceps":        "capsulorhexis forceps",
    "Troutman forceps":             "troutman forceps",
    "needle holder":                "needle holder",
    "irrigation/aspiration handpiece": "irrigation/aspiration handpiece",
    "phacoemulsifier handpiece":    "phacoemulsifier handpiece",
    "vitrectomy handpiece":         "vitrectomy handpiece",
    "implant injector":             "implant injector",
    "primary incision knife":       "primary incision knife",
    "secondary incision knife":     "secondary incision knife",
    "micromanipulator":             "micromanipulator",
    "suture needle":                "suture needle",
    "Mendez ring":                  "mendez ring",
    "Vannas scissors":              "vannas scissors",
}

LABEL_LINES = sorted(TOOL_COLUMN_TO_NAME.values())

GOAL_TEMPLATE = (
    "This frame was captured during {surgery_type}. "
    "Identify every distinct surgical instrument type visible in this frame. "
    "Multiple visible instances may belong to the same type, but list each visible type only once. "
    "Choose labels only from the following list:\n"
    "{labels}\n"
    "Use the label text exactly as written. "
    "If no instrument is visible, the answer should contain no labels."
)

# Matches train01, test25, etc.
_VIDEO_PATTERN = re.compile(r"^(train|test)(\d{2})$")
_SUPPORTED_RELEASES = ("2017", "2020")


def _normalise_col(col: str) -> str | None:
    """Return the normalised instrument name for a CSV column header, or None to skip."""
    col = col.strip()
    col_lower = col.lower()
    if col_lower in {"frame", "biomarker"}:
        return None
    if col in TOOL_COLUMN_TO_NAME:
        return TOOL_COLUMN_TO_NAME[col]
    # Fallback: preserve human-readable punctuation while normalizing case/spacing.
    return re.sub(r"\s+", " ", col_lower.replace("_", " ")).strip() or None


def _select_release(data_root: Path, requested: str) -> str:
    """Resolve which CATARACTS release to read from ``ground_truth.zip``."""
    if requested in _SUPPORTED_RELEASES:
        return requested

    zip_path = data_root / DATASET_FOLDER / "ground_truth.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"ground_truth.zip not found at {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())

    available = [
        release
        for release in _SUPPORTED_RELEASES
        if any(f"ground_truth/CATARACTS_{release}/" in name for name in names)
    ]
    if not available:
        raise FileNotFoundError(
            f"No supported CATARACTS release folders found in {zip_path}. "
            "Expected CATARACTS_2017 and/or CATARACTS_2020."
        )

    # Preserve the original CATARACTS 2017 benchmark when both are bundled.
    return "2017" if "2017" in available else available[0]


def _split_from_entry(entry: str, release: str) -> str | None:
    """Map archive subfolders to exported train/test splits."""
    if release == "2017":
        if "/train_gt/" in entry:
            return "train"
        if "/test_gt/" in entry:
            return "test"
        return None

    if release == "2020":
        if "/train_gt/" in entry or "/dev_gt/" in entry:
            return "train"
        if "/test_gt/" in entry:
            return "test"
        return None

    return None


def _iter_gt_csvs(data_root: Path, *, release: str):
    """Yield (split, video_id, csv_text) for the requested CATARACTS release."""
    zip_path = data_root / DATASET_FOLDER / "ground_truth.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"ground_truth.zip not found at {zip_path}")

    release_tag = f"CATARACTS_{release}"
    with zipfile.ZipFile(zip_path) as zf:
        for entry in sorted(zf.namelist()):
            if release_tag not in entry or not entry.endswith(".csv"):
                continue
            stem = Path(entry).stem  # e.g. "train01" or "test25"
            m = _VIDEO_PATTERN.match(stem)
            if not m:
                continue
            split = _split_from_entry(entry, release)
            if split is None:
                continue
            yield split, stem, zf.read(entry).decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="CATARACTS → tool_detection JSONL")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--release",
        choices=("auto", *list(_SUPPORTED_RELEASES)),
        default="auto",
        help="CATARACTS release to read from ground_truth.zip (default: auto)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Native video FPS for 1 Hz sampling (default: {DEFAULT_FPS})",
    )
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
    fps = args.fps
    fps_step = int(round(fps))
    try:
        release = _select_release(data_root, args.release)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for d in (ds_dir / "labels", ds_dir / "templates", ds_dir / "train", ds_dir / "test"):
        d.mkdir(parents=True, exist_ok=True)

    write_unless_exists(ds_dir / "labels" / f"{TASK}.txt", "\n".join(LABEL_LINES) + "\n")
    write_unless_exists(ds_dir / "templates" / f"{TASK}.txt", GOAL_TEMPLATE.strip() + "\n")

    records: dict[str, list[dict]] = {"train": [], "test": []}
    stats: dict[str, dict[str, int]] = {
        split: {"dropped_non_1hz": 0, "uncertain_excluded": 0, "missing_frame": 0}
        for split in records
    }

    try:
        csv_iter = list(_iter_gt_csvs(data_root, release=release))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for split, video_id, csv_text in csv_iter:
        st = stats[split]
        reader = csv.DictReader(io.StringIO(csv_text))

        # Build column → normalised name mapping from actual header
        fieldnames = reader.fieldnames or []
        col_to_name: dict[str, str] = {}
        for col in fieldnames:
            name = _normalise_col(col)
            if name and name in TOOL_COLUMN_TO_NAME.values():
                col_to_name[col] = name

        for row in reader:
            try:
                frame_1indexed = int(row["Frame"])
            except (KeyError, ValueError):
                continue

            # Sample at 1 Hz: keep only rows where (Frame-1) % fps_step == 0
            if (frame_1indexed - 1) % fps_step != 0:
                st["dropped_non_1hz"] += 1
                continue

            frame_id = (frame_1indexed - 1) // fps_step  # 0-based 1fps index

            # Build answer: tool columns with value == 1 (skip 0.5 uncertain)
            present: list[str] = []
            has_uncertain = False
            for col, name in col_to_name.items():
                try:
                    val = float(row[col])
                except (KeyError, ValueError):
                    continue
                if val == 1.0:
                    present.append(name)
                elif val == 0.5:
                    has_uncertain = True
            if has_uncertain:
                st["uncertain_excluded"] += 1
            answer = sorted(present)

            rel = f"{DATASET_FOLDER}/frames/{video_id}/{frame_id:06d}.jpg"
            if args.require_frames and not (out_root / rel).is_file():
                st["missing_frame"] += 1
                continue

            ts = float(frame_id)  # 1fps → timestamp_sec == frame_id
            rec_id = f"{DATASET_META}-{TASK}-{split}-{video_id}-{frame_id:06d}"
            rec = {
                "id": rec_id,
                "answer": answer,
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel,
                        "mime_type": "image/jpeg",
                        "frame_index": frame_id,
                        "timestamp_sec": round(ts, 3),
                    }
                ],
                "metadata": {
                    "dataset": DATASET_META,
                    "task": TASK,
                    "task_level": TASK_LEVEL,
                    "split": split,
                    "video_id": video_id,
                    "frame_id": frame_id,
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
            f"(release: {release}, "
            f"dropped_non_1hz: {st['dropped_non_1hz']}, "
            f"uncertain_excluded frames: {st['uncertain_excluded']}, "
            f"missing_frame: {st['missing_frame']})"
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
