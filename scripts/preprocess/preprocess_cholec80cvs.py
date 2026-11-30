#!/usr/bin/env python3
"""Build unified JSONL for Cholec80-CVS critical-view-of-safety (CVS) assessment.

Reads annotation rows from cholec80-CVS.xlsx (or path you pass) and writes:

  {output_root}/cholec80-CVS/train/cvs_assessment.jsonl
  {output_root}/cholec80-CVS/test/cvs_assessment.jsonl

Assumes **one JPEG per calendar second** at **25 fps source naming**: the file stem is
``25 * second_index`` (0-based second from video start), e.g.::

  {frames_root}/video01/frame_000000.jpg  # second 0 (first second)
  {frames_root}/video01/frame_000025.jpg  # second 1
  {frames_root}/video01/frame_000050.jpg  # second 2

So stems are always multiples of ``--video-fps`` (default 25).

Split policy (CAMMA overlap-adjusted; see https://github.com/CAMMA-public/camma_dataset_overlaps):

  - Train: train_adjusted (36 videos) + val_adjusted (7 videos) = 43 videos
  - Test:  test_adjusted (15 videos)

Goal text is not stored in JSONL; use templates/cvs_assessment.txt + DataLoader.

Usage::

    python scripts/preprocess/preprocess_cholec80cvs.py \\
        --xlsx path/to/cholec80-CVS.xlsx \\
        --output-root data \\
        --frames-root data/cholec80/frames

Each JSONL row stores ``answer`` as ``{{"c1", "c2", "c3"}}`` with integer values in
``{{0, 1, 2}}`` (Sanford–Strasberg rubric per criterion), following the paper order:
``two_structures``, ``cystic_plate``, ``hepatocystic_triangle`` (clamped to 0–2).

Optional: ``--write-labels`` (default on) writes labels/cvs_assessment.txt with
allowed scores ``0``, ``1``, ``2``.

**Media in JSONL** only lists the **interval endpoints** (one frame if start==end,
otherwise start and end). Relative paths use the default prefix ``cholec80/frames/``
so JPEGs sit under ``{output_root}/cholec80/frames/videoXX/``, **shared** with the
non-CVS Cholec80 dataset (avoid duplicating ``cholec80-CVS/frames``). Each row sets
``context.expand_interval_media: true`` so ``load_tasks_from_jsonl`` expands to every
1 Hz second in ``[interval_start_sec, interval_end_sec]`` (see ``--video-fps`` for stems).
The same flag works for other datasets that share this compact JSONL pattern.

By default, rows are written even when JPEGs are missing. Use ``--require-frames``
after extraction to skip a row if **any** second in the annotated interval has a
missing JPEG under ``--frames-root``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

# OOXML spreadsheet namespace
_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for c in letters.upper():
        idx = idx * 26 + (ord(c) - ord("A") + 1)
    return idx - 1


def _parse_cell_ref(ref: str) -> tuple[int, int]:
    """Return (col_idx 0-based, row 1-based)."""
    m = re.match(r"^([A-Z]+)(\d+)$", ref.upper())
    if not m:
        raise ValueError(f"Bad cell ref: {ref}")
    return _col_letters_to_index(m.group(1)), int(m.group(2))


def _cell_value(cell: ET.Element) -> str | int | float | None:
    t = cell.get("t")
    if t == "inlineStr":
        is_ = cell.find("main:is", _NS)
        if is_ is None:
            return None
        parts: list[str] = []
        for te in is_.findall(".//main:t", _NS):
            if te.text:
                parts.append(te.text)
        return "".join(parts) if parts else None
    if t == "n" or t is None:
        v = cell.find("main:v", _NS)
        if v is None or v.text is None:
            return None
        s = v.text.strip()
        if "." in s:
            return float(s)
        return int(s)
    # fallback: try v
    v = cell.find("main:v", _NS)
    if v is not None and v.text is not None:
        s = v.text.strip()
        return float(s) if "." in s else int(s)
    return None


def read_xlsx_sheet_rows(xlsx_path: Path, sheet_path: str = "xl/worksheets/sheet1.xml") -> list[dict[str, str | int | float | None]]:
    """Return list of row dicts; first Excel row becomes keys."""
    with zipfile.ZipFile(xlsx_path) as zf:
        root = ET.fromstring(zf.read(sheet_path))

    rows_out: list[dict[str, str | int | float | None]] = []
    header: dict[int, str] | None = None

    for row_el in root.findall(".//main:sheetData/main:row", _NS):
        row_idx = int(row_el.get("r", "0"))
        by_col: dict[int, object | None] = {}
        for c in row_el.findall("main:c", _NS):
            ref = c.get("r")
            if not ref:
                continue
            col_idx, _ = _parse_cell_ref(ref)
            by_col[col_idx] = _cell_value(c)

        if header is None:
            header = {i: str(by_col[i]) for i in sorted(by_col)}
            continue

        d: dict[str, str | int | float | None] = {}
        for col_idx, key in header.items():
            d[key] = by_col.get(col_idx)
        rows_out.append(d)

    return rows_out


# CAMMA overlap-adjusted split (https://github.com/CAMMA-public/camma_dataset_overlaps).
# train_adjusted + val_adjusted merged into a single train split.
_TRAIN_VIDEOS = frozenset((
    1, 2, 3, 4, 5, 7, 8, 9, 11, 12,
    13, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 33, 34,
    35, 36, 37, 38, 39, 40,
    41, 43, 44, 45, 46, 47, 48,
))
_TEST_VIDEOS = frozenset((51, 53, 54, 55, 58, 59, 61, 63, 64, 69, 73, 74, 76, 77, 80))


def split_for_video(video_id: int) -> str | None:
    if video_id in _TRAIN_VIDEOS:
        return "train"
    if video_id in _TEST_VIDEOS:
        return "test"
    return None


def clamp_score_0_2(raw: object) -> int:
    """Map spreadsheet scores to integer rubric {0, 1, 2} per Cholec80-CVS / Sanford–Strasberg."""
    try:
        v = int(round(float(raw or 0)))
    except (TypeError, ValueError):
        v = 0
    return max(0, min(2, v))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cholec80-CVS xlsx → train/test JSONL")
    parser.add_argument("--xlsx", type=Path, required=True, help="Path to cholec80-CVS.xlsx")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Directory containing dataset folder cholec80-CVS (default: data)",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="Root with videoXX/frame_*.jpg (default: output-root/cholec80/frames; shared with cholec80)",
    )
    parser.add_argument(
        "--path-prefix",
        type=str,
        default="cholec80/frames",
        help="Prefix for relative media paths in JSONL (default: cholec80/frames; shared with cholec80)",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=25,
        help=(
            "Source video FPS used in frame filenames: second s maps to frame_{s*fps:06d}.jpg "
            "(default: 25, stems 0,25,50,...)"
        ),
    )
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help=(
            "Skip rows if any JPEG for seconds in [interval_start_sec, interval_end_sec] "
            "is missing under --frames-root. Default: write all rows anyway "
            "(use when you have no frames yet)."
        ),
    )
    parser.add_argument(
        "--write-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write labels/cvs_assessment.txt with rubric scores 0, 1, 2 (default: true)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also write cvs_assessment_debug.jsonl for the test split only",
    )
    args = parser.parse_args()

    xlsx_path = args.xlsx.resolve()
    output_root = args.output_root.resolve()
    frames_root = (
        args.frames_root.resolve()
        if args.frames_root
        else (output_root / "cholec80" / "frames")
    )
    dataset_dir = output_root / "cholec80-CVS"
    prefix = args.path_prefix.strip().rstrip("/")

    if not xlsx_path.exists():
        print(f"Error: xlsx not found: {xlsx_path}", file=sys.stderr)
        sys.exit(1)

    rows = read_xlsx_sheet_rows(xlsx_path)
    if not rows:
        print("Error: no data rows in sheet", file=sys.stderr)
        sys.exit(1)

    # Expected columns from cholec80-CVS.xlsx
    keys = [k for k in rows[0]]
    required = {
        "video",
        "critical_view",
        "initial_minute",
        "initial_second",
        "final_minute",
        "final_second",
        "two_structures",
        "cystic_plate",
        "hepatocystic_triangle",
        "Total",
    }
    missing = required - set(keys)
    if missing:
        print(f"Error: xlsx missing columns {sorted(missing)}; found {keys}", file=sys.stderr)
        sys.exit(1)

    by_split: dict[str, list[dict]] = {"train": [], "test": []}
    skipped_split = 0
    skipped_missing_frame = 0

    for i, row in enumerate(rows):
        vid = row["video"]
        if vid is None:
            continue
        video_id = int(vid)
        sp = split_for_video(video_id)
        if sp is None:
            skipped_split += 1
            continue

        im = int(row["initial_minute"] or 0)
        isec = int(row["initial_second"] or 0)
        fm = int(row["final_minute"] or 0)
        fsec = int(row["final_second"] or 0)
        t0 = im * 60 + isec
        t1 = fm * 60 + fsec
        if t1 < t0:
            t0, t1 = t1, t0
        video_name = f"video{video_id:02d}"
        fps = max(1, args.video_fps)

        skip_row_missing_frame = False
        if args.require_frames:
            for s in range(t0, t1 + 1):
                stem = s * fps
                abs_frame = frames_root / video_name / f"frame_{stem:06d}.jpg"
                if not abs_frame.exists():
                    skipped_missing_frame += 1
                    skip_row_missing_frame = True
                    break
            if skip_row_missing_frame:
                continue

        seconds_list = [t0] if t0 == t1 else [t0, t1]
        media: list[dict] = []
        for idx, s in enumerate(seconds_list):
            stem = s * fps
            rel_path = f"{prefix}/{video_name}/frame_{stem:06d}.jpg"
            if t0 == t1:
                role = "primary"
            elif idx == 0:
                role = "interval_start"
            else:
                role = "interval_end"
            media.append(
                {
                    "kind": "image",
                    "role": role,
                    "path": rel_path,
                    "mime_type": "image/jpeg",
                    "frame_index": stem,
                    "second_index": s,
                    "timestamp_sec": float(s),
                }
            )

        total_raw = row.get("Total")
        total_val: int | None
        if total_raw is not None:
            try:
                total_val = int(round(float(total_raw)))
            except (TypeError, ValueError):
                total_val = None
        else:
            total_val = None

        ts = int(row["two_structures"] or 0)
        cp = int(row["cystic_plate"] or 0)
        hp = int(row["hepatocystic_triangle"] or 0)
        answer = {
            "c1": clamp_score_0_2(ts),  # two_structures
            "c2": clamp_score_0_2(cp),  # cystic plate
            "c3": clamp_score_0_2(hp),  # hepatocystic triangle
        }

        suf = f"t{t0}-{t1}"
        task_id = f"cholec80-CVS-cvs_assessment-{sp}-{video_name}-{suf}"

        record = {
            "id": task_id,
            "answer": answer,
            "media": media,
            "metadata": {
                "dataset": "cholec80-CVS",
                "task": "cvs_assessment",
                "task_level": "L3",
                "split": sp,
                "video_id": video_name,
                "surgery_type": "laparoscopic cholecystectomy",
                "critical_view": int(row["critical_view"] or 0),
                "two_structures": int(row["two_structures"] or 0),
                "cystic_plate": int(row["cystic_plate"] or 0),
                "hepatocystic_triangle": int(row["hepatocystic_triangle"] or 0),
                # 1-based source xlsx row (assuming row 1 = header; first data row = 2).
                "excel_row": i + 2,
                "interval_start_sec": t0,
                "interval_end_sec": t1,
                "video_fps": fps,
                "expand_interval_media": True,
                **({"total": total_val} if total_val is not None else {}),
            },
        }
        by_split[sp].append(record)

    dataset_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = dataset_dir / "labels"
    templates_dir = dataset_dir / "templates"
    labels_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)

    if args.write_labels:
        labels_path = labels_dir / "cvs_assessment.txt"
        write_unless_exists(labels_path, "0\n1\n2\n")
        print(f"Wrote {labels_path.relative_to(output_root)}")

    tpl = templates_dir / "cvs_assessment.txt"
    if not tpl.exists():
        tpl.write_text(
            (
                "You are given one or more images in time order from the same interval during {surgery_type}. "
                "Assess Strasberg's Critical View of Safety (CVS) for this interval using all provided images jointly.\n\n"
                "Key mapping:\n"
                "- c1 = two structures\n"
                "- c2 = cystic plate\n"
                "- c3 = hepatocystic triangle\n\n"
                "Score each criterion independently using this rubric:\n\n"
                "c1 (two structures)\n"
                "2: Exactly two structures can immediately and clearly be seen connecting to the gallbladder.\n"
                "1: Two structures are visible, but overlap or technical issues reduce clarity.\n"
                "0: Two separate structures cannot be confirmed, or more or fewer than two structures are visible.\n\n"
                "c2 (cystic plate)\n"
                "2: The cystic plate is clearly visible to approximately its lower one third.\n"
                "1: The cystic plate is visible but incompletely exposed or not optimally seen.\n"
                "0: The cystic plate is not visible, or more dissection is needed.\n\n"
                "c3 (hepatocystic triangle)\n"
                "2: The hepatocystic triangle is cleared of tissue so the cystic structures are clearly visible and no other structures remain in the triangle.\n"
                "1: Much of the triangle is visible, but incomplete dissection or technical issues reduce certainty.\n"
                "0: Tissue or technical issues obscure the triangle so clearance cannot be confirmed.\n\n"
                "Allowed integer values:\n"
                "{labels}\n\n"
                "Rules:\n"
                "- Use all provided images together to judge the interval.\n"
                "- Base the scores only on visible evidence in the provided interval.\n"
                "- If visibility is insufficient, use the lower score rather than infer unseen anatomy.\n"
                "- Do not output a total score, a separate CVS yes/no flag, explanations, markdown, or extra keys.\n\n"
                "Use exactly these integer score keys: c1, c2, c3.\n"
                "Each value must be one of the allowed integer scores above.\n"
                "Assign each score independently from the current interval; any example numbers shown elsewhere are illustrative only and should not be copied.\n"
            ),
            encoding="utf-8",
        )
        print(f"Wrote default template {tpl.relative_to(output_root)}")

    for sp in ("train", "test"):
        out_file = dataset_dir / sp / "cvs_assessment.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            for rec in by_split[sp]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {out_file.relative_to(output_root)}: {len(by_split[sp])} records")

        if args.debug and sp == "test" and by_split[sp]:
            seen: set = set()
            picks: list[dict] = []
            for r in by_split[sp]:
                key = json.dumps(r.get("answer"), sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    picks.append(r)
                if len(picks) >= 5:
                    break
            debug_file = dataset_dir / sp / "cvs_assessment_debug.jsonl"
            with debug_file.open("w", encoding="utf-8") as f:
                for r in picks:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Wrote {debug_file.relative_to(output_root)}: {len(picks)} records (debug)")

    print(
        f"Done. Skipped {skipped_split} rows (videos not in adjusted train/test sets). "
        f"Skipped {skipped_missing_frame} rows (missing frames)."
    )


if __name__ == "__main__":
    main()
