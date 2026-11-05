#!/usr/bin/env python3
"""Preprocess Endoscapes2023 into unified SurgAgentGym JSONL.

Reads the Endoscapes2023 dataset (CAMMA) and produces four tasks:

  1. ``cvs_assessment`` (L3) — per-frame CVS scoring from 3-annotator average
  2. ``anatomy_localization`` (L1) — bounding-box detection of 6 anatomy/tool classes
  3. ``semantic_segmentation`` (L1) — pixel-level class masks (indexed PNG)
  4. ``instance_segmentation`` (L1) — per-instance binary masks (NPY + CSV labels)

**Split policy:** original train+val → our train; original test → our test.
Image paths preserve the original directory names (``endoscapes/raw/train/``,
``endoscapes/raw/val/``, etc.) even when the original val is merged into our train.

**Raw data layout** (expected under ``--raw-root``)::

    {raw-root}/
    ├── train/, val/, test/              # images + annotation_coco.json + annotation_ds_coco.json
    ├── train_seg/, val_seg/, test_seg/  # Seg50 subset images + annotation_coco.json
    ├── semseg/                          # semantic masks: {vid}_{frame}.png
    ├── insseg/                          # instance masks: {vid}_{frame}.npy + .csv
    ├── all_metadata.csv                 # 58813 rows, CVS scores + is_ds_keyframe
    ├── seg_label_map.txt                # 7 class names (background … tool)
    ├── {train,val,test}_vids.txt        # 120/41/40 video IDs
    └── {train,val,test}_seg_vids.txt    # 30/10/10 video IDs for Seg50

Output layout::

    {output-root}/endoscapes/{split}/{task}.jsonl
    {output-root}/endoscapes/labels/{task}.txt
    {output-root}/endoscapes/templates/{task}.txt

Usage::

    python scripts/preprocess/preprocess_endoscapes.py \\
        --raw-root data/endoscapes/raw \\
        --output-root data \\
        --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SURGERY_TYPE = "laparoscopic cholecystectomy"

# Mapping from original split dir name to our split.
# train + val → train; test → test.
_ORIG_SPLIT_TO_OURS = {"train": "train", "val": "train", "test": "test"}
_ORIG_SEG_SPLIT_TO_OURS = {"train_seg": "train", "val_seg": "train", "test_seg": "test"}

# Label spaces
ANATOMY_LABELS = [
    "cystic_plate",
    "calot_triangle",
    "cystic_artery",
    "cystic_duct",
    "gallbladder",
    "tool",
]

SEG_LABEL_MAP_FULL = [
    "background",
    "cystic_plate",
    "calot_triangle",
    "cystic_artery",
    "cystic_duct",
    "gallbladder",
    "tool",
]

CVS_LABELS = ["0.0", "0.3333333333", "0.6666666667", "1.0"]

# Allowed discrete CVS scores (3-annotator average).
_CVS_ALLOWED = [0.0, 1 / 3, 2 / 3, 1.0]


def _snap_cvs(raw: float) -> float:
    """Snap a raw CSV float to the nearest allowed CVS score."""
    best = min(_CVS_ALLOWED, key=lambda v: abs(v - raw))
    return round(best, 10)

# COCO category_id → class name (1-indexed in Endoscapes annotation_coco.json)
_COCO_CAT_ID_TO_NAME = {
    1: "cystic_plate",
    2: "calot_triangle",
    3: "cystic_artery",
    4: "cystic_duct",
    5: "gallbladder",
    6: "tool",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_vid_list(path: Path) -> list[int]:
    """Read a video-ID list file (one float-formatted int per line)."""
    vids: list[int] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                vids.append(int(float(line)))
    return vids


def _build_split_map(raw_root: Path) -> dict[int, tuple[str, str]]:
    """Return {vid_id: (our_split, orig_split_dir_name)} for the main splits."""
    result: dict[int, tuple[str, str]] = {}
    for orig in ("train", "val", "test"):
        path = raw_root / f"{orig}_vids.txt"
        if not path.exists():
            print(f"Warning: {path} not found, skipping", file=sys.stderr)
            continue
        for vid in _read_vid_list(path):
            result[vid] = (_ORIG_SPLIT_TO_OURS[orig], orig)
    return result


def _build_seg_split_map(raw_root: Path) -> dict[int, tuple[str, str]]:
    """Return {vid_id: (our_split, orig_seg_dir_name)} for Seg50 splits."""
    result: dict[int, tuple[str, str]] = {}
    for orig in ("train_seg", "val_seg", "test_seg"):
        vids_file = orig.replace("_seg", "_seg_vids.txt")
        path = raw_root / vids_file
        if not path.exists():
            # train_seg_vids.txt is a symlink; try resolving
            alt = raw_root / f"{orig.split('_')[0]}_seg_vids.txt"
            if alt.exists():
                path = alt
            else:
                print(f"Warning: {path} not found, skipping", file=sys.stderr)
                continue
        for vid in _read_vid_list(path):
            result[vid] = (_ORIG_SEG_SPLIT_TO_OURS[orig], orig)
    return result


def _parse_filename(fname: str) -> tuple[str, int]:
    """Parse '{vid}_{frame}.jpg' → (vid_str, frame_int)."""
    stem = fname.rsplit(".", 1)[0]
    parts = stem.split("_", 1)
    return parts[0], int(parts[1])


def _fmt_frame(frame: int) -> str:
    """Zero-pad frame to 6 digits for ID generation."""
    return f"{frame:06d}"


# ---------------------------------------------------------------------------
# Task 1: CVS Assessment
# ---------------------------------------------------------------------------

def build_cvs_assessment(
    raw_root: Path,
    split_map: dict[int, tuple[str, str]],
) -> dict[str, list[dict]]:
    """Build CVS assessment records from all_metadata.csv + ds_coco JSONs."""
    # Load image dimensions from annotation_ds_coco.json for each original split
    img_info: dict[int, dict] = {}  # image_id → {width, height, is_det_keyframe}
    for orig_split in ("train", "val", "test"):
        ds_path = raw_root / orig_split / "annotation_ds_coco.json"
        if not ds_path.exists():
            continue
        with ds_path.open(encoding="utf-8") as f:
            ds_coco = json.load(f)
        for img in ds_coco["images"]:
            img_info[img["id"]] = {
                "width": img["width"],
                "height": img["height"],
                "is_det_keyframe": img.get("is_det_keyframe", False),
            }

    # Read all_metadata.csv
    meta_path = raw_root / "all_metadata.csv"
    if not meta_path.exists():
        print(f"Error: {meta_path} not found", file=sys.stderr)
        sys.exit(1)

    by_split: dict[str, list[dict]] = {"train": [], "test": []}

    with meta_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["is_ds_keyframe"] != "True":
                continue

            vid = int(row["vid"])
            frame = int(row["frame"])

            if vid not in split_map:
                continue
            our_split, orig_dir = split_map[vid]

            c1 = _snap_cvs(float(row["C1"]))
            c2 = _snap_cvs(float(row["C2"]))
            c3 = _snap_cvs(float(row["C3"]))

            # Build image ID the same way as ds_coco: vid * 1_000_000 + frame
            img_id = vid * 1_000_000 + frame
            info = img_info.get(img_id, {})
            width = info.get("width")
            height = info.get("height")
            is_det_kf = info.get("is_det_keyframe", False)

            rel_path = f"endoscapes/raw/{orig_dir}/{vid}_{frame}.jpg"
            task_id = (
                f"endoscapes-cvs_assessment-{our_split}-{vid}-{_fmt_frame(frame)}"
            )

            record = {
                "id": task_id,
                "answer": {"c1": c1, "c2": c2, "c3": c3},
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel_path,
                        "mime_type": "image/jpeg",
                        "frame_index": frame,
                    }
                ],
                "metadata": {
                    "dataset": "endoscapes",
                    "task": "cvs_assessment",
                    "task_level": "L3",
                    "split": our_split,
                    "video_id": str(vid),
                    "frame_id": frame,
                    "surgery_type": SURGERY_TYPE,
                    **({"width": width, "height": height} if width else {}),
                    "is_det_keyframe": is_det_kf,
                    "is_ds_keyframe": True,
                },
            }
            by_split[our_split].append(record)

    return by_split


# ---------------------------------------------------------------------------
# Task 2: Anatomy Localization
# ---------------------------------------------------------------------------

def build_anatomy_localization(
    raw_root: Path,
) -> dict[str, list[dict]]:
    """Build anatomy localization records from annotation_coco.json files."""
    by_split: dict[str, list[dict]] = {"train": [], "test": []}

    for orig_split in ("train", "val", "test"):
        coco_path = raw_root / orig_split / "annotation_coco.json"
        if not coco_path.exists():
            continue

        with coco_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        # Build category map (should match _COCO_CAT_ID_TO_NAME but read from file)
        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}

        # Index annotations by image_id
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)

        our_split = _ORIG_SPLIT_TO_OURS[orig_split]

        for img in coco["images"]:
            if not img.get("is_det_keyframe"):
                continue

            vid_str, frame = _parse_filename(img["file_name"])
            vid = int(vid_str)
            w_img = img["width"]
            h_img = img["height"]

            # Normalize bboxes
            boxes: list[dict] = []
            for ann in anns_by_img.get(img["id"], []):
                bx, by, bw, bh = ann["bbox"]
                label = cat_map.get(ann["category_id"], f"class_{ann['category_id']}")
                boxes.append({
                    "instrument": label,
                    "x1": round(bx / w_img, 6),
                    "y1": round(by / h_img, 6),
                    "w": round(bw / w_img, 6),
                    "h": round(bh / h_img, 6),
                })

            rel_path = f"endoscapes/raw/{orig_split}/{vid}_{frame}.jpg"
            task_id = (
                f"endoscapes-anatomy_localization-{our_split}-{vid}-{_fmt_frame(frame)}"
            )

            record = {
                "id": task_id,
                "answer": boxes,
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel_path,
                        "mime_type": "image/jpeg",
                        "frame_index": frame,
                    }
                ],
                "metadata": {
                    "dataset": "endoscapes",
                    "task": "anatomy_localization",
                    "task_level": "L1",
                    "split": our_split,
                    "video_id": str(vid),
                    "frame_id": frame,
                    "surgery_type": SURGERY_TYPE,
                    "width": w_img,
                    "height": h_img,
                    "n_instances": len(boxes),
                    "is_det_keyframe": True,
                },
            }
            by_split[our_split].append(record)

    return by_split


# ---------------------------------------------------------------------------
# Task 3: Semantic Segmentation
# ---------------------------------------------------------------------------

def _read_seg_label_map(raw_root: Path) -> dict[int, str]:
    """Read seg_label_map.txt → {0: 'background', 1: 'cystic_plate', ...}."""
    path = raw_root / "seg_label_map.txt"
    if not path.exists():
        print(f"Error: {path} not found", file=sys.stderr)
        sys.exit(1)
    label_map: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            name = line.strip()
            if name:
                label_map[idx] = name
    return label_map


def build_semantic_segmentation(
    raw_root: Path,
    label_map: dict[int, str],
) -> dict[str, list[dict]]:
    """Build semantic segmentation records from seg directories + semseg masks."""
    by_split: dict[str, list[dict]] = {"train": [], "test": []}
    semseg_dir = raw_root / "semseg"

    # Build label_values dict including ignore marker
    label_values = {str(k): v for k, v in label_map.items()}
    label_values["255"] = "ignore"

    for orig_seg_split in ("train_seg", "val_seg", "test_seg"):
        coco_path = raw_root / orig_seg_split / "annotation_coco.json"
        if not coco_path.exists():
            continue

        our_split = _ORIG_SEG_SPLIT_TO_OURS[orig_seg_split]

        with coco_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        for img in coco["images"]:
            vid_str, frame = _parse_filename(img["file_name"])
            vid = int(vid_str)

            mask_path = semseg_dir / f"{vid}_{frame}.png"
            if not mask_path.exists():
                continue

            rel_img = f"endoscapes/raw/{orig_seg_split}/{vid}_{frame}.jpg"
            rel_mask = f"endoscapes/raw/semseg/{vid}_{frame}.png"
            task_id = (
                f"endoscapes-semantic_segmentation-{our_split}-{vid}-{_fmt_frame(frame)}"
            )

            record = {
                "id": task_id,
                "answer": {
                    "mask_path": rel_mask,
                    "mask_encoding": "indexed_png",
                    "label_values": label_values,
                },
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel_img,
                        "mime_type": "image/jpeg",
                        "frame_index": frame,
                    }
                ],
                "metadata": {
                    "dataset": "endoscapes",
                    "task": "semantic_segmentation",
                    "task_level": "L1",
                    "split": our_split,
                    "video_id": str(vid),
                    "frame_id": frame,
                    "surgery_type": SURGERY_TYPE,
                    "source_split": orig_seg_split,
                },
            }
            by_split[our_split].append(record)

    return by_split


# ---------------------------------------------------------------------------
# Task 4: Instance Segmentation
# ---------------------------------------------------------------------------

def _read_instance_labels(csv_path: Path, label_map: dict[int, str]) -> list[str]:
    """Read an insseg CSV (one class_id per line) and convert to label names."""
    labels: list[str] = []
    with csv_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id = int(float(line))
            labels.append(label_map.get(class_id, f"class_{class_id}"))
    return labels


def build_instance_segmentation(
    raw_root: Path,
    label_map: dict[int, str],
) -> dict[str, list[dict]]:
    """Build instance segmentation records from seg directories + insseg masks."""
    by_split: dict[str, list[dict]] = {"train": [], "test": []}
    insseg_dir = raw_root / "insseg"

    for orig_seg_split in ("train_seg", "val_seg", "test_seg"):
        coco_path = raw_root / orig_seg_split / "annotation_coco.json"
        if not coco_path.exists():
            continue

        our_split = _ORIG_SEG_SPLIT_TO_OURS[orig_seg_split]

        with coco_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        for img in coco["images"]:
            vid_str, frame = _parse_filename(img["file_name"])
            vid = int(vid_str)

            npy_path = insseg_dir / f"{vid}_{frame}.npy"
            csv_path = insseg_dir / f"{vid}_{frame}.csv"
            if not npy_path.exists() or not csv_path.exists():
                continue

            instance_labels = _read_instance_labels(csv_path, label_map)

            rel_img = f"endoscapes/raw/{orig_seg_split}/{vid}_{frame}.jpg"
            rel_npy = f"endoscapes/raw/insseg/{vid}_{frame}.npy"
            rel_csv = f"endoscapes/raw/insseg/{vid}_{frame}.csv"
            task_id = (
                f"endoscapes-instance_segmentation-{our_split}-{vid}-{_fmt_frame(frame)}"
            )

            record = {
                "id": task_id,
                "answer": {
                    "instance_mask_path": rel_npy,
                    "instance_labels": instance_labels,
                    "instance_label_path": rel_csv,
                },
                "media": [
                    {
                        "kind": "image",
                        "role": "primary",
                        "path": rel_img,
                        "mime_type": "image/jpeg",
                        "frame_index": frame,
                    }
                ],
                "metadata": {
                    "dataset": "endoscapes",
                    "task": "instance_segmentation",
                    "task_level": "L1",
                    "split": our_split,
                    "video_id": str(vid),
                    "frame_id": frame,
                    "surgery_type": SURGERY_TYPE,
                    "source_split": orig_seg_split,
                    "instance_count": len(instance_labels),
                },
            }
            by_split[our_split].append(record)

    return by_split


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_debug_jsonl(records: list[dict], path: Path, n: int = 5) -> None:
    """Write a small debug subset: up to *n* records with distinct answer keys."""
    seen: set[str] = set()
    picks: list[dict] = []
    for r in records:
        key = json.dumps(r.get("answer"), sort_keys=True)
        if key not in seen:
            seen.add(key)
            picks.append(r)
        if len(picks) >= n:
            break
    _write_jsonl(picks, path)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, str] = {
    "cvs_assessment": (
        "This frame is from {surgery_type} during the critical-view-of-safety "
        "region of interest. Rate each CVS criterion as one of {labels}.\n\n"
        "Key mapping:\n"
        "- c1 = two structures (cystic duct and cystic artery clearly connecting to gallbladder)\n"
        "- c2 = cystic plate (lower third of cystic plate clearly visible)\n"
        "- c3 = hepatocystic triangle (cleared of fat and fibrous tissue)\n\n"
        "Scores represent the average of 3 expert annotators:\n"
        "- 0.0: criterion not achieved\n"
        "- 0.3333333333: one of three annotators scored it as achieved\n"
        "- 0.6666666667: two of three annotators scored it as achieved\n"
        "- 1.0: all three annotators agree the criterion is achieved\n\n"
        "Respond with a JSON object: {\"c1\": <score>, \"c2\": <score>, \"c3\": <score>}.\n"
        "Each value must be one of the allowed scores above.\n"
    ),
    "anatomy_localization": (
        "This frame is from {surgery_type}. Locate all visible anatomy or tool "
        "regions from: {labels}.\n\n"
        "Return a JSON list where each item is:\n"
        "  {\"instrument\": \"<label>\", \"x1\": <0-1>, \"y1\": <0-1>, "
        "\"w\": <0-1>, \"h\": <0-1>}\n\n"
        "Coordinates are normalized to [0, 1] relative to image width and height.\n"
        "If none are visible, return an empty list [].\n"
    ),
    "semantic_segmentation": (
        "This frame is from {surgery_type}. Predict a full semantic segmentation "
        "mask over these classes: {labels}.\n\n"
        "Use the segment tool to identify each anatomical structure and tool region.\n"
        "The result should be an indexed mask where each pixel value corresponds "
        "to a class ID following the label order in the task label file.\n"
        "Pixels that cannot be classified should be marked as 255 (ignore).\n"
    ),
    "instance_segmentation": (
        "This frame is from {surgery_type}. Predict instance segmentation for all "
        "visible anatomy and tool regions from: {labels}.\n\n"
        "Use the segment tool to produce a per-instance binary mask for each detected object.\n"
        "Multiple instances of the same class (e.g. two tools) should have separate masks.\n"
        "Return the instance mask and a label list mapping each mask channel to a class name.\n"
    ),
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Endoscapes2023 → SurgAgentGym JSONL"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/endoscapes/raw"),
        help="Root of raw Endoscapes2023 data (default: data/endoscapes/raw)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output root containing endoscapes/ folder (default: data)",
    )
    parser.add_argument(
        "--write-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write labels/*.txt (default: true)",
    )
    parser.add_argument(
        "--write-templates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write templates/*.txt (default: true)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write *_debug.jsonl for the test split",
    )
    args = parser.parse_args()

    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    dataset_dir = output_root / "endoscapes"

    if not raw_root.exists():
        print(f"Error: raw root not found: {raw_root}", file=sys.stderr)
        sys.exit(1)

    # ---- Load mappings ----
    split_map = _build_split_map(raw_root)
    seg_split_map = _build_seg_split_map(raw_root)
    label_map = _read_seg_label_map(raw_root)

    print(f"Split map: {sum(1 for v in split_map.values() if v[0] == 'train')} train, "
          f"{sum(1 for v in split_map.values() if v[0] == 'test')} test videos")
    print(f"Seg split map: {sum(1 for v in seg_split_map.values() if v[0] == 'train')} train, "
          f"{sum(1 for v in seg_split_map.values() if v[0] == 'test')} test seg videos")

    # ---- Build tasks ----
    print("\nBuilding cvs_assessment...")
    cvs = build_cvs_assessment(raw_root, split_map)

    print("Building anatomy_localization...")
    anatomy = build_anatomy_localization(raw_root)

    print("Building semantic_segmentation...")
    semseg = build_semantic_segmentation(raw_root, label_map)

    print("Building instance_segmentation...")
    insseg = build_instance_segmentation(raw_root, label_map)

    # ---- Write labels ----
    if args.write_labels:
        labels_dir = dataset_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

        label_files = {
            "cvs_assessment.txt": CVS_LABELS,
            "anatomy_localization.txt": ANATOMY_LABELS,
            "semantic_segmentation.txt": SEG_LABEL_MAP_FULL,
            "instance_segmentation.txt": ANATOMY_LABELS,  # no background
        }
        for fname, labels in label_files.items():
            p = labels_dir / fname
            p.write_text("\n".join(labels) + "\n", encoding="utf-8")
            print(f"Wrote {p.relative_to(output_root)}")

    # ---- Write templates ----
    if args.write_templates:
        templates_dir = dataset_dir / "templates"
        templates_dir.mkdir(parents=True, exist_ok=True)

        for task_name, tpl_text in _TEMPLATES.items():
            p = templates_dir / f"{task_name}.txt"
            p.write_text(tpl_text, encoding="utf-8")
            print(f"Wrote {p.relative_to(output_root)}")

    # ---- Write JSONL ----
    all_tasks = {
        "cvs_assessment": cvs,
        "anatomy_localization": anatomy,
        "semantic_segmentation": semseg,
        "instance_segmentation": insseg,
    }

    for task_name, by_split in all_tasks.items():
        for split in ("train", "test"):
            records = by_split.get(split, [])
            out_path = dataset_dir / split / f"{task_name}.jsonl"
            _write_jsonl(records, out_path)
            print(f"Wrote {out_path.relative_to(output_root)}: {len(records)} records")

            if args.debug and split == "test" and records:
                debug_path = dataset_dir / split / f"{task_name}_debug.jsonl"
                _write_debug_jsonl(records, debug_path)
                print(f"Wrote {debug_path.relative_to(output_root)}: debug subset")

    # ---- Summary ----
    print("\nSummary:")
    for task_name, by_split in all_tasks.items():
        train_n = len(by_split.get("train", []))
        test_n = len(by_split.get("test", []))
        print(f"  {task_name}: train={train_n}, test={test_n}")


if __name__ == "__main__":
    main()
