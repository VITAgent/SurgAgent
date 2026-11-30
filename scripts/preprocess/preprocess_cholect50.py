#!/usr/bin/env python3
"""Preprocess CholecT50 raw data into unified JSONL format.

Uses surgagent.datasets.cholect50.load_cholect50_tasks for all task logic (annotation
parsing, TaskInstance building). This script adds: label/template export, aggregation
for multi-instance tasks (triplet_detection, tool_localization), path prefix, and
JSONL serialization.

Output: {output_root}/cholect50/{split}/{task}.jsonl

Usage: --source <raw_root> --output-root <out> [--path-prefix cholect50/videos]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from surgagent.benchmark.base import TaskInstance
from surgagent.datasets.cholect50 import load_cholect50_tasks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

TASKS = ["tool_detection", "phase_recognition", "triplet_detection", "tool_localization"]
SPLITS = ["train", "test"]


def _load_categories(source: Path) -> dict | None:
    """Load categories from first annotation file."""
    for subdir in ("labels", "annotations"):
        ann_dir = source / subdir
        if not ann_dir.is_dir():
            continue
        for p in sorted(ann_dir.glob("VID*.json")):
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            cats = data.get("categories", {})
            # Normalize phase names: raw annotations use hyphens; use spaces for
            # consistency with other datasets (e.g. HeiChole).
            if "phase" in cats:
                cats["phase"] = {k: v.replace("-", " ") for k, v in cats["phase"].items()}
            return cats
    return None


def _export_label_spaces(source: Path, output_root: Path, dataset_name: str) -> None:
    """Extract categories from first annotation file, write to {output_root}/{dataset}/labels/{task}.txt"""
    categories = _load_categories(source)
    if not categories:
        print("  Warning: no annotation file found, skipping label space export")
        return

    labels_dir = output_root / dataset_name / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    task_to_cat = {
        "tool_detection": "instrument",
        "phase_recognition": "phase",
        "triplet_detection": "triplet",
    }
    for task, cat_key in task_to_cat.items():
        if cat_key not in categories:
            continue
        cat = categories[cat_key]
        labels = [cat[k] for k in sorted(cat.keys(), key=lambda x: int(x) if x.isdigit() else x)]
        out_file = labels_dir / f"{task}.txt"
        write_unless_exists(out_file, "\n".join(labels))
        print(f"  Wrote {out_file.relative_to(output_root)}: {len(labels)} labels")

    # tool_localization: instrument list (same as tool_detection) for aggregated format
    if "instrument" in categories:
        inst_cat = categories["instrument"]
        tool_loc_labels = [inst_cat[k] for k in sorted(inst_cat.keys(), key=lambda x: int(x) if x.isdigit() else x)]
        write_unless_exists(labels_dir / "tool_localization.txt", "\n".join(tool_loc_labels))
        print(f"  Wrote {labels_dir.relative_to(output_root)}/tool_localization.txt: {len(tool_loc_labels)} instruments")

    # triplet_detection: export instruments, verbs, targets in one file
    if all(k in categories for k in ("instrument", "verb", "target")):
        lines = []
        for key, section in (("instrument", "instruments"), ("verb", "verbs"), ("target", "targets")):
            cat = categories[key]
            items = [cat[k] for k in sorted(cat.keys(), key=lambda x: int(x) if x.isdigit() else x)]
            if key in {"verb", "target"}:
                items = [item for item in items if not item.startswith("null_")]
            lines.append(f"[{section}]")
            lines.extend(items)
            lines.append("")
        out_file = labels_dir / "triplet_detection_label_space.txt"
        out_file.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        print(f"  Wrote {out_file.relative_to(output_root)}: instruments, verbs, targets")


GOAL_TEMPLATES = {
    "tool_detection": (
        "This frame was captured during {surgery_type}. "
        "Identify every distinct surgical instrument type visible in this frame. "
        "Multiple visible instances may belong to the same type, but list each visible type only once. "
        "Choose labels only from the following list:\n"
        "{labels}\n"
        "Use the label text exactly as written. "
        "If no instrument is visible, the answer should contain no labels."
    ),
    "phase_recognition": (
        "This frame was captured during {surgery_type}. "
        "What is the current surgical phase shown in this frame? "
        "Reply with exactly one label copied verbatim from the following list:\n"
        "{labels}\n"
        "Use the label text exactly as written."
    ),
    "tool_localization": (
        "This frame was captured during {surgery_type}. "
        "Locate every visible surgical instrument instance in this frame. "
        "There may be one or multiple visible instances, including multiple instances of the same instrument type. "
        "Choose instrument labels only from the following list:\n"
        "{labels}\n"
        "For each visible instance, provide the instrument label and its normalized x1, y1, w, and h values. "
        "Here, x1 and y1 are the top-left corner, and w and h are the box width and height. "
        "Use the instrument label text exactly as written. "
        "Infer coordinates from the current image; any example numbers shown elsewhere are illustrative only and should not be copied. "
        "If no instrument is visible, the answer should contain no detections."
    ),
}


def _build_triplet_detection_template() -> str:
    """Goal template: task description + label space + semantic field guidance."""
    return (
        "This frame was captured during {surgery_type}. "
        "Identify every distinct surgical action triplet visible in this frame. "
        "Each action triplet describes one surgical interaction: which instrument is acting, what action it performs, and what target it acts on. "
        "Each triplet must use one instrument, one verb, and one target from the label lists below. "
        "A frame may contain one or multiple distinct triplets.\n\n"
        "**Label space:**\n"
        "Instruments:\n{instruments}\n"
        "Verbs:\n{verbs}\n"
        "Targets:\n{targets}\n\n"
        "Use the label text exactly as written for instrument, verb, and target. "
        "List each distinct triplet only once, even if it appears multiple times in the frame. "
        "If no valid triplet is visible, the answer should contain no triplets."
    )


def _export_goal_templates(output_root: Path, dataset_name: str) -> None:
    """Export goal templates to {output_root}/{dataset}/templates/{task}.txt"""
    templates_dir = output_root / dataset_name / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    for task, tpl in GOAL_TEMPLATES.items():
        write_unless_exists(templates_dir / f"{task}.txt", tpl)

    # triplet_detection: goal + label space + output format
    write_unless_exists(templates_dir / "triplet_detection.txt", _build_triplet_detection_template())

    print(f"  Wrote {templates_dir.relative_to(output_root)}/: templates for all tasks")


def _group_tasks_by_frame(tasks: list) -> dict[tuple[str, str], list]:
    """Group tasks by (video_id, frame_id). ID format: ...-{video_id}-{frame_id}[-vec_idx]."""
    groups: dict[tuple[str, str], list] = {}
    for t in tasks:
        parts = t.id.rsplit("-", 1)
        base_id = parts[0] if len(parts) == 2 and parts[1].isdigit() else t.id
        segs = base_id.split("-")
        key = (segs[-2], segs[-1]) if len(segs) >= 5 else (base_id, base_id)
        groups.setdefault(key, []).append(t)
    return groups


def _aggregate_triplet_tasks(tasks: list) -> list:
    """Merge multi-instance triplet_detection (cholect50.py) into one task per frame."""
    if not tasks:
        return []

    groups = _group_tasks_by_frame(tasks)
    aggregated: list[TaskInstance] = []
    for (video_id, frame_id), group in groups.items():
        first = group[0]
        raw_answers = [t.answer for t in group if t.answer]
        # Deduplicate identical triplets per frame to match the standard frame-level
        # multi-label formulation used by existing CholecT50 recognition methods.
        merged_answer = list(dict.fromkeys(
            f"<{a.replace(',', ', ')}>" for a in raw_answers
        )) if raw_answers else []

        # New id without vec_idx
        new_id = f"cholect50-triplet_detection-{first.metadata.get('split', 'val')}-{video_id}-{frame_id}"
        ctx = {k: v for k, v in first.data.get("context", {}).items() if k not in _CONTEXT_STRIP_KEYS}
        meta = dict(first.metadata)
        meta.pop("vec_idx", None)

        aggregated.append(TaskInstance(
            id=new_id,
            data={
                "goal": first.data.get("goal", ""),
                "answer": merged_answer,  # list: ["<grasper, grasp, gallbladder>", ...]
                "frame_rate": first.data.get("frame_rate", 1.0),
                "media": first.data["media"],
                "context": ctx,
            },
            metadata=meta,
        ))
    return aggregated


def _aggregate_tool_localization_tasks(tasks: list) -> list:
    """Merge multi-instance tool_localization (cholect50.py) into one task per frame."""
    if not tasks:
        return []

    groups = _group_tasks_by_frame(tasks)
    aggregated: list[TaskInstance] = []
    for (video_id, frame_id), group in groups.items():
        first = group[0]
        # Each t.answer is a one-box list [{instrument, x1, y1, w, h}] (older
        # loader versions returned a bare {x1, y1, w, h} dict); merge all boxes.
        merged_answer = []
        for t in group:
            boxes = t.answer if isinstance(t.answer, list) else [t.answer]
            for box in boxes:
                if not box or not isinstance(box, dict):
                    continue
                merged_answer.append({
                    "instrument": box.get("instrument") or t.metadata.get("instrument", ""),
                    "x1": box.get("x1"),
                    "y1": box.get("y1"),
                    "w": box.get("w"),
                    "h": box.get("h"),
                })

        new_id = f"cholect50-tool_localization-{first.metadata.get('split', 'val')}-{video_id}-{frame_id}"
        ctx = {k: v for k, v in first.data.get("context", {}).items() if k not in _CONTEXT_STRIP_KEYS}
        meta = dict(first.metadata)
        meta.pop("vec_idx", None)

        aggregated.append(TaskInstance(
            id=new_id,
            data={
                "goal": "",  # Filled from template at load time
                "answer": merged_answer,  # list: [{"instrument": "grasper", "x1": ..., ...}, ...]
                "frame_rate": first.data.get("frame_rate", 1.0),
                "media": first.data["media"],
                "context": ctx,
            },
            metadata=meta,
        ))
    return aggregated


def _source_for_task(task: str, split_source: Path) -> Path:
    """Route tool_localization to challenge-val package when available."""
    if task != "tool_localization":
        return split_source
    # Typical layout:
    #   data/cholect50
    #   data/cholect50-challenge-val
    challenge_val = split_source.parent / "cholect50-challenge-val"
    if challenge_val.is_dir():
        return challenge_val
    return split_source


_CONTEXT_STRIP_KEYS = frozenset({
    "surgery_type", "label_space", "phase_hint", "vec_idx", "video_id", "instrument",
})


def _to_minimal_record(payload: dict, source: Path, path_prefix: str | None = None) -> dict:
    """Strip goal/frame_rate and all internal-only context keys; make media paths relative."""
    out = {k: v for k, v in payload.items() if k not in ("goal", "frame_rate")}
    if "context" in out and isinstance(out["context"], dict):
        cleaned = {k: v for k, v in out["context"].items() if k not in _CONTEXT_STRIP_KEYS}
        if cleaned:
            out["context"] = cleaned
        else:
            del out["context"]

    source_str = str(source.resolve())
    prefix = path_prefix.rstrip("/") if path_prefix else source.name

    for item in out.get("media", []):
        if not isinstance(item, dict):
            continue
        path_val = item.get("path")
        if not isinstance(path_val, str) or not path_val:
            continue
        try:
            if Path(path_val).is_absolute() and path_val.startswith(source_str):
                rel = path_val[len(source_str):].lstrip("/")
                rest = rel.split("/", 1)[1] if path_prefix and "/" in rel else rel
                item["path"] = f"{prefix}/{rest}"
            elif Path(path_val).is_absolute() and "/videos/" in path_val:
                # Frame found outside the task source (tool_localization labels come
                # from cholect50-challenge-val, frames from cholect50/videos).
                item["path"] = f"{prefix}/{path_val.split('/videos/', 1)[1]}"
            elif not Path(path_val).is_absolute():
                item["path"] = f"{prefix}/{path_val}"
        except (ValueError, OSError):
            pass
    return out


def _record_id_first(record: dict[str, Any], *, fallback_id: str) -> dict[str, Any]:
    """Put ``id`` first in JSON object (human-readable JSONL; key order preserved)."""
    tid = str(record.get("id") or fallback_id)
    rest = {k: v for k, v in record.items() if k != "id"}
    return {"id": tid, **rest}


def _sample_debug_records(records: list[dict], n: int = 5) -> list[dict]:
    """Pick up to n records with distinct answer values for a representative debug set."""
    seen: set = set()
    picks: list[dict] = []
    for r in records:
        key = json.dumps(r.get("answer"), sort_keys=True)
        if key not in seen:
            seen.add(key)
            picks.append(r)
        if len(picks) >= n:
            break
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description="CholecT50 → unified JSONL")
    parser.add_argument("--source", type=Path, required=True, help="CholecT50 raw data root")
    parser.add_argument("--output-root", type=Path, required=True, help="Output root; will create cholect50/{split}/{task}.jsonl")
    parser.add_argument("--path-prefix", type=str, default="cholect50/videos", help="Path prefix for media. Default: cholect50/videos (videos under data/cholect50/videos/). Use '' to keep source folder name.")
    parser.add_argument("--tasks", nargs="*", default=TASKS, help=f"Tasks to export, default {TASKS}")
    parser.add_argument("--splits", nargs="*", default=SPLITS, help=f"Splits to export, default {SPLITS}")
    parser.add_argument("--media-mode", default="image", choices=["image", "video", "both"], help="Media mode")
    parser.add_argument("--max-tasks", type=int, default=None, help="Max tasks per task+split (for debugging)")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also write {task}_debug.jsonl for the test split only",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output_root = args.output_root.resolve()
    if not source.exists():
        print(f"Error: source directory does not exist: {source}")
        sys.exit(1)

    dataset_name = "cholect50"
    out_dir = output_root / dataset_name

    _export_label_spaces(source, output_root, dataset_name)
    _export_goal_templates(output_root, dataset_name)

    for split in args.splits:
        for task in args.tasks:
            task_source = _source_for_task(task, source)
            # Frames of the challenge-val localization video are the CholecT50
            # frames under cholect50/videos, so the media prefix is shared.
            task_prefix = args.path_prefix

            # tool_localization: challenge-val folder handles train/test split internally.
            # Other tasks: merge val into train.
            if task == "tool_localization":
                source_splits = [split]
            else:
                source_splits = ["train", "val"] if split == "train" else ["test"]

            tasks = []
            for src_split in source_splits:
                loaded = load_cholect50_tasks(
                    data_root=task_source,
                    split=src_split,
                    task=task,
                    max_tasks=args.max_tasks,
                    media_mode=args.media_mode,
                )
                # Normalise metadata.split to the output split (e.g. val → train when merging).
                if src_split != split:
                    for t in loaded:
                        t.metadata["split"] = split
                        t.id = t.id.replace(f"-{src_split}-", f"-{split}-")
                tasks += loaded
            if not tasks:
                print(f"  Skip {dataset_name}/{split}/{task}.jsonl (no data)")
                continue

            # triplet_detection: aggregate multi-instance per frame into one task per frame
            if task == "triplet_detection":
                tasks = _aggregate_triplet_tasks(tasks)
            # tool_localization: aggregate multi-instance per frame into one task per frame
            elif task == "tool_localization":
                tasks = _aggregate_tool_localization_tasks(tasks)

            out_file = out_dir / split / f"{task}.jsonl"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            records: list[dict] = []
            with out_file.open("w", encoding="utf-8") as f:
                for t in tasks:
                    record = _to_minimal_record(t.to_payload(), task_source, path_prefix=task_prefix)
                    record = _record_id_first(record, fallback_id=t.id)
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    records.append(record)
            print(f"  Wrote {out_file.relative_to(output_root)}: {len(tasks)} records")

            if args.debug and split == "test":
                debug_records = _sample_debug_records(records)
                debug_file = out_dir / split / f"{task}_debug.jsonl"
                with debug_file.open("w", encoding="utf-8") as f:
                    for r in debug_records:
                        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                print(f"  Wrote {debug_file.relative_to(output_root)}: {len(debug_records)} records (debug)")


if __name__ == "__main__":
    main()
