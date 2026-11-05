#!/usr/bin/env python3
"""Build a provisional stage-1 hard-subset candidate pool.

This script consumes existing no-tool rollout JSONLs for an open-source model
panel, computes per-sample average panel error, and selects a balanced
candidate pool.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


MODEL_NAME_TO_TAG = {
    "Qwen/Qwen3-VL-32B-Instruct": "qwen3_vl_32b_instruct",
    "Qwen/Qwen3-VL-8B-Instruct": "qwen3_vl_8b_instruct",
    "Qwen/Qwen3-VL-8B-Thinking": "qwen3_vl_8b_instruct_thinking",
    "lingshu-medical-mllm/Lingshu-32B": "lingshu_32b",
    "Qwen/Qwen2.5-VL-7B-Instruct": "qwen2_5_vl_7b_instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct": "qwen2_5_vl_32b_instruct",
    "Qwen/Qwen2.5-VL-72B-Instruct": "qwen2_5_vl_72b_instruct",
    "OpenGVLab/InternVL2_5-8B": "internvl2_5_8b",
    "OpenGVLab/InternVL2_5-26B": "internvl2_5_26b",
    "OpenGVLab/InternVL2_5-78B": "internvl2_5_78b",
    "OpenGVLab/InternVL3-14B": "internvl3_14b",
    "google/gemma-3-27b-it": "gemma_3_27b_it",
    "google/medgemma-27b-it": "medgemma_27b_it",
    "mistralai/Pixtral-12B-2409": "pixtral_12b_2409",
    "FreedomIntelligence/HuatuoGPT-Vision-34B-hf": "huatuogpt_vision_34b_hf",
}

KNOWN_VLLM_MODEL_TAGS = tuple(MODEL_NAME_TO_TAG.values())

DATASET_ALIASES = {
    "cataract101": "cataract-101",
}

DATASET_PATH_ALIASES = {
    "cataract-101": ("cataract-101", "cataract101"),
}

EXPLICIT_SMALL_TASKS = {
    ("cholec80-CVS", "cvs_assessment"),
    ("heichole", "skill_assessment"),
    ("heichole", "calot_skill_assessment"),
    ("heichole", "dissection_skill_assessment"),
    ("cholect50", "tool_localization"),
}

DEFAULT_BENCHMARK_TASKS = {
    ("tool_detection", "cholect50"),
    ("tool_localization", "cholect50"),
    ("tool_detection", "pitvis"),
    ("tool_detection", "cataracts"),
    ("tool_detection", "autolaparo"),
    ("tool_detection", "grasp"),
    ("triplet_detection", "cholect50"),
    ("phase_recognition", "cataract-101"),
    ("phase_recognition", "cholec80"),
    ("phase_recognition", "autolaparo"),
    ("phase_recognition", "grasp"),
    ("phase_recognition", "heico"),
    ("phase_recognition", "pitvis"),
    ("phase_recognition", "multibypass140"),
    ("cvs_assessment", "cholec80-CVS"),
    ("action_recognition", "heichole"),
    ("skill_assessment", "heichole"),
    ("calot_skill_assessment", "heichole"),
    ("dissection_skill_assessment", "heichole"),
}

PHASE_TASKS = {
    ("cataract-101", "phase_recognition"),
    ("cholec80", "phase_recognition"),
    ("autolaparo", "phase_recognition"),
    ("grasp", "phase_recognition"),
    ("heico", "phase_recognition"),
    ("pitvis", "phase_recognition"),
    ("multibypass140", "phase_recognition"),
}


def canonical_dataset(dataset: str) -> str:
    return DATASET_ALIASES.get(dataset, dataset)


def dataset_path_aliases(dataset: str) -> Tuple[str, ...]:
    canonical = canonical_dataset(dataset)
    aliases = DATASET_PATH_ALIASES.get(canonical, (canonical,))
    if dataset not in aliases:
        aliases = (*aliases, dataset)
    return aliases


def parse_label_set(text: Any) -> Set[str]:
    if text is None:
        return set()
    if isinstance(text, list):
        return {str(t).strip().lower() for t in text if str(t).strip()}
    text_str = str(text).strip()
    if not text_str:
        return set()
    if text_str.startswith("["):
        try:
            parsed = json.loads(text_str)
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed = None
        if isinstance(parsed, list):
            return {str(t).strip().lower() for t in parsed if str(t).strip()}
    return {t.strip() for t in text_str.lower().split(",") if t.strip()}


def parse_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str):
        return dict(value)
    text = value.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    import ast
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError) as exc:
        raise ValueError(f"Cannot parse dict from: {text!r}") from exc
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Cannot parse dict from: {text!r}")


def parse_boxes(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [b for b in value if isinstance(b, dict)]
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, str):
        return []
    text = value.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [b for b in parsed if isinstance(b, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def normalize_triplet_answer(answer: Any) -> List[str]:
    if isinstance(answer, str):
        text = answer.strip()
        if text.startswith("[") or text.startswith("{"):
            try:
                return normalize_triplet_answer(json.loads(text))
            except (json.JSONDecodeError, ValueError):
                pass
        return [text] if text else []
    if isinstance(answer, list):
        out: List[str] = []
        for item in answer:
            if isinstance(item, dict):
                out.append(
                    ", ".join(str(item.get(k, "")).strip() for k in ("instrument", "verb", "target"))
                )
            else:
                out.append(str(item))
        return out
    if isinstance(answer, dict):
        return [
            ", ".join(str(answer.get(k, "")).strip() for k in ("instrument", "verb", "target"))
        ]
    return [str(answer)]


def _coerce_box_geometry(box: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(box, dict):
        return None
    try:
        x1 = float(box["x1"])
        y1 = float(box["y1"])
        w = float(box["w"])
        h = float(box["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, w, h)) or w <= 0 or h <= 0:
        return None
    return x1, y1, w, h


def compute_single_iou(box_a: Dict[str, Any], box_b: Dict[str, Any]) -> float:
    geom_a = _coerce_box_geometry(box_a)
    geom_b = _coerce_box_geometry(box_b)
    if geom_a is None or geom_b is None:
        return 0.0

    ax1, ay1, aw, ah = geom_a
    bx1, by1, bw, bh = geom_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _greedy_match_ious(
    pred_boxes: List[Dict[str, Any]],
    gt_boxes: List[Dict[str, Any]],
    label_key: str = "instrument",
) -> List[float]:
    candidates: List[Tuple[float, int, int]] = []
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            pl = str(p.get(label_key, "")).strip().lower()
            gl = str(g.get(label_key, "")).strip().lower()
            if pl == gl:
                candidates.append((compute_single_iou(p, g), i, j))
    candidates.sort(reverse=True)
    used_pred: Set[int] = set()
    used_gt: Set[int] = set()
    matched: List[float] = []
    for iou, i, j in candidates:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
        matched.append(iou)
    return matched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build stage-1 hard-subset candidates")
    parser.add_argument(
        "--results-root",
        default="results/v0/no_tool",
        help="Directory containing no-tool rollout JSONLs",
    )
    parser.add_argument(
        "--data-path",
        default="data",
        help="Dataset root containing *_downsample.jsonl reference files",
    )
    parser.add_argument(
        "--output-jsonl",
        default="results/hard_subset/stage1_candidate_pool.jsonl",
        help="Selected candidate pool JSONL output",
    )
    parser.add_argument(
        "--output-csv",
        default="results/hard_subset/stage1_candidate_scores.csv",
        help="All scored samples CSV output",
    )
    parser.add_argument(
        "--summary-json",
        default="results/hard_subset/stage1_candidate_summary.json",
        help="Selection summary JSON output",
    )
    parser.add_argument(
        "--anchor-model",
        default="Qwen/Qwen3-VL-32B-Instruct",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--reference-models",
        nargs="*",
        default=[
            "Qwen/Qwen3-VL-8B-Thinking",
            "lingshu-medical-mllm/Lingshu-32B",
            "Qwen/Qwen2.5-VL-72B-Instruct",
            "OpenGVLab/InternVL2_5-78B",
        ],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--panel-model-tags",
        nargs="*",
        default=[],
        help="Model tags to include in the panel (default: auto-discover all vLLM tags in results-root)",
    )
    parser.add_argument(
        "--exclude-model-tags",
        nargs="*",
        default=[],
        help="Model tags to exclude from the auto-discovered panel",
    )
    parser.add_argument(
        "--small-task-threshold",
        type=int,
        default=300,
        help="Treat clean tasks with <= this many samples as small and keep all",
    )
    parser.add_argument(
        "--top-ratio",
        type=float,
        default=0.12,
        help="Selection ratio for large tasks",
    )
    parser.add_argument(
        "--min-per-task",
        type=int,
        default=50,
        help="Minimum selected samples per large task when available",
    )
    parser.add_argument(
        "--max-per-task",
        type=int,
        default=200,
        help="Maximum selected samples per large task",
    )
    parser.add_argument(
        "--min-valid-references",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--min-valid-models",
        type=int,
        default=4,
        help="Minimum number of parseable panel predictions required",
    )
    parser.add_argument(
        "--task-filter",
        nargs="*",
        default=[],
        help="Optional dataset::task filters, e.g. cholect50::triplet_detection",
    )
    parser.add_argument(
        "--max-anchor-records",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Optional cap for quick smoke tests (0 = all records)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print progress every N samples while scoring",
    )
    return parser.parse_args()


def _canonical_triplet_labels(answer: Any) -> Set[str]:
    labels: Set[str] = set()
    for triplet_str in normalize_triplet_answer(answer):
        raw = str(triplet_str).strip().lower().strip("<>")
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 3 or any(not p for p in parts):
            parts = raw.split()
        if len(parts) == 3 and all(parts):
            labels.add("|".join(parts))
        else:
            labels.add(raw)
    return labels


def _jaccard(a: Set[str], b: Set[str]) -> float:
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def _box_similarity(pred: Any, gt: Any, label_key: str = "instrument") -> float:
    pred_boxes = parse_boxes(pred)
    gt_boxes = parse_boxes(gt)
    if not pred_boxes and not gt_boxes:
        return 1.0
    if not pred_boxes or not gt_boxes:
        return 0.0

    matched_ious = _greedy_match_ious(pred_boxes, gt_boxes, label_key=label_key)
    unmatched = max(0, len(gt_boxes) - len(matched_ious))
    matched_ious.extend([0.0] * unmatched)
    return sum(matched_ious) / len(matched_ious) if matched_ious else 0.0


def _normalized_mae(pred: Dict[str, Any], gt: Dict[str, Any], min_val: float, max_val: float) -> float:
    if not gt:
        return 1.0
    scale = max(max_val - min_val, 1e-6)
    errors: List[float] = []
    for key, gt_val_raw in gt.items():
        try:
            gt_val = float(gt_val_raw)
        except (TypeError, ValueError):
            continue
        pred_val_raw = pred.get(key)
        try:
            pred_val = float(pred_val_raw)
        except (TypeError, ValueError):
            pred_val = min_val if abs(max_val - gt_val) < abs(min_val - gt_val) else max_val
        errors.append(abs(pred_val - gt_val) / scale)
    return sum(errors) / len(errors) if errors else 1.0


def _dict_distance(a: Dict[str, Any], b: Dict[str, Any], min_val: float, max_val: float) -> float:
    keys = sorted(set(a) | set(b))
    if not keys:
        return 0.0
    scale = max(max_val - min_val, 1e-6)
    diffs: List[float] = []
    for key in keys:
        try:
            av = float(a.get(key, min_val))
        except (TypeError, ValueError):
            av = min_val
        try:
            bv = float(b.get(key, min_val))
        except (TypeError, ValueError):
            bv = min_val
        diffs.append(abs(av - bv) / scale)
    return sum(diffs) / len(diffs)


def task_kind(dataset: str, task: str) -> str:
    if task in {"tool_detection", "action_recognition"}:
        return "label_set"
    if task == "triplet_detection":
        return "triplet"
    if task == "tool_localization":
        return "localization"
    if task == "cvs_assessment":
        return "dict_0_2"
    if task in {"skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"}:
        return "dict_1_5"
    if task == "phase_recognition":
        return "scalar"
    raise ValueError(f"Unsupported task: {(dataset, task)}")


def parse_answer(kind: str, answer: Any) -> Tuple[Any, bool]:
    try:
        if kind == "scalar":
            if answer is None:
                return "", False
            text = str(answer).strip().lower()
            return text, bool(text)
        if kind == "label_set":
            return parse_label_set(answer), True
        if kind == "triplet":
            return _canonical_triplet_labels(answer), True
        if kind == "localization":
            boxes = parse_boxes(answer)
            return boxes, True
        if kind in {"dict_0_2", "dict_1_5"}:
            return parse_dict(answer), True
    except (ValueError, TypeError, json.JSONDecodeError):
        return None, False
    return None, False


def sample_perf(kind: str, parsed_pred: Any, parsed_gt: Any) -> float:
    if kind == "scalar":
        return 1.0 if parsed_pred == parsed_gt else 0.0
    if kind in {"label_set", "triplet"}:
        return _jaccard(parsed_pred, parsed_gt)
    if kind == "localization":
        return _box_similarity(parsed_pred, parsed_gt)
    if kind == "dict_0_2":
        return 1.0 - _normalized_mae(parsed_pred, parsed_gt, 0.0, 2.0)
    if kind == "dict_1_5":
        return 1.0 - _normalized_mae(parsed_pred, parsed_gt, 1.0, 5.0)
    return 0.0


def sample_distance(kind: str, parsed_a: Any, parsed_b: Any) -> float:
    if kind == "scalar":
        return 0.0 if parsed_a == parsed_b else 1.0
    if kind in {"label_set", "triplet"}:
        return 1.0 - _jaccard(parsed_a, parsed_b)
    if kind == "localization":
        return 1.0 - _box_similarity(parsed_a, parsed_b)
    if kind == "dict_0_2":
        return _dict_distance(parsed_a, parsed_b, 0.0, 2.0)
    if kind == "dict_1_5":
        return _dict_distance(parsed_a, parsed_b, 1.0, 5.0)
    return 1.0


def sample_failed(kind: str, perf: float) -> bool:
    """Binary failure flag used only for diagnostics, not for ranking."""
    if kind == "scalar":
        return perf < 1.0
    if kind in {"label_set", "triplet", "localization"}:
        return perf < 0.5
    if kind in {"dict_0_2", "dict_1_5"}:
        return perf < 0.75
    return perf < 1.0


def load_rollout_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            payload = json.loads(line)
            task_id = str(payload.get("task_id", ""))
            if task_id:
                meta = payload.get("metadata") or {}
                records[task_id] = {
                    "metadata": {
                        "dataset": meta.get("dataset"),
                        "task": meta.get("task"),
                        "task_level": meta.get("task_level"),
                        "video_id": meta.get("video_id"),
                        "frame_id": meta.get("frame_id"),
                        "surgery_type": meta.get("surgery_type"),
                        "ground_truth": meta.get("ground_truth"),
                        "prediction": meta.get("prediction"),
                    }
                }
    return records


def load_model_records(results_root: Path, model_id: str) -> Dict[str, Dict[str, Any]]:
    return load_model_records_for_datasets(results_root, model_id, datasets=None)


def model_tag(model_or_tag: str) -> str:
    return MODEL_NAME_TO_TAG.get(model_or_tag, model_or_tag)


def discover_vllm_model_tags(
    results_root: Path,
    datasets: Any,
    split: str = "test",
    exclude_tags: Any = None,
) -> List[str]:
    dataset_aliases = []
    for dataset in sorted(set(datasets or [])):
        dataset_aliases.extend(dataset_path_aliases(dataset))
    suffixes = tuple(f"_{alias}_{split}.jsonl" for alias in sorted(set(dataset_aliases)))
    exclude_set = {model_tag(tag) for tag in (exclude_tags or [])}
    discovered: Set[str] = set()
    known = set(KNOWN_VLLM_MODEL_TAGS)
    for path in sorted(results_root.glob(f"*_{split}.jsonl")):
        name = path.name
        matched_suffix = next((suffix for suffix in suffixes if name.endswith(suffix)), None)
        if matched_suffix is None:
            continue
        tag = name[: -len(matched_suffix)]
        if tag in known and tag not in exclude_set:
            discovered.add(tag)
    return [tag for tag in KNOWN_VLLM_MODEL_TAGS if tag in discovered]


def load_model_records_for_tag(
    results_root: Path,
    tag: str,
    datasets: Any = None,
    split: str = "test",
) -> Dict[str, Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    dataset_set = set(datasets or [])
    if dataset_set:
        paths = []
        for dataset in sorted(dataset_set):
            for dataset_alias in dataset_path_aliases(dataset):
                paths.extend(sorted(results_root.glob(f"{tag}_{dataset_alias}_{split}.jsonl")))
        paths = sorted(set(paths))
    else:
        paths = sorted(results_root.glob(f"{tag}_*_{split}.jsonl"))
    print("Loading %d rollout files for %s" % (len(paths), tag))
    for path in paths:
        merged.update(load_rollout_jsonl(path))
    if not merged:
        raise FileNotFoundError(f"No rollout JSONLs found for {tag} under {results_root}")
    print("Loaded %d records for %s" % (len(merged), tag))
    return merged


def load_model_records_for_datasets(
    results_root: Path,
    model_id: str,
    datasets: Any = None,
) -> Dict[str, Dict[str, Any]]:
    return load_model_records_for_tag(results_root, model_tag(model_id), datasets=datasets)


def load_downsample_reference_ids(data_path: Path, task_filter: Any = None) -> Dict[Tuple[str, str], Set[str]]:
    filters = set(task_filter or [])
    reference_ids: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for path in sorted(data_path.glob("*/test/*_downsample.jsonl")):
        dataset = canonical_dataset(path.parts[-3])
        task = path.stem[: -len("_downsample")]
        task_key = (dataset, task)
        if (task, dataset) not in DEFAULT_BENCHMARK_TASKS:
            continue
        if filters and ("%s::%s" % task_key) not in filters:
            continue
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                task_id = str(payload.get("id", "")).strip()
                if task_id:
                    reference_ids[task_key].add(task_id)
    return reference_ids


def _is_small_task(task_key: Tuple[str, str], clean_count: int, threshold: int) -> bool:
    if task_key in EXPLICIT_SMALL_TASKS:
        return True
    if task_key == ("heichole", "action_recognition") and clean_count <= threshold:
        return True
    return clean_count <= threshold


def build_candidates(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    results_root = Path(args.results_root)
    data_path = Path(args.data_path)
    task_filter = set(args.task_filter or [])
    reference_ids = load_downsample_reference_ids(data_path, task_filter=task_filter)
    print("Loaded downsample reference IDs for %d dataset/task pairs" % len(reference_ids))
    dataset_filter = set()
    if task_filter:
        for item in task_filter:
            if "::" in item:
                dataset_filter.add(item.split("::", 1)[0])
    else:
        for dataset, _task in reference_ids.keys():
            dataset_filter.add(dataset)

    if args.panel_model_tags:
        panel_models = []
        for tag in args.panel_model_tags:
            tag = model_tag(tag)
            if tag not in panel_models:
                panel_models.append(tag)
    else:
        panel_models = discover_vllm_model_tags(
            results_root,
            dataset_filter,
            exclude_tags=args.exclude_model_tags,
        )
    if not panel_models:
        raise FileNotFoundError(f"No vLLM no-tool result files found under {results_root}")
    print("Using %d vLLM panel models: %s" % (len(panel_models), ", ".join(panel_models)))
    panel_records = {
        tag: load_model_records_for_tag(results_root, tag, dataset_filter)
        for tag in panel_models
    }

    all_candidates: List[Dict[str, Any]] = []
    clean_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    parse_fail_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    all_task_ids = sorted({task_id for records in panel_records.values() for task_id in records})
    matched_count = 0
    max_records = args.max_records or args.max_anchor_records
    for idx, task_id in enumerate(all_task_ids, start=1):
        seed_record = next((records[task_id] for records in panel_records.values() if task_id in records), None)
        if seed_record is None:
            continue
        meta = seed_record.get("metadata") or {}
        dataset = canonical_dataset(str(meta.get("dataset", "")))
        task = str(meta.get("task", ""))
        if not dataset or not task:
            continue
        task_key = (dataset, task)
        if task_filter and ("%s::%s" % task_key) not in task_filter:
            continue
        if task_key not in reference_ids:
            continue
        if task_id not in reference_ids[task_key]:
            continue
        matched_count += 1
        if max_records and matched_count > max_records:
            break
        kind = task_kind(dataset, task)

        gt_raw = meta.get("ground_truth")
        parsed_gt, gt_ok = parse_answer(kind, gt_raw)
        if not gt_ok:
            parse_fail_counts[task_key] += 1
            continue

        model_perfs: Dict[str, float] = {}
        parsed_predictions: List[Any] = []
        for model_tag_value, records in panel_records.items():
            record = records.get(task_id)
            if record is None:
                continue
            ref_meta = record.get("metadata") or {}
            parsed_pred, pred_ok = parse_answer(kind, ref_meta.get("prediction"))
            if pred_ok:
                perf = sample_perf(kind, parsed_pred, parsed_gt)
                model_perfs[model_tag_value] = perf
                parsed_predictions.append(parsed_pred)
        min_valid_models = max(args.min_valid_models, args.min_valid_references + 1)
        if len(model_perfs) < min_valid_models:
            parse_fail_counts[task_key] += 1
            continue

        clean_counts[task_key] += 1
        panel_perf = sum(model_perfs.values()) / len(model_perfs)
        panel_error = 1.0 - panel_perf
        fail_rate = sum(1 for perf in model_perfs.values() if sample_failed(kind, perf)) / len(model_perfs)
        pairwise_distances: List[float] = []
        for i, pred_a in enumerate(parsed_predictions):
            for pred_b in parsed_predictions[i + 1:]:
                pairwise_distances.append(sample_distance(kind, pred_a, pred_b))
        disagreement = sum(pairwise_distances) / len(pairwise_distances) if pairwise_distances else 0.0

        all_candidates.append({
            "task_id": task_id,
            "dataset": dataset,
            "task": task,
            "task_level": str(meta.get("task_level", "")),
            "video_id": str(meta.get("video_id", "")),
            "frame_id": meta.get("frame_id"),
            "surgery_type": str(meta.get("surgery_type", "")),
            "ground_truth": gt_raw,
            "panel_models": "|".join(model_perfs.keys()),
            "panel_perf": round(panel_perf, 6),
            "panel_error": round(panel_error, 6),
            "panel_fail_rate": round(fail_rate, 6),
            "disagreement": round(disagreement, 6),
            "clean_score": 1.0,
            "hard_score": round(panel_error, 6),
            "n_valid_models": len(model_perfs),
        })
        if args.progress_every > 0 and matched_count % args.progress_every == 0:
            print("Scored %d filtered records so far" % matched_count)

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in all_candidates:
        grouped[(row["dataset"], row["task"])].append(row)

    selected: List[Dict[str, Any]] = []
    selection_summary: Dict[str, Any] = {
        "panel_models": panel_models,
        "results_root": str(results_root),
        "task_selection": {},
        "n_all_clean_candidates": len(all_candidates),
    }

    for task_key, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: (-r["panel_error"], -r["panel_fail_rate"], -r["disagreement"], r["task_id"]))
        clean_count = len(rows)
        small_task = _is_small_task(task_key, clean_count, args.small_task_threshold)
        if small_task:
            chosen = rows
            policy = "keep_all_clean"
        else:
            keep_n = max(args.min_per_task, math.ceil(clean_count * args.top_ratio))
            keep_n = min(keep_n, args.max_per_task, clean_count)
            chosen = rows[:keep_n]
            policy = "top_ratio_with_caps"
        for row in chosen:
            row["selected_stage1"] = True
            row["selection_policy"] = policy
            row["is_small_task"] = small_task
        for row in rows[len(chosen):]:
            row["selected_stage1"] = False
            row["selection_policy"] = policy
            row["is_small_task"] = small_task
        selected.extend(chosen)
        selection_summary["task_selection"][f"{task_key[0]}::{task_key[1]}"] = {
            "clean_count": clean_count,
            "parse_fail_count": parse_fail_counts.get(task_key, 0),
            "selected_count": len(chosen),
            "is_small_task": small_task,
            "selection_policy": policy,
        }

    selection_summary["n_selected"] = len(selected)
    return all_candidates, selection_summary


def write_outputs(
    candidates: List[Dict[str, Any]],
    summary: Dict[str, Any],
    output_jsonl: Path,
    output_csv: Path,
    summary_json: Path,
) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    selected = [row for row in candidates if row.get("selected_stage1")]
    with output_jsonl.open("w") as handle:
        for row in sorted(selected, key=lambda r: (r["dataset"], r["task"], -r["panel_error"], r["task_id"])):
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    fieldnames = [
        "task_id", "dataset", "task", "task_level", "video_id", "frame_id",
        "surgery_type", "panel_models", "panel_perf",
        "panel_error", "panel_fail_rate", "disagreement", "clean_score",
        "hard_score", "n_valid_models",
        "is_small_task", "selection_policy", "selected_stage1",
    ]
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(candidates, key=lambda r: (r["dataset"], r["task"], -r["panel_error"], r["task_id"])):
            writer.writerow({k: row.get(k) for k in fieldnames})

    with summary_json.open("w") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)


def main() -> None:
    args = parse_args()
    candidates, summary = build_candidates(args)

    selected_task_map = summary["task_selection"]
    selected_lookup = {
        (key.split("::", 1)[0], key.split("::", 1)[1]): value["selected_count"]
        for key, value in selected_task_map.items()
    }
    for row in candidates:
        task_key = (row["dataset"], row["task"])
        row.setdefault("selected_stage1", False)
        row.setdefault("selection_policy", "unselected")
        row.setdefault("is_small_task", False)
        if selected_lookup.get(task_key, 0) > 0 and row.get("selected_stage1"):
            continue

    write_outputs(
        candidates,
        summary,
        Path(args.output_jsonl),
        Path(args.output_csv),
        Path(args.summary_json),
    )

    print(f"Scored clean candidates: {summary['n_all_clean_candidates']}")
    print(f"Selected stage-1 candidates: {summary['n_selected']}")
    for task_key, stats in sorted(summary["task_selection"].items()):
        print(
            f"{task_key}: selected={stats['selected_count']} "
            f"clean={stats['clean_count']} policy={stats['selection_policy']}"
        )


if __name__ == "__main__":
    main()
