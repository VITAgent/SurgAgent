#!/usr/bin/env python3
"""Build the final hard subset from stage-1 panel-error candidates.

Steps:
  1. Load selected stage-1 candidate scores.
  2. Rank each large task by PanelError descending.
  3. Keep all small tasks and a fixed per-task budget for large tasks.
  4. Read original downsample JSONLs and export selected samples in clean original format.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ── reuse parsing helpers from build_stage1_hard_subset ──────────────────────

DATASET_ALIASES = {
    "cataract101": "cataract-101",
}


def canonical_dataset(dataset: str) -> str:
    return DATASET_ALIASES.get(dataset, dataset)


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
        return {}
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
        result = ast.literal_eval(text)
    except (SyntaxError, ValueError, TypeError, MemoryError) as exc:
        raise ValueError(f"Cannot parse dict from: {text!r}") from exc
    if isinstance(result, dict):
        return result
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
        return [", ".join(str(answer.get(k, "")).strip() for k in ("instrument", "verb", "target"))]
    return [str(answer)]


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
            return parse_boxes(answer), True
        if kind in {"dict_0_2", "dict_1_5"}:
            return parse_dict(answer), True
    except (ValueError, TypeError, json.JSONDecodeError):
        return None, False
    return None, False


def pairwise_similarity(kind: str, a: Any, b: Any) -> float:
    """Similarity in [0,1] between two parsed predictions of the same kind."""
    if kind == "scalar":
        return 1.0 if a == b else 0.0
    if kind in {"label_set", "triplet"}:
        return _jaccard(a, b)
    if kind == "localization":
        return _box_similarity(a, b)
    if kind == "dict_0_2":
        keys = sorted(set(a) | set(b))
        if not keys:
            return 1.0
        scale = 2.0
        diffs = []
        for k in keys:
            try:
                av = float(a.get(k, 0.0))
            except (TypeError, ValueError):
                av = 0.0
            try:
                bv = float(b.get(k, 0.0))
            except (TypeError, ValueError):
                bv = 0.0
            diffs.append(abs(av - bv) / scale)
        return 1.0 - sum(diffs) / len(diffs)
    if kind == "dict_1_5":
        keys = sorted(set(a) | set(b))
        if not keys:
            return 1.0
        scale = 4.0
        diffs = []
        for k in keys:
            try:
                av = float(a.get(k, 1.0))
            except (TypeError, ValueError):
                av = 1.0
            try:
                bv = float(b.get(k, 1.0))
            except (TypeError, ValueError):
                bv = 1.0
            diffs.append(abs(av - bv) / scale)
        return 1.0 - sum(diffs) / len(diffs)
    return 0.0


def compute_stability(kind: str, parsed_preds: List[Any]) -> float:
    """Mean pairwise similarity across all K*(K-1)/2 pairs."""
    k = len(parsed_preds)
    if k <= 1:
        return 1.0
    sims = []
    for i in range(k):
        for j in range(i + 1, k):
            sims.append(pairwise_similarity(kind, parsed_preds[i], parsed_preds[j]))
    return sum(sims) / len(sims)


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tid = str(rec.get("task_id", ""))
            if tid:
                records[tid] = rec
    return records


def load_stage1_scores(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("selected_stage1", "").lower() not in {"true", "1"}:
                continue
            row["dataset"] = canonical_dataset(str(row.get("dataset", "")))
            rows[row["task_id"]] = row
    return rows


def load_uncertainty_runs(
    uncertainty_root: Path,
    n_runs: int,
    model_tag: str,
    split: str,
) -> Dict[str, List[str]]:
    """Return {task_id: [pred_run1, pred_run2, ...]} for all available runs."""
    task_preds: Dict[str, List[str]] = defaultdict(list)
    for run_idx in range(1, n_runs + 1):
        run_dir = uncertainty_root / f"run_{run_idx}"
        if not run_dir.exists():
            print(f"Warning: run dir missing: {run_dir}")
            continue
        for jsonl_path in sorted(run_dir.glob(f"{model_tag}_*_{split}.jsonl")):
            records = load_jsonl(jsonl_path)
            for task_id, rec in records.items():
                meta = rec.get("metadata") or {}
                pred = meta.get("prediction")
                task_preds[task_id].append(pred)
    return task_preds


def load_downsample_originals(data_path: Path, split: str) -> Dict[str, Dict[str, Any]]:
    """Load all downsample JSONL records keyed by id."""
    originals: Dict[str, Dict[str, Any]] = {}
    for path in sorted(data_path.glob(f"*/{split}/*_downsample.jsonl")):
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec_id = str(rec.get("id", ""))
                if rec_id:
                    originals[rec_id] = rec
    return originals


# ── main logic ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build final hard subset with panel-error scores")
    p.add_argument("--stage1-scores-csv", default="results/hard_subset/stage1_candidate_scores.csv")
    p.add_argument("--uncertainty-root", default="results/uncertainty", help=argparse.SUPPRESS)
    p.add_argument("--data-path", default="data")
    p.add_argument("--output-dir", default="results/hard_subset/final")
    p.add_argument("--scores-csv", default="results/hard_subset/final_scores.csv")
    p.add_argument("--summary-json", default="results/hard_subset/final_summary.json")
    p.add_argument(
        "--output-suffix",
        default="_hard",
        help="Suffix for exported data files, e.g. _hard or _hard_compact",
    )
    p.add_argument("--n-runs", type=int, default=5, help=argparse.SUPPRESS)
    p.add_argument("--model-tag", default="qwen3_vl_32b_instruct", help=argparse.SUPPRESS)
    p.add_argument("--split", default="test")
    p.add_argument("--target-min", type=int, default=1000)
    p.add_argument("--target-max", type=int, default=1500)
    p.add_argument(
        "--w-anchor-hard", type=float, default=0.40,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--w-uncertainty", type=float, default=0.30,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--w-disagreement", type=float, default=0.20,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--w-clean", type=float, default=0.10,
        help=argparse.SUPPRESS,
    )
    p.add_argument("--min-per-task", type=int, default=10)
    p.add_argument("--max-per-task", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    stage1_csv = Path(args.stage1_scores_csv)
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    scores_csv_path = Path(args.scores_csv)
    summary_json_path = Path(args.summary_json)

    # 1. load stage1 selected samples
    print("Loading stage-1 scores ...")
    stage1 = load_stage1_scores(stage1_csv)
    print(f"  {len(stage1)} selected stage-1 samples")

    # 2. normalize stage-1 panel-error scores
    print("Normalizing panel-error scores ...")
    scored: List[Dict[str, Any]] = []

    for task_id, s1 in stage1.items():
        dataset = s1["dataset"]
        task = s1["task"]
        panel_error = float(s1["panel_error"])
        panel_fail_rate = float(s1.get("panel_fail_rate", 0.0))
        disagreement = float(s1.get("disagreement", 0.0))

        scored.append({
            "task_id": task_id,
            "dataset": dataset,
            "task": task,
            "is_small_task": s1.get("is_small_task", "false").lower() in {"true", "1"},
            "panel_perf": round(float(s1.get("panel_perf", 1.0 - panel_error)), 6),
            "panel_error": round(panel_error, 6),
            "panel_fail_rate": round(panel_fail_rate, 6),
            "disagreement": round(disagreement, 6),
            "n_valid_models": int(s1.get("n_valid_models", 0)),
            "hard_score": round(panel_error, 6),
        })

    print(f"  Scored {len(scored)} samples")

    # 3. stratified sampling
    print("Stratified sampling ...")
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[(row["dataset"], row["task"])].append(row)

    # sort each group by panel_error desc
    for rows in grouped.values():
        rows.sort(key=lambda r: (-r["panel_error"], -r["panel_fail_rate"], -r["disagreement"], r["task_id"]))

    # two-pass: first give small tasks all samples and compute base budget for large tasks
    small_selected: List[Dict[str, Any]] = []
    large_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for task_key, rows in grouped.items():
        if rows[0]["is_small_task"]:
            for r in rows:
                r["selected_final"] = True
            small_selected.extend(rows)
        else:
            large_groups[task_key] = rows

    remaining_budget = args.target_max - len(small_selected)
    n_large_tasks = len(large_groups)
    per_task_budget = remaining_budget // max(n_large_tasks, 1) if n_large_tasks > 0 else 0

    final_selected: List[Dict[str, Any]] = list(small_selected)
    task_stats: Dict[str, Any] = {}

    for task_key, rows in sorted(large_groups.items()):
        keep_n = max(args.min_per_task, per_task_budget)
        keep_n = min(keep_n, args.max_per_task, len(rows))
        for i, r in enumerate(rows):
            r["selected_final"] = i < keep_n
        final_selected.extend(rows[:keep_n])
        for r in rows[keep_n:]:
            r["selected_final"] = False
        task_stats[f"{task_key[0]}::{task_key[1]}"] = {
            "candidates": len(rows),
            "selected": keep_n,
            "is_small_task": False,
        }

    for task_key, rows in grouped.items():
        if rows[0]["is_small_task"]:
            task_stats[f"{task_key[0]}::{task_key[1]}"] = {
                "candidates": len(rows),
                "selected": len(rows),
                "is_small_task": True,
            }

    total_selected = len(final_selected)
    print(f"  Selected {total_selected} samples (target {args.target_min}-{args.target_max})")

    # trim if over target_max (shouldn't happen but safety net)
    if total_selected > args.target_max:
        final_selected.sort(key=lambda r: (-r["panel_error"], -r["panel_fail_rate"], -r["task_id"]))
        final_selected = final_selected[:args.target_max]
        total_selected = len(final_selected)
        print(f"  Trimmed to {total_selected}")

    selected_ids: Set[str] = {r["task_id"] for r in final_selected}

    # 5. load original downsample records and export
    print("Loading original downsample records ...")
    originals = load_downsample_originals(data_path, args.split)
    print(f"  Loaded {len(originals)} original records")

    scores_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # build task_id → task lookup from scored rows
    task_id_to_task: Dict[str, str] = {r["task_id"]: r["task"] for r in scored}

    by_dataset_task: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    missing_originals = []
    for task_id in selected_ids:
        orig = originals.get(task_id)
        if orig is None:
            missing_originals.append(task_id)
            continue
        dataset_name = canonical_dataset(str(orig["metadata"]["dataset"]))
        task_name = task_id_to_task.get(task_id, orig["metadata"].get("task", "unknown"))
        by_dataset_task[(dataset_name, task_name)].append(orig)

    if missing_originals:
        print(f"Warning: {len(missing_originals)} selected task_ids not found in originals")

    n_written = 0
    written_files = []
    for (dataset_name, task_name), records in sorted(by_dataset_task.items()):
        out_path = data_path / dataset_name / args.split / f"{task_name}{args.output_suffix}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            for rec in sorted(records, key=lambda r: str(r.get("id", ""))):
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        n_written += len(records)
        written_files.append(str(out_path))
        print(f"  {dataset_name}/{task_name}: {len(records)} samples → {out_path}")

    # write scores CSV (all stage1 samples with final scores)
    all_scored_sorted = sorted(scored, key=lambda r: (r["dataset"], r["task"], -r["panel_error"], r["task_id"]))
    fieldnames = [
        "task_id", "dataset", "task", "is_small_task",
        "panel_perf", "panel_error", "panel_fail_rate", "disagreement",
        "n_valid_models", "hard_score",
        "selected_final",
    ]
    with scores_csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        selected_id_set = {r["task_id"] for r in final_selected}
        for row in all_scored_sorted:
            row["selected_final"] = row["task_id"] in selected_id_set
            writer.writerow({k: row[k] for k in fieldnames})

    # write summary
    summary = {
        "n_stage1_candidates": len(stage1),
        "n_final_selected": total_selected,
        "n_missing_originals": len(missing_originals),
        "ranking": "panel_error_desc",
        "output_files": written_files,
        "task_selection": task_stats,
    }
    with summary_json_path.open("w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, sort_keys=True)

    print(f"\nDone. {n_written} samples written to data/{{dataset}}/test/{{task}}_hard.jsonl")
    print(f"Scores CSV: {scores_csv_path}")
    print(f"Summary: {summary_json_path}")


if __name__ == "__main__":
    main()
