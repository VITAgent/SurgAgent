"""Recompute set-level metrics for label-set tasks from existing episodic JSONLs.

Why this script still exists
----------------------------
The ``<no_label>`` synthetic class is now applied automatically inside
:func:`benchmarks.evaluator.dispatch_task_metrics` for every task in
``EMPTY_AS_LABEL_TASKS`` (tool_detection, action_recognition, triplet_detection)
— so any new eval run is correct from the start. This script remains useful for
**migrating existing inference results** (the ``results/v0/no_tool/*.jsonl``
episodic dumps) without re-running the model: it joins predictions to GT and
re-runs ``dispatch_task_metrics`` to refresh the sentinel-aware metrics.

Output
------
Writes ``eval_results/v0/no_tool/_recomputed_macro_f1.json`` with shape
``{model_key: {dataset: {task: {<all numeric metrics>}}}}``. Downstream
table builders read this file when present.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.evaluator import (                     # noqa: E402
    NO_LABEL_SENTINEL as NO_LABEL,
    dispatch_task_metrics,
)
DATA_ROOT = REPO_ROOT / "data"
EPISODIC_ROOT = REPO_ROOT / "results" / "v0" / "no_tool"
EVAL_ROOT = REPO_ROOT / "eval_results" / "v0" / "no_tool"
OUT_PATH = EVAL_ROOT / "_recomputed_macro_f1.json"

LABEL_SET_TASKS = {
    "tool_detection":      ["autolaparo", "cataracts", "cholect50", "grasp", "pitvis"],
    "action_recognition":  ["heichole"],
    "triplet_detection":   ["cholect50"],
}

# Slug → canonical model key in the eval JSON / build_c0_full_suite_summary.MODEL_DISPLAY.
SLUG_TO_MODEL_KEY = {
    "gpt_4o_mini":                   "gpt-4o-mini",
    "claude_haiku_4_5":              "claude-haiku-4-5-20251001",
    "internvl2_5_8b":                "OpenGVLab/InternVL2_5-8B",
    "qwen2_5_vl_7b_instruct":        "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3_vl_8b_instruct":          "Qwen/Qwen3-VL-8B-Instruct",
    "qwen3_vl_8b_instruct_thinking": "Qwen/Qwen3-VL-8B-Thinking",
    "pixtral_12b_2409":              "mistralai/Pixtral-12B-2409",
    "internvl3_14b":                 "OpenGVLab/InternVL3-14B",
    "internvl2_5_26b":               "OpenGVLab/InternVL2_5-26B",
    "gemma_3_27b_it":                "google/gemma-3-27b-it",
    "qwen2_5_vl_32b_instruct":       "Qwen/Qwen2.5-VL-32B-Instruct",
    "qwen3_vl_32b_instruct":         "Qwen/Qwen3-VL-32B-Instruct",
    "qwen2_5_vl_72b_instruct":       "Qwen/Qwen2.5-VL-72B-Instruct",
    "internvl2_5_78b":               "OpenGVLab/InternVL2_5-78B",
    "huatuogpt_vision_34b_hf":       "FreedomIntelligence/HuatuoGPT-Vision-34B-hf",
    "lingshu_32b":                   "lingshu-medical-mllm/Lingshu-32B",
    "medgemma_27b_it":               "google/medgemma-27b-it",
}


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_gt_index(dataset: str, task: str) -> dict:
    p = DATA_ROOT / dataset / "test" / f"{task}.jsonl"
    if not p.exists():
        return {}
    out = {}
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["id"]] = r["answer"]
    return out


def load_predictions(slug: str, dataset: str, task: str) -> dict:
    """task_id → direct_answer (parsed JSON if possible)."""
    p = EPISODIC_ROOT / f"{slug}_{dataset}_test.jsonl"
    if not p.exists():
        return {}
    out = {}
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tid = r.get("task_id", "")
            if f"-{task}-" not in tid:
                continue
            traj = r.get("trajectory") or []
            if not traj:
                continue
            ans = traj[0].get("direct_answer")
            out[tid] = ans
    return out


def normalize_pred(raw, task: str):
    """Convert raw direct_answer (string or already-parsed) to the expected format."""
    if raw is None:
        return [] if task != "phase_recognition" else ""
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("[") or s.startswith("{"):
            try:
                return json.loads(s)
            except (json.JSONDecodeError, ValueError):
                return s
        return s
    return raw


# ---------------------------------------------------------------------------
# Recompute per (model, dataset, task)
# ---------------------------------------------------------------------------

def recompute_one(slug: str, dataset: str, task: str) -> tuple[dict | None, int]:
    """Re-derive all metrics for ``task`` from existing episodic predictions.

    ``dispatch_task_metrics`` already applies the ``<no_label>`` sentinel for
    label-set tasks in ``EMPTY_AS_LABEL_TASKS``, so no manual augmentation is
    required here.
    """
    gts = load_gt_index(dataset, task)
    preds = load_predictions(slug, dataset, task)
    if not gts or not preds:
        return None, 0

    pairs: list[tuple] = []
    for tid, gt in gts.items():
        if tid not in preds:
            continue
        pairs.append((normalize_pred(preds[tid], task), gt))
    if not pairs:
        return None, 0

    pred_list = [p for p, _ in pairs]
    gt_list   = [g for _, g in pairs]

    metrics = dispatch_task_metrics(task, pred_list, gt_list) or {}
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    metrics["n"] = len(pairs)
    return metrics, len(pairs)


def main():
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    for slug, model_key in SLUG_TO_MODEL_KEY.items():
        for task, datasets in LABEL_SET_TASKS.items():
            for ds in datasets:
                metrics, n = recompute_one(slug, ds, task)
                if metrics is None:
                    continue
                out[model_key][ds][task] = metrics
                f1 = metrics.get("macro_f1", 0.0) * 100
                print(f"  {slug:32s} {ds:14s} {task:20s}  macro_f1={f1:5.2f}  n={n}",
                      file=sys.stderr)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        json.dump({m: {d: dict(t) for d, t in dd.items()} for m, dd in out.items()}, f, indent=2)
    print(f"\nWrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
