"""Shared helpers for the Stage-1 statistics pipeline.

This module is the single place that knows how to reuse ``benchmarks/metrics.py``
and ``benchmarks/evaluator.py`` for the rebuttal statistics scripts, and it holds
the Table-2 axis definitions so ``compute_per_video_scores.py`` and
``clustered_bootstrap.py`` agree on membership and metric keys.

Two things worth flagging:

* ``benchmarks/__init__.py`` imports the full benchmark stack (gymnasium, the
  agent runtime, ...), which is not needed here and is not installed in the stats
  environment. We register a lightweight ``benchmarks`` package stub in
  ``sys.modules`` so the leaf modules (``benchmarks.metrics`` /
  ``benchmarks.evaluator``) import in isolation, WITHOUT re-running the heavy
  package ``__init__``. The metric code itself is used verbatim.

* The Skill axis. ``scripts/build_c0_full_suite_summary.py`` currently macro-
  averages the Skill axis over the single merged ``skill_assessment`` task, but
  the numbers in the paper's Table 2 (and the reproduction targets for this
  pipeline) macro-average the THREE HeiChole skill tasks
  (``skill_assessment`` + ``calot_skill_assessment`` + ``dissection_skill_assessment``).
  We mirror the paper here. Every other axis matches ``build_c0`` exactly.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

# --- Repo root + benchmarks stub import -----------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

if "benchmarks" not in sys.modules:
    _pkg = types.ModuleType("benchmarks")
    _pkg.__path__ = [str(REPO_ROOT / "benchmarks")]  # namespace-style, no __init__
    sys.modules["benchmarks"] = _pkg

_evaluator = importlib.import_module("benchmarks.evaluator")
_metrics = importlib.import_module("benchmarks.metrics")
_grounding = importlib.import_module("benchmarks.grounding_normalization")

# Re-export the exact scoring entry point + the metric helpers we need.
dispatch_task_metrics = _evaluator.dispatch_task_metrics
EMPTY_AS_LABEL_TASKS = _evaluator.EMPTY_AS_LABEL_TASKS
_augment_for_no_label = _evaluator._augment_for_no_label

parse_label_set = _metrics.parse_label_set
_normalize_string_metric_lists = _metrics._normalize_string_metric_lists
prepare_triplet_inputs = _metrics.prepare_triplet_inputs
compute_localization_metrics = _metrics.compute_localization_metrics
compute_per_key_accuracy = _metrics.compute_per_key_accuracy
compute_per_key_mae = _metrics.compute_per_key_mae
compute_per_key_weighted_kappa = _metrics.compute_per_key_weighted_kappa


# ===========================================================================
# Task families
# ===========================================================================
# Each task is scored by exactly the strategy the paper uses; here we only need
# to know which "family" a task belongs to so the per-video sufficient statistic
# and the pooled recomputation match the metric key the axis reads.

TASK_FAMILY: dict[str, str] = {
    "tool_detection":              "macro_f1",
    "action_recognition":          "macro_f1",
    "triplet_detection":           "macro_f1",
    "phase_recognition":           "accuracy",
    "tool_localization":           "localization",
    "anatomy_localization":        "localization",
    "cvs_assessment":              "cvs",
    "skill_assessment":            "skill",
    "calot_skill_assessment":      "skill",
    "dissection_skill_assessment": "skill",
}

# Primary scalar metric key per family (used for the per-video ``score`` field).
PRIMARY_METRIC: dict[str, str] = {
    "macro_f1":     "macro_f1",
    "accuracy":     "accuracy",
    "localization": "f1@0.5",
    "cvs":          "mean_per_key_accuracy",
    "skill":        "overall_mae",
}

# All axis-relevant metric keys we record per cell (some axes use two).
FAMILY_METRIC_KEYS: dict[str, list[str]] = {
    "macro_f1":     ["macro_f1"],
    "accuracy":     ["accuracy"],
    "localization": ["f1@0.5"],
    "cvs":          ["mean_per_key_accuracy", "mean_weighted_kappa"],
    "skill":        ["overall_mae", "mean_weighted_kappa"],
}


# ===========================================================================
# Table-2 axis definitions (mirrors build_c0_full_suite_summary.py, with the
# 3-task Skill correction noted in the module docstring)
# ===========================================================================

TOOL_DET_DATASETS = ["autolaparo", "cataracts", "cholect50", "grasp", "pitvis"]
PHASE_DATASETS = [
    "autolaparo", "cataract-101", "cholec80", "grasp",
    "heico", "multibypass140", "pitvis",
]
SKILL_TASKS = ["skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"]

# Each axis: list of (dataset, task, metric_key) cells that are macro-averaged.
# ``higher_better`` is the direction used for ranking.
AXES: dict[str, dict] = {
    "tool_det_f1": {
        "label": "Tool Det",
        "cells": [(ds, "tool_detection", "macro_f1") for ds in TOOL_DET_DATASETS],
        "higher_better": True,
    },
    "triplet_f1": {
        "label": "Triplet Det",
        "cells": [("cholect50", "triplet_detection", "macro_f1")],
        "higher_better": True,
    },
    "tool_loc_f1": {
        "label": "Tool Loc",
        "cells": [("cholect50", "tool_localization", "f1@0.5")],
        "higher_better": True,
    },
    "phase_acc": {
        "label": "Phase Rec",
        "cells": [(ds, "phase_recognition", "accuracy") for ds in PHASE_DATASETS],
        "higher_better": True,
    },
    "action_f1": {
        "label": "Action Rec",
        "cells": [("heichole", "action_recognition", "macro_f1")],
        "higher_better": True,
    },
    "cvs_kappa": {
        "label": "CVS Ass",
        "cells": [("cholec80-CVS", "cvs_assessment", "mean_weighted_kappa")],
        "higher_better": True,
    },
    "skill_kappa": {
        "label": "Skill Ass",
        "cells": [("heichole", t, "mean_weighted_kappa") for t in SKILL_TASKS],
        "higher_better": True,
    },
}

# Axes that also carry a secondary display metric (not used for ranking).
AXES_DISPLAY_EXTRA: dict[str, dict] = {
    "cvs_acc": {
        "label": "CVS Acc",
        "cells": [("cholec80-CVS", "cvs_assessment", "mean_per_key_accuracy")],
        "higher_better": True,
    },
    "skill_mae": {
        "label": "Skill MAE",
        "cells": [("heichole", t, "overall_mae") for t in SKILL_TASKS],
        "higher_better": False,  # lower is better
    },
}

# The 7 ranking axes, in Table-2 order (all higher-better after the kappa/MAE
# choices above).
RANK_AXES = [
    "tool_det_f1", "triplet_f1", "tool_loc_f1",
    "phase_acc", "action_f1", "cvs_kappa", "skill_kappa",
]

# Axes flagged CI-only: their sole dataset has < 6 videos, so a video-clustered
# bootstrap cannot support a significance claim (Triplet Det: cholect50, 5
# videos; Tool Loc: cholect50, 1 video).
CI_ONLY_AXES = {"triplet_f1", "tool_loc_f1"}


# ===========================================================================
# Per-frame label sets (exactly what compute_macro_f1 / compute_accuracy see)
# ===========================================================================

def frame_label_sets(task: str, pred, gt) -> tuple[set, set]:
    """Return the ``(pred_set, gt_set)`` a set-based metric would compute per frame.

    Mirrors the evaluator: empty-as-label augmentation for the EMPTY_AS_LABEL
    tasks, triplet canonicalization for triplet_detection, then the same
    normalize + ``parse_label_set`` path used inside ``compute_macro_f1`` /
    ``compute_accuracy``. Storing these sets (as per-class TP/FP/FN counters) is
    the minimal sufficient statistic for re-pooling macro-F1 / accuracy over a
    bootstrap resample of videos.
    """
    if task in EMPTY_AS_LABEL_TASKS:
        pred = _augment_for_no_label(pred)
        gt = _augment_for_no_label(gt)
    if task == "triplet_detection":
        p_strs, g_strs = prepare_triplet_inputs([pred], [gt])
        pstr, gstr = p_strs[0], g_strs[0]
    else:
        p_norm, g_norm = _normalize_string_metric_lists([pred], [gt])
        pstr, gstr = p_norm[0], g_norm[0]
    return parse_label_set(pstr), parse_label_set(gstr)


def macro_f1_from_counts(counts: dict, gt_classes) -> float:
    """Re-pool macro-F1 from summed per-class TP/FP/FN counters.

    ``counts`` maps class -> [tp, fp, fn] summed over the frames in scope;
    ``gt_classes`` is the set of classes present in ground truth over the same
    frames (the class universe macro-F1 averages over). Reproduces
    ``compute_macro_f1`` bit-for-bit including its rounding.
    """
    classes = sorted(set(gt_classes))
    if not classes:
        return 0.0
    per_class = []
    for cls in classes:
        tp, fp, fn = counts.get(cls, (0, 0, 0))
        denom = 2 * tp + fp + fn
        per_class.append(round(2 * tp / denom, 4) if denom else 0.0)
    return round(sum(per_class) / len(per_class), 4)


def accuracy_from_counts(correct: int, n: int) -> float:
    """Re-pool accuracy from summed (correct, n). Matches ``compute_accuracy``."""
    return round(correct / n, 4) if n else 0.0


# ===========================================================================
# Dataset-name canonicalization
# ===========================================================================
# ``metadata.dataset`` is loader-normalized ("cataract-101" -> "cataract101"),
# but eval_results / Table-2 axes key on the user-facing name. We prefer the
# per-file eval_results dataset key; this map is only a fallback.
DATASET_NAME_FIX = {"cataract101": "cataract-101"}


def canonical_dataset(meta_dataset: str, eval_dataset: str | None) -> str:
    """Return the user-facing dataset name (eval_results key wins)."""
    if eval_dataset:
        return eval_dataset
    return DATASET_NAME_FIX.get(meta_dataset, meta_dataset)


# ===========================================================================
# Localization prediction normalization (mirrors the eval-time rewrite)
# ===========================================================================
# ``benchmarks.surgknow_bench`` rewrites native grounding predictions
# (``[{bbox_2d, label}]`` in a model-specific coordinate frame) into the GT
# schema ``{instrument, x1, y1, w, h}`` in [0, 1] BEFORE the localization metric
# runs. We replicate that here by calling the exact same normalizer so the raw
# JSONL predictions are scored identically to eval_results. Conventions:
#   * conv is None                       -> already in GT schema, use as-is
#   * *_normalized_1000 (InternVL/Qwen3) -> divide by 1000, xyxy->xywh (no image)
#   * qwen_pixel_resized (Qwen2.5/Lingshu)-> needs the source image + smart_resize
#   * claude_pixel_resized               -> needs the source image + claude resize

_DATA_ROOT = REPO_ROOT / "data"
_KNOWN_CONV = _grounding.KNOWN_GROUNDING_CONVENTIONS
_LEGACY = _grounding._LEGACY_THINKING_LABEL
_QWEN_1000 = _grounding.QWEN_NORMALIZED_1000
_PIXEL_CONV = {_grounding.QWEN_PIXEL_RESIZED, _grounding.CLAUDE_PIXEL_RESIZED}

# Cache: (dataset, task, split) -> {task_id: absolute image path}
_media_index_cache: dict[tuple[str, str, str], dict[str, str]] = {}


def _media_index(dataset: str, task: str, split: str) -> dict[str, str]:
    key = (dataset, task, split)
    if key in _media_index_cache:
        return _media_index_cache[key]
    idx: dict[str, str] = {}
    data_file = _DATA_ROOT / dataset / split / f"{task}.jsonl"
    if data_file.is_file():
        import json as _json
        with data_file.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = _json.loads(line)
                tid = d.get("id")
                media = d.get("media") or []
                if not isinstance(tid, str) or not isinstance(media, list):
                    continue
                for m in media:
                    if (isinstance(m, dict) and m.get("kind") == "image"
                            and m.get("role") == "primary"):
                        p = m.get("path") or m.get("url")
                        if isinstance(p, str) and p.strip():
                            ip = Path(p.strip())
                            if not ip.is_absolute():
                                ip = _DATA_ROOT / ip
                            idx[tid] = str(ip)
                            break
    _media_index_cache[key] = idx
    return idx


def _convention_of_meta(md: dict) -> str | None:
    ac = md.get("agent_config") or {}
    if not isinstance(ac, dict):
        return None
    v = ac.get("bbox_convention")
    if v in _KNOWN_CONV:
        return _QWEN_1000 if v == _LEGACY else v
    return None


def _smart_resize_factor_of_meta(md: dict) -> int:
    ac = md.get("agent_config") or {}
    if not isinstance(ac, dict):
        return 28
    raw = ac.get("bbox_smart_resize_factor")
    try:
        return max(1, int(raw)) if raw is not None else 28
    except (TypeError, ValueError):
        return 28


def normalize_localization_prediction(md: dict, task_id, dataset: str, task: str, pred):
    """Return the eval-time-normalized prediction for one localization record.

    Non-grounding conventions (already in GT schema) are returned unchanged.
    Pixel-resized records need their source image; if it can't be found we return
    the raw prediction (which scores 0), mirroring the evaluator's honest
    fallback. Returns a list[dict] of ``{instrument, x1, y1, w, h}`` when it
    normalizes, else the original prediction.
    """
    conv = _convention_of_meta(md)
    if conv is None:
        return pred
    if not _grounding._looks_like_grounding_prediction(pred):
        return pred
    image_path = None
    if conv in _PIXEL_CONV:
        split = str(md.get("split") or "test")
        idx = _media_index(dataset, task, split)
        p = idx.get(task_id) if isinstance(task_id, str) else None
        if p and Path(p).is_file():
            image_path = Path(p)
        else:
            return pred  # can't normalize without the image -> raw (scores 0)
    return _grounding.normalize_qwen_bbox_prediction(
        pred,
        convention=conv,
        image_path=image_path,
        factor=_smart_resize_factor_of_meta(md),
    )
