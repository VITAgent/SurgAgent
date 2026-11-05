"""
Per-task evaluation dispatch for SurgKnow-style benchmarks.

Design
------
Two-layer decoupling:

1. **Strategy** — defines *how* to judge an answer, tied to *answer format*,
   not to a specific task.  Each strategy is a small runner that calls into
   :mod:`benchmarks.metrics`.

2. **Task → Strategy mapping** — :data:`TASK_TO_STRATEGY` routes a task name
   to the strategy that matches its answer format.  Adding a new task with an
   existing answer format requires only one new line in the map.

Strategies
----------
``set_match``       Comma-separated string labels.  Accuracy + F1 + Jaccard.
``triplet_match``   Triplet strings → canonical labels → accuracy + F1 + macro_F1 + Jaccard.
``dict_accuracy``   Dict answers, per-key binary accuracy (e.g. CVS c1/c2/c3).
``dict_ordinal``    Dict answers, ordinal scores (MAE + Spearman + dict accuracy).
``localization``    Bounding-box matching (Hungarian mIoU).
``span_f1``         (placeholder) Token-overlap partial credit.
``llm_judge``       (placeholder) LLM-as-a-judge for free-form reasoning.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from benchmarks.metrics import (
    compute_accuracy,
    compute_dict_accuracy,
    compute_f1,
    compute_jaccard,
    compute_macro_f1,
    compute_localization_metrics,
    compute_per_key_accuracy,
    compute_per_key_mae,
    compute_per_key_spearman,
    compute_per_key_weighted_kappa,
    prepare_triplet_component_inputs,
    prepare_triplet_inputs,
)


# ---------------------------------------------------------------------------
# Empty-as-class sentinel
# ---------------------------------------------------------------------------
# For label-set tasks where the empty set is a valid answer (e.g. "no tool
# visible" on cataracts surgery frames), an empty prediction matching an empty
# GT was previously ignored by macro-F1 (contributed only TNs). We promote the
# empty set to a synthetic class ``<no_label>`` so that empty=empty is rewarded
# as a TP for that class and macro-F1 averages over the GT-positive label space
# augmented by the sentinel.
#
# Phase recognition is single-label and never has empty GT, so it is excluded.
NO_LABEL_SENTINEL = "<no_label>"
EMPTY_AS_LABEL_TASKS: set[str] = {
    "tool_detection",
    "action_recognition",
    "triplet_detection",
}


def _is_empty_answer(x: Any) -> bool:
    """An answer is empty if it represents an empty label set under any
    accepted serialization: ``None``, ``[]``, ``{}``, ``""``, ``"[]"``,
    ``"{}"``, or any whitespace string."""
    if x is None:
        return True
    if isinstance(x, list):
        return len(x) == 0
    if isinstance(x, dict):
        return len(x) == 0
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return True
        if s.startswith(("[", "{")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, (list, dict)) and len(parsed) == 0:
                    return True
            except (json.JSONDecodeError, ValueError):
                pass
        return False
    return False


def _augment_for_no_label(answer: Any) -> Any:
    """Return ``[NO_LABEL_SENTINEL]`` for empty answers, else the original."""
    return [NO_LABEL_SENTINEL] if _is_empty_answer(answer) else answer


def _augment_lists(preds: list[Any], gts: list[Any]) -> tuple[list[Any], list[Any]]:
    return ([_augment_for_no_label(p) for p in preds],
            [_augment_for_no_label(g) for g in gts])

# ---------------------------------------------------------------------------
# Strategy runners — one per answer format, no task-specific if/else inside
# ---------------------------------------------------------------------------


def _strategy_set_match(task: str, preds: list[Any], gts: list[Any]) -> dict[str, Any]:
    """Comma-separated string labels → set comparison.

    Includes accuracy, F1, and Jaccard for all label-set tasks. For tasks in
    :data:`EMPTY_AS_LABEL_TASKS`, empty answers are promoted to
    ``[NO_LABEL_SENTINEL]`` so that empty=empty contributes a TP for the
    synthetic class instead of being ignored as TN.

    Used by: phase_recognition, tool_detection, action_recognition
    """
    if task in EMPTY_AS_LABEL_TASKS:
        preds, gts = _augment_lists(preds, gts)
    out: dict[str, Any] = {"n_scored": len(preds)}
    out.update(compute_accuracy(preds, gts))
    out.update(compute_f1(preds, gts))
    out.update(compute_macro_f1(preds, gts))
    out.update(compute_jaccard(preds, gts))
    return out


def _strategy_triplet_match(task: str, preds: list[Any], gts: list[Any]) -> dict[str, Any]:
    """Triplet strings → triplet-level plus component-level set comparison.

    triplet_detection is in :data:`EMPTY_AS_LABEL_TASKS`: empty raw answers are
    promoted to ``[NO_LABEL_SENTINEL]``, which propagates through
    :func:`prepare_triplet_inputs` (parses to a non-triplet token preserved
    verbatim, so it acts as a real class label in macro-F1). Component metrics
    do NOT inherit the sentinel via :func:`prepare_triplet_component_inputs`
    (empty triplets parse to ``("", "", "")`` and contribute nothing to the
    component sets), so we manually substitute empty component strings with
    ``NO_LABEL_SENTINEL`` to give the component metrics the same convention.

    Backward compatibility:
    - unprefixed metrics (``accuracy``, ``f1``, ...) remain full-triplet metrics
    - component metrics are added as ``instrument_*``, ``verb_*``, ``target_*``
    """
    if task in EMPTY_AS_LABEL_TASKS:
        preds, gts = _augment_lists(preds, gts)
    p_strs, g_strs = prepare_triplet_inputs(preds, gts)
    out = {
        "n_scored": len(preds),
        **compute_accuracy(p_strs, g_strs),
        **compute_f1(p_strs, g_strs),
        **compute_macro_f1(p_strs, g_strs),
        **compute_jaccard(p_strs, g_strs),
    }
    component_inputs = prepare_triplet_component_inputs(preds, gts)
    for prefix, (comp_preds, comp_gts) in component_inputs.items():
        if task in EMPTY_AS_LABEL_TASKS:
            comp_preds = [p if p.strip() else NO_LABEL_SENTINEL for p in comp_preds]
            comp_gts   = [g if g.strip() else NO_LABEL_SENTINEL for g in comp_gts]
        out[f"{prefix}_accuracy"] = compute_accuracy(comp_preds, comp_gts)["accuracy"]
        comp_f1 = compute_f1(comp_preds, comp_gts)
        out[f"{prefix}_precision"] = comp_f1["precision"]
        out[f"{prefix}_recall"] = comp_f1["recall"]
        out[f"{prefix}_f1"] = comp_f1["f1"]
        out[f"{prefix}_macro_f1"] = compute_macro_f1(comp_preds, comp_gts)["macro_f1"]
        out[f"{prefix}_jaccard"] = compute_jaccard(comp_preds, comp_gts)["jaccard"]
    return out


def _strategy_dict_accuracy(_task: str, preds: list[Any], gts: list[Any]) -> dict[str, Any]:
    """Dict answers with binary per-key accuracy.

    Used by: cvs_assessment
    """
    out = dict(compute_per_key_accuracy(preds, gts))
    out.update(compute_per_key_mae(preds, gts))
    out.update(compute_per_key_weighted_kappa(preds, gts))
    out.setdefault("n_scored", len(preds))
    out["n_total"] = len(preds)
    return out


def _strategy_dict_ordinal(_task: str, preds: list[Any], gts: list[Any]) -> dict[str, Any]:
    """Dict answers with ordinal scores (MAE + Spearman + dict accuracy).

    Used by: skill_assessment, calot_skill_assessment, dissection_skill_assessment
    """
    merged: dict[str, Any] = {"n_total": len(preds)}
    merged.update(compute_per_key_mae(preds, gts))
    merged.update(compute_per_key_weighted_kappa(preds, gts))
    merged.update(compute_per_key_spearman(preds, gts))
    merged.update(compute_dict_accuracy(preds, gts))
    merged.setdefault("n_scored", len(preds))
    return merged


def _strategy_localization(_task: str, preds: list[Any], gts: list[Any]) -> dict[str, Any]:
    """Bounding-box matching with Hungarian assignment.

    Used by: tool_localization. Returns mIoU + P/R/F1@IoU=0.5 (see
    ``compute_localization_metrics``).
    """
    out = dict(compute_localization_metrics(preds, gts))
    out["n_scored"] = len(preds)
    return out


def _strategy_span_f1(_task: str, preds: list[Any], _gts: list[Any]) -> dict[str, Any]:
    """Placeholder for span / token-overlap partial credit.

    Wire tasks in TASK_TO_STRATEGY when ready.
    """
    return {"n_scored": len(preds)}


def _strategy_llm_judge(_task: str, preds: list[Any], _gts: list[Any]) -> dict[str, Any]:
    """Placeholder for LLM-as-a-judge.

    Wire tasks in TASK_TO_STRATEGY when ready.
    """
    return {"n_scored": len(preds)}


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------

StrategyRunner = Callable[[str, list[Any], list[Any]], dict[str, Any]]

STRATEGY_RUNNERS: dict[str, StrategyRunner] = {
    "set_match":       _strategy_set_match,
    "triplet_match":   _strategy_triplet_match,
    "dict_accuracy":   _strategy_dict_accuracy,
    "dict_ordinal":    _strategy_dict_ordinal,
    "localization":    _strategy_localization,
    "span_f1":         _strategy_span_f1,
    "llm_judge":       _strategy_llm_judge,
}

# ---------------------------------------------------------------------------
# Task → Strategy mapping (add one line per new task)
# ---------------------------------------------------------------------------

TASK_TO_STRATEGY: dict[str, str] = {
    # string label tasks (all use set_match with accuracy + F1 + Jaccard)
    "phase_recognition":          "set_match",
    "tool_detection":             "set_match",
    "action_recognition":         "set_match",
    # triplet tasks
    "triplet_detection":          "triplet_match",
    # dict binary tasks
    "cvs_assessment":             "dict_accuracy",
    # dict ordinal tasks
    "skill_assessment":           "dict_ordinal",
    "calot_skill_assessment":     "dict_ordinal",
    "dissection_skill_assessment": "dict_ordinal",
    # bounding box tasks
    "tool_localization":          "localization",
    "anatomy_localization":       "localization",
}


# ---------------------------------------------------------------------------
# Public dispatch entry point
# ---------------------------------------------------------------------------


def dispatch_task_metrics(
    task_name: str,
    preds: list[Any],
    gts: list[Any],
) -> dict[str, Any]:
    """Route aligned predictions to the strategy registered for *task_name*.

    Parameters
    ----------
    task_name
        Value from episode ``metadata["task"]`` (e.g. ``"tool_detection"``).
    preds, gts
        Same length; rows without ground truth should be filtered by caller.

    Returns
    -------
    dict
        Metric keys plus ``n_scored``.  Unknown task names yield
        ``{"n_scored": n}`` only.  On scorer failure returns
        ``{"n_scored": n, "error": "metrics_failed"}``.
    """
    if not preds:
        return {}

    n = len(preds)
    strategy_id = TASK_TO_STRATEGY.get(task_name)
    if strategy_id is None:
        return {"n_scored": n}

    runner = STRATEGY_RUNNERS.get(strategy_id)
    if runner is None:
        return {"n_scored": n}

    try:
        return runner(task_name, preds, gts)
    except (AssertionError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {"n_scored": n, "error": "metrics_failed"}
