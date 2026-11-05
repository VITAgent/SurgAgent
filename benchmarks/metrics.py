"""
SurgAgentGym Evaluation Metrics.

Callers (e.g. :func:`benchmarks.evaluator.dispatch_task_metrics`) should pass **raw** ``prediction`` /
``ground_truth`` values from episodes.  String-based metrics normalize via
``_normalize_string_metric_lists``; dict / list answers use ``parse_dict`` /
``parse_boxes`` inside each ``compute_*``.  The literal string ``"none"`` is a
**label** (``{"none"}``) for tasks that use it in the prompt; only empty / whitespace
strings map to the empty label set.

Core metrics (reusable across tasks):
    compute_accuracy      — strict set equality (single-label → accuracy)
    compute_f1            — set-level precision / recall / F1
    compute_jaccard       — set-level IoU, stricter than F1

Task-specific metrics:
    compute_per_key_accuracy   — cvs_assessment (dict answers)
    compute_per_key_mae        — skill_assessment (ordinal dict answers)
    compute_per_key_spearman   — skill_assessment (rank correlation)
    compute_dict_accuracy      — skill_assessment (entire dict must match)
    compute_localization_metrics — tool_localization (bounding boxes; returns mIoU, P/R/F1@IoU=0.5)

Task → Metric mapping:
    phase_recognition        → compute_accuracy, compute_f1, compute_jaccard
    tool_detection           → compute_accuracy, compute_f1, compute_jaccard
    action_recognition       → compute_accuracy, compute_f1, compute_jaccard
    triplet_detection        → triplet accuracy/f1/jaccard plus instrument/verb/target set metrics
    cvs_assessment           → compute_per_key_accuracy
    skill_assessment (×3)    → compute_per_key_mae, compute_per_key_spearman, compute_dict_accuracy
    tool_localization        → compute_localization_metrics
"""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


# ===========================================================================
# Parsing helpers
# ===========================================================================

def parse_label_set(text: Any) -> set[str]:
    """Parse comma-separated label string into a set.

    "grasper, coagulation" → {"grasper", "coagulation"}
    "none"                 → {"none"}  (a literal class label in HeiChole / CholecT50 prompts)
    "" / whitespace-only   → set()     (no positive labels)
    None                   → set()
    ["grasper", "hook"]    → {"grasper", "hook"}  (MLLM may return a list)
    '["grasper", "hook"]'  → {"grasper", "hook"}  (no-tool JSON lists saved as strings)
    """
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
    text_str = text_str.lower()
    return {t.strip() for t in text_str.split(",") if t.strip()}


def parse_triplet(text: str) -> tuple[str, str, str]:
    """Parse triplet string into (instrument, verb, target).

    Accepted inner separators (comma preferred, whitespace fallback):
    - "grasper, grasp, gallbladder"    → ("grasper", "grasp", "gallbladder")
    - "<grasper, grasp, gallbladder>"  → same
    - "grasper grasp gallbladder"      → same (some VLMs pick whitespace)
    - "<grasper grasp gallbladder>"    → same
    Multi-word components survive iff the component has NO embedded spaces,
    so the whitespace-fallback only kicks in when comma-splitting fails.
    """
    text = text.strip().lower().strip("<>")
    # Try comma split first (canonical GT form).
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 3 and all(parts):
        return (parts[0], parts[1], parts[2])
    # Whitespace fallback for models that emit "grasper grasp gallbladder".
    parts = text.split()
    if len(parts) == 3 and all(parts):
        return (parts[0], parts[1], parts[2])
    return ("", "", "")


def parse_dict(value: Any) -> dict[str, Any]:
    """Parse a dict answer (accepts dict, JSON string, or Python-repr string).

    Handles common MLLM output quirks:
    - Standard JSON: '{"c1": 1, "c2": 0}'
    - Python repr with single quotes: "{'c1': 1, 'c2': 0}"
    - Extra whitespace / newlines
    - None → empty dict
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str):
        return dict(value)
    text = value.strip()
    if not text:
        return {}
    # Try standard JSON first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    # Try extracting JSON object from surrounding text (e.g. "The answer is {...}")
    import re
    match = re.search(r'\{[^{}]+\}', text)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    # Last resort: try Python literal eval for single-quoted dicts
    import ast
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass
    raise ValueError(f"Cannot parse dict from: {text!r}")


def parse_boxes(value: Any) -> list[dict]:
    """Parse answer into list of box dicts.

    Handles:
    - list[dict]: direct pass-through
    - dict: wrap in list
    - JSON string: parse then normalize
    - Malformed string: attempt to extract JSON array/object, fallback to []
    - None: []
    """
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
    # Try standard JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [b for b in parsed if isinstance(b, dict)]
        if isinstance(parsed, dict):
            return [parsed]
        return []
    except (json.JSONDecodeError, ValueError):
        pass
    # Try extracting JSON array from surrounding text
    import re
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return [b for b in parsed if isinstance(b, dict)]
        except (json.JSONDecodeError, ValueError):
            pass
    # Try extracting single JSON object
    match = re.search(r'\{[^{}]+\}', text)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return [parsed]
        except (json.JSONDecodeError, ValueError):
            pass
    return []


def _normalize_string_metric_lists(
    predictions: list[Any],
    ground_truths: list[Any],
) -> tuple[list[str], list[str]]:
    """Coerce raw env values to strings.

    Lists are joined with ", " (e.g. MLLM returning ["grasper", "hook"] → "grasper, hook").
    None → "" (treated as empty prediction / no positive labels).
    """

    def to_text(x: Any) -> str:
        if x is None:
            return ""
        if isinstance(x, list):
            return ", ".join(str(item).strip() for item in x if str(item).strip())
        if isinstance(x, str):
            return x
        return str(x)

    return [to_text(p) for p in predictions], [to_text(g) for g in ground_truths]


# ===========================================================================
# Triplet preprocessing helper
# ===========================================================================

def _dict_to_triplet_str(d: dict) -> str:
    """Convert {"instrument": ..., "verb": ..., "target": ...} → "inst, verb, tgt"."""
    return ", ".join(
        str(d.get(k, "")).strip() for k in ("instrument", "verb", "target")
    )


def normalize_triplet_answer(answer: Any) -> list[str]:
    """Ensure triplet answer is always a list of triplet strings.

    Handles multiple input formats:
    - str:       "grasper, grasp, gallbladder" → ["grasper, grasp, gallbladder"]
    - JSON str:  '[{"instrument":"grasper","verb":"grasp","target":"gallbladder"}]'
                  → ["grasper, grasp, gallbladder"]
    - list[str]: ["grasper, grasp, gallbladder"] → as-is
    - list[dict]: [{"instrument":...}] → converted to triplet strings
    """
    # --- string input: try JSON parse first --------------------------------
    if isinstance(answer, str):
        text = answer.strip()
        if text.startswith("[") or text.startswith("{"):
            try:
                parsed = json.loads(text)
                return normalize_triplet_answer(parsed)
            except (json.JSONDecodeError, ValueError):
                pass
        return [text] if text else []

    # --- list input --------------------------------------------------------
    if isinstance(answer, list):
        out: list[str] = []
        for item in answer:
            if isinstance(item, dict):
                out.append(_dict_to_triplet_str(item))
            else:
                out.append(str(item))
        return out

    # --- dict input (single triplet) --------------------------------------
    if isinstance(answer, dict):
        return [_dict_to_triplet_str(answer)]

    return [str(answer)]


def _triplet_to_label(triplet_str: str) -> str:
    """Normalize a single triplet string into a canonical label.

    "grasper, grasp, gallbladder"   → "grasper|grasp|gallbladder"
    "<grasper, grasp, gallbladder>" → "grasper|grasp|gallbladder"
    """
    inst, verb, tgt = parse_triplet(triplet_str)
    if not inst and not verb and not tgt:
        return triplet_str.strip().lower()
    return f"{inst}|{verb}|{tgt}"


def prepare_triplet_inputs(
    predictions: list,
    ground_truths: list,
) -> tuple[list[str], list[str]]:
    """Convert list-of-triplets into comma-separated label strings
    that compute_accuracy / compute_f1 can consume.

    Each whole triplet becomes one label (joined by "|").
    Multiple triplets per frame are joined by ", ".

    Example (single triplet per frame):
        pred = ["grasper, grasp, gallbladder"]
        gt   = ["grasper, grasp, gallbladder"]
        → ("grasper|grasp|gallbladder", "grasper|grasp|gallbladder")

    Example (multi triplet per frame):
        pred = [["grasper,grasp,gallbladder", "hook,dissect,tissue"]]
        gt   = [["grasper,grasp,gallbladder", "hook,dissect,tissue"]]
        → ("grasper|grasp|gallbladder, hook|dissect|tissue",
           "grasper|grasp|gallbladder, hook|dissect|tissue")
    """
    pred_strs = []
    gt_strs = []
    for pred, gt in zip(predictions, ground_truths):
        pred_list = normalize_triplet_answer(pred)
        gt_list = normalize_triplet_answer(gt)
        pred_strs.append(", ".join(_triplet_to_label(t) for t in pred_list))
        gt_strs.append(", ".join(_triplet_to_label(t) for t in gt_list))
    return pred_strs, gt_strs


def _triplet_component_label_strings(answer: Any) -> dict[str, str]:
    """Decompose triplet answers into component label-set strings.

    Returns comma-separated strings for the distinct instruments, verbs, and
    targets present in one answer. Malformed triplets contribute nothing to the
    component sets but are still handled by the full-triplet metrics via
    :func:`prepare_triplet_inputs`.
    """
    instruments: set[str] = set()
    verbs: set[str] = set()
    targets: set[str] = set()

    for triplet_str in normalize_triplet_answer(answer):
        inst, verb, tgt = parse_triplet(triplet_str)
        if inst:
            instruments.add(inst)
        if verb:
            verbs.add(verb)
        if tgt:
            targets.add(tgt)

    return {
        "instrument": ", ".join(sorted(instruments)),
        "verb": ", ".join(sorted(verbs)),
        "target": ", ".join(sorted(targets)),
    }


def prepare_triplet_component_inputs(
    predictions: list[Any],
    ground_truths: list[Any],
) -> dict[str, tuple[list[str], list[str]]]:
    """Build aligned label-set strings for triplet components.

    The returned mapping has keys ``instrument``, ``verb``, and ``target``.
    Each value is a ``(pred_strs, gt_strs)`` pair ready for the existing
    label-set metrics such as :func:`compute_f1`.
    """
    pred_components = {"instrument": [], "verb": [], "target": []}
    gt_components = {"instrument": [], "verb": [], "target": []}

    for pred, gt in zip(predictions, ground_truths):
        pred_parts = _triplet_component_label_strings(pred)
        gt_parts = _triplet_component_label_strings(gt)
        for key in ("instrument", "verb", "target"):
            pred_components[key].append(pred_parts[key])
            gt_components[key].append(gt_parts[key])

    return {
        key: (pred_components[key], gt_components[key])
        for key in ("instrument", "verb", "target")
    }


# ===========================================================================
# Core metrics (reusable across all tasks)
# ===========================================================================

def compute_accuracy(
    predictions: list[str],
    ground_truths: list[str],
) -> dict[str, float]:
    """Accuracy: pred set must exactly equal GT set.

    On single-label tasks this is equivalent to standard classification accuracy;
    on multi-label tasks it is the fraction of frames where the full label set matches.
    For triplet_detection: call prepare_triplet_inputs first.
    """
    predictions, ground_truths = _normalize_string_metric_lists(predictions, ground_truths)
    assert len(predictions) == len(ground_truths)

    correct = 0
    for pred_str, gt_str in zip(predictions, ground_truths):
        if parse_label_set(pred_str) == parse_label_set(gt_str):
            correct += 1

    return {"accuracy": round(correct / len(predictions), 4) if predictions else 0.0}


def compute_f1(
    predictions: list[str],
    ground_truths: list[str],
) -> dict[str, float]:
    """F1 with precision and recall for multi-label comma-separated tasks.

    On single-label tasks F1 equals accuracy.
    For triplet_detection: call prepare_triplet_inputs first.
    """
    predictions, ground_truths = _normalize_string_metric_lists(predictions, ground_truths)
    assert len(predictions) == len(ground_truths)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for pred_str, gt_str in zip(predictions, ground_truths):
        pred_set = parse_label_set(pred_str)
        gt_set = parse_label_set(gt_str)
        total_tp += len(pred_set & gt_set)
        total_fp += len(pred_set - gt_set)
        total_fn += len(gt_set - pred_set)

    p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0

    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def compute_jaccard(
    predictions: list[str],
    ground_truths: list[str],
) -> dict[str, float]:
    """Jaccard Index (IoU): TP / (TP + FP + FN).

    Stricter than F1 — penalises both FP and FN fully.
    """
    predictions, ground_truths = _normalize_string_metric_lists(predictions, ground_truths)
    assert len(predictions) == len(ground_truths)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for pred_str, gt_str in zip(predictions, ground_truths):
        pred_set = parse_label_set(pred_str)
        gt_set = parse_label_set(gt_str)
        total_tp += len(pred_set & gt_set)
        total_fp += len(pred_set - gt_set)
        total_fn += len(gt_set - pred_set)

    denom = total_tp + total_fp + total_fn
    jaccard = total_tp / denom if denom else 0.0

    return {"jaccard": round(jaccard, 4)}


def compute_macro_f1(
    predictions: list[str],
    ground_truths: list[str],
) -> dict[str, Any]:
    """Macro-averaged F1: per-class F1 averaged uniformly across GT classes.

    Each class is weighted equally regardless of frequency — the community
    standard for surgical tool detection where grasper dominates frame counts.
    Classes are derived from ground-truth only (never inflated by spurious
    predictions).
    """
    predictions, ground_truths = _normalize_string_metric_lists(predictions, ground_truths)
    assert len(predictions) == len(ground_truths)

    all_classes: set[str] = set()
    for gt_str in ground_truths:
        all_classes |= parse_label_set(gt_str)

    if not all_classes:
        return {"macro_f1": 0.0, "per_class_f1": {}}

    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()

    for pred_str, gt_str in zip(predictions, ground_truths):
        pred_set = parse_label_set(pred_str)
        gt_set = parse_label_set(gt_str)
        for cls in all_classes:
            in_pred = cls in pred_set
            in_gt = cls in gt_set
            if in_pred and in_gt:
                tp[cls] += 1
            elif in_pred:
                fp[cls] += 1
            elif in_gt:
                fn[cls] += 1

    per_class_f1: dict[str, float] = {}
    for cls in sorted(all_classes):
        denom = 2 * tp[cls] + fp[cls] + fn[cls]
        per_class_f1[cls] = round(2 * tp[cls] / denom, 4) if denom else 0.0

    macro = round(sum(per_class_f1.values()) / len(per_class_f1), 4)
    return {"macro_f1": macro, "per_class_f1": per_class_f1}


# ===========================================================================
# Agent uncertainty (from captured per-step token logprobs)
# ===========================================================================
# Standard agent-UQ recipe: aggregate token-level uncertainty within a step,
# average over the trajectory's steps, then over records. Reads the per-step
# ``token_logprobs`` (tau2-uq shape) restored onto ``StepRecord.logprobs``.
# Returns ``{}`` when no record carries logprobs, so eval outputs for rollouts
# without captured logprobs stay byte-identical.


def _step_action_label(step: Any) -> str:
    """Action name of a step (tool name, or ``submit`` for a no-tool direct answer)."""
    if isinstance(step, dict):
        ac = step.get("action")
        name = ac.get("action") if isinstance(ac, dict) else None
        return name or ("submit" if step.get("direct_answer") is not None else "unknown")
    ac = getattr(step, "action", None)
    name = getattr(ac, "action", None) if ac is not None else None
    return name or ("submit" if getattr(step, "direct_answer", None) is not None else "unknown")


def _iter_step_action_logprobs(record: Any):
    """Yield ``(action_label, token_logprobs)`` per step from an EpisodeRecord or dict."""
    steps = getattr(record, "steps", None)
    if steps is not None:
        for s in steps:
            yield _step_action_label(s), getattr(s, "logprobs", None)
    elif isinstance(record, dict):
        for s in record.get("trajectory", []):
            if isinstance(s, dict):
                yield _step_action_label(s), s.get("token_logprobs")


# JSON-skeleton / whitespace characters (see ``_answer_value_tokens``).
_ANSWER_PUNCT = set('"[]{}:, \n\t')


def _answer_value_tokens(tl: Any) -> list[dict]:
    """Tokens covering the ``answer`` VALUE only; ``[]`` if the step has no answer.

    The direct-answer / submit generation is a JSON object with ``answer`` as the
    last field (``{"reasoning": ..., "answer": <value>}`` with reasoning on, or
    ``{"answer": <value>}`` off). Uncertainty over the whole object mixes in
    reasoning prose (high NL entropy, answer-irrelevant) and JSON-skeleton tokens
    (grammar-forced to ~zero entropy under guided decoding), so we keep only the
    value tokens: from after the ``"answer"`` key's colon to the closing brace,
    minus pure punctuation, selected by token midpoint (robust to BPE boundaries).

    Unlike the analysis scripts, a step whose generation has no ``"answer"`` field
    (perceive / retrieve in tool mode) returns ``[]`` so it does NOT count toward
    answer uncertainty — only the answer-bearing step(s) do.
    """
    if not tl:
        return []
    text, spans = "", []
    for t in tl:
        tok = t.get("token") or ""
        spans.append((len(text), len(text) + len(tok)))
        text += tok
    k = text.rfind('"answer"')
    if k == -1:
        return []
    colon = text.find(":", k + 8)
    start = (colon + 1) if colon != -1 else (k + 8)
    end = text.rfind("}")
    if end <= start:
        end = len(text)
    span = [t for t, (s, e) in zip(tl, spans) if start <= (s + e) / 2 < end]
    return [
        t for t in span
        if (t.get("token") or "").strip()
        and not all(c in _ANSWER_PUNCT for c in (t.get("token") or "").strip())
    ] or span


def compute_uncertainty_metrics(records: list[Any]) -> dict[str, float]:
    """Answer-token uncertainty per step → trajectory mean → mean over records.

    Uncertainty is measured on the ANSWER value tokens only (see
    ``_answer_value_tokens``); reasoning prose and JSON-skeleton tokens are
    excluded, and steps carrying no ``answer`` field contribute nothing. Follows
    the tau2-uq convention (aggregate over tokens in a step → average over steps).

    Returns three token-probability baselines over the answer tokens (``{}`` when
    no record carried answer logprobs):
      - ``answer_entropy``    mean per-token top-k entropy (predictive entropy)
      - ``answer_nll``        mean negative log-likelihood per token (length-norm)
      - ``answer_perplexity`` ``exp(answer_nll)``
    """
    traj_ents: list[float] = []
    traj_nlls: list[float] = []
    for rec in records:
        step_ents: list[float] = []
        step_nlls: list[float] = []
        for _action, tl in _iter_step_action_logprobs(rec):
            atl = _answer_value_tokens(tl)
            if not atl:
                continue
            ents = [t["topk_entropy"] for t in atl if t.get("topk_entropy") is not None]
            nlls = [-t["chosen_logprob"] for t in atl if t.get("chosen_logprob") is not None]
            if ents:
                step_ents.append(float(np.mean(ents)))
            if nlls:
                step_nlls.append(float(np.mean(nlls)))
        if step_ents:
            traj_ents.append(float(np.mean(step_ents)))
        if step_nlls:
            traj_nlls.append(float(np.mean(step_nlls)))
    out: dict[str, float] = {}
    if traj_ents:
        out["answer_entropy"] = round(float(np.mean(traj_ents)), 4)
    if traj_nlls:
        nll = float(np.mean(traj_nlls))
        out["answer_nll"] = round(nll, 4)
        out["answer_perplexity"] = round(float(np.exp(nll)), 4)
    return out


# Tasks whose answer lives in a continuous space (bounding-box coordinates), so
# "the same answer" has to be decided by IoU rather than by equality.
_BOX_CONSISTENCY_TASKS = {"tool_localization"}


def _record_task_id(rec: Any) -> str:
    tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
    return str(tid)


def _discrete_pair_agreement(pred_a: Any, pred_b: Any) -> float:
    """1.0 when two seeds gave the same discrete answer, else 0.0.

    Covers scalar labels, label sets, triplet lists, and rubric dicts:
    ``parse_label_set`` canonicalizes each into an order-independent set.
    """
    return float(parse_label_set(pred_a) == parse_label_set(pred_b))


def _box_pair_agreement(pred_a: Any, pred_b: Any) -> float:
    """Agreement in ``[0, 1]`` between two seeds' box sets for one datapoint.

    Delegates to :func:`compute_localization_metrics`, so "the same detection"
    means exactly what it means in the accuracy column: Hungarian matching with
    ``IoU >= 0.5`` and an identical label. F1 is symmetric under swapping the two
    box sets (precision and recall trade places), so neither seed has to stand in
    as ground truth. Partially overlapping detection sets score between 0 and 1,
    which generalizes the discrete predicate rather than contradicting it.
    """
    boxes_a, boxes_b = parse_boxes(pred_a), parse_boxes(pred_b)
    # Both seeds detected nothing: perfect agreement. compute_localization_metrics
    # would report F1=0 here (precision and recall are both 0/0), which is the
    # right answer against a non-empty ground truth but the wrong one for
    # seed-vs-seed agreement.
    if not boxes_a and not boxes_b:
        return 1.0
    if not boxes_a or not boxes_b:
        return 0.0
    return float(compute_localization_metrics([pred_a], [pred_b])["f1@0.5"])


def _mean_pairwise_agreement(
    samples: list[Any],
    pair_agreement: Callable[[Any, Any], float],
) -> float | None:
    """Mean agreement over the ``C(N, 2)`` seed pairs of one datapoint.

    ``None`` when fewer than two seeds produced an answer, so the item is skipped
    rather than counted as a disagreement.
    """
    valid = [s for s in samples if s is not None]
    if len(valid) < 2:
        return None
    return float(np.mean([
        pair_agreement(a, b) for a, b in itertools.combinations(valid, 2)
    ]))


def compute_consistency_metrics(
    records: list[Any],
    seed_predictions: dict[str, list[Any]] | None,
    task_name: str | None = None,
) -> dict[str, float]:
    """Cross-seed agreement, per item, averaged over items.

    ``seed_predictions`` maps ``task_id`` → the list of that item's predictions
    across the N sampled (different-seed) rollouts. ``{}`` when no seed data
    overlaps the records, so existing eval outputs stay unchanged.

    ``consistency`` is the mean agreement over the ``C(N, 2)`` seed pairs — the
    probability that two independent samples give the same answer. Only the
    definition of "the same answer" varies by task: exact equality of the
    canonicalized answer for discrete tasks, ``IoU >= 0.5`` with a matching label
    for box tasks.

    Pairwise is the only formulation both tasks can support. Box agreement is
    symmetric but *not* transitive (A matches B and B matches C does not imply A
    matches C), so the seeds admit no partition, hence no majority-vote cluster
    and no entropy over clusters. It is also the standard statistic rather than a
    fallback: the per-item mean pairwise agreement is exactly the observed
    agreement ``P_i`` of Fleiss' kappa, and it is an unbiased estimator of the
    collision probability ``sum_a p(a)^2``. Majority-vote share, by contrast, is
    biased upward (the mode is chosen after seeing the samples), is floored at
    ``1/N``, and at ``N = 5`` collapses distinct answer profiles onto the same
    value — ``(3,2)`` and ``(3,1,1)`` both score ``0.6``.
    """
    if not seed_predictions:
        return {}

    pair_agreement = (
        _box_pair_agreement
        if task_name in _BOX_CONSISTENCY_TASKS
        else _discrete_pair_agreement
    )
    scores = [
        score
        for rec in records
        if (score := _mean_pairwise_agreement(
            seed_predictions.get(_record_task_id(rec)) or [], pair_agreement
        )) is not None
    ]
    if not scores:
        return {}
    return {"consistency": round(float(np.mean(scores)), 4)}


# ===========================================================================
# Task-specific: cvs_assessment
# JSONL answer format: {"c1": 1, "c2": 0, "c3": 0}
# ===========================================================================

def compute_per_key_accuracy(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
) -> dict[str, Any]:
    """Per-key accuracy + episode-level accuracy for dict answers.

    Returns ``per_key_accuracy`` (per-key correct rate), ``mean_per_key_accuracy``
    (mean across keys), and ``accuracy`` (fraction of episodes where every key
    matches exactly).

    Denominator is the number of successfully parsed pairs, not total input length.
    Values are compared as strings to handle int/str mismatches from MLLM output.
    """
    assert len(predictions) == len(ground_truths)
    all_keys: set[str] = set()
    correct: Counter = Counter()
    all_correct = 0
    n_scored = 0
    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred = parse_dict(pred_raw)
            gt = parse_dict(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if not gt:
            continue
        n_scored += 1
        all_keys |= gt.keys()
        match_all = True
        for k in gt:
            if str(pred.get(k, "")).strip() == str(gt[k]).strip():
                correct[k] += 1
            else:
                match_all = False
        all_correct += int(match_all)
    per_key = {k: round(correct[k] / n_scored, 4) for k in sorted(all_keys)} if n_scored > 0 else {}
    mean_per_key = round(sum(per_key.values()) / len(per_key), 4) if per_key else 0.0
    return {
        "per_key_accuracy": per_key,
        "mean_per_key_accuracy": mean_per_key,
        "accuracy": round(all_correct / n_scored, 4) if n_scored > 0 else 0.0,
        "n_scored": n_scored,
    }


# ===========================================================================
# Task-specific: skill_assessment (×3 variants)
# JSONL answer format: {"depth_perception": 4, "bimanual_dexterity": 3, ...}
# ===========================================================================

def compute_per_key_mae(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
    scale_min: float = 1.0,
    scale_max: float = 5.0,
) -> dict[str, Any]:
    """Per-key Mean Absolute Error for ordinal dict answers.

    Missing or unparseable predictions are penalised with the maximum
    possible error within ``[scale_min, scale_max]``: the scale endpoint
    farthest from the ground-truth value is used.
    """
    assert len(predictions) == len(ground_truths)
    all_keys: set[str] = set()
    errors: dict[str, list[float]] = defaultdict(list)
    n_scored = 0
    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred = parse_dict(pred_raw)
            gt = parse_dict(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if not gt:
            continue
        n_scored += 1
        for k in gt:
            try:
                gt_val = float(gt[k])
            except (ValueError, TypeError):
                continue
            all_keys.add(k)  # only count keys whose GT value is numeric
            pred_val_raw = pred.get(k)
            if pred_val_raw is None or str(pred_val_raw).strip() == "":
                # Missing prediction: use the scale endpoint farthest from GT
                pred_val = scale_min if abs(scale_max - gt_val) < abs(scale_min - gt_val) else scale_max
            else:
                try:
                    pred_val = float(pred_val_raw)
                except (ValueError, TypeError):
                    pred_val = scale_min if abs(scale_max - gt_val) < abs(scale_min - gt_val) else scale_max
            errors[k].append(abs(pred_val - gt_val))
    per_key_mae = {
        k: round(sum(errors[k]) / len(errors[k]), 4) if errors[k] else 0.0
        for k in sorted(all_keys)
    }
    overall = round(sum(per_key_mae.values()) / len(per_key_mae), 4) if per_key_mae else 0.0
    return {"per_key_mae": per_key_mae, "overall_mae": overall, "n_scored": n_scored}


def _quadratic_weighted_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Quadratic-weighted Cohen's kappa for a single ordinal key.

    Predicting 0 when GT=2 costs 4× vs predicting 1 when GT=2.
    Returns 0.0 when fewer than 2 samples are available.
    """
    if len(y_true) < 2:
        return 0.0
    labels = sorted(set(y_true) | set(y_pred))
    n = len(labels)
    if n < 2:
        return 1.0  # all samples identical — perfect agreement by convention
    idx = {v: i for i, v in enumerate(labels)}
    scale = (labels[-1] - labels[0]) ** 2

    O = np.zeros((n, n))
    for yt, yp in zip(y_true, y_pred):
        O[idx[yt], idx[yp]] += 1.0

    W = np.array([[(labels[i] - labels[j]) ** 2 / scale for j in range(n)] for i in range(n)])

    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / O.sum()
    num = (W * O).sum()
    denom = (W * E).sum()
    return float(1.0 - num / denom) if denom != 0 else 1.0


def compute_per_key_weighted_kappa(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
) -> dict[str, Any]:
    """Per-key quadratic-weighted Cohen's kappa for ordinal dict answers.

    Suitable for CVS (c1/c2/c3 ∈ {0,1,2}) and skill rubric scores.
    Returns per-key kappa and their mean.
    """
    assert len(predictions) == len(ground_truths)
    pred_vals: dict[str, list[int]] = defaultdict(list)
    gt_vals: dict[str, list[int]] = defaultdict(list)

    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred = parse_dict(pred_raw)
            gt = parse_dict(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if not gt:
            continue
        for k in gt:
            try:
                gt_val = int(float(gt[k]))
            except (ValueError, TypeError):
                continue  # skip keys whose GT value is not numeric
            try:
                pred_val = int(float(pred.get(k, 0))) if pred.get(k) is not None else 0
            except (ValueError, TypeError):
                pred_val = 0
            gt_vals[k].append(gt_val)
            pred_vals[k].append(pred_val)

    per_key_kappa: dict[str, float] = {}
    for k in sorted(gt_vals.keys()):  # only keys with at least one scored value
        per_key_kappa[k] = round(_quadratic_weighted_kappa(gt_vals[k], pred_vals[k]), 4)

    mean_kappa = round(sum(per_key_kappa.values()) / len(per_key_kappa), 4) if per_key_kappa else 0.0
    return {"per_key_weighted_kappa": per_key_kappa, "mean_weighted_kappa": mean_kappa}


def _rank(vals: list[float]) -> list[float]:
    """Compute ranks with tie-handling (average rank for ties)."""
    n = len(vals)
    sorted_indices = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and vals[sorted_indices[j + 1]] == vals[sorted_indices[j]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_indices[k]] = avg_rank
        i = j + 1
    return ranks


def compute_per_key_spearman(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
) -> dict[str, float]:
    """Per-key Spearman rank correlation."""
    assert len(predictions) == len(ground_truths)
    pred_vals: dict[str, list[float]] = defaultdict(list)
    gt_vals: dict[str, list[float]] = defaultdict(list)
    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred = parse_dict(pred_raw)
            gt = parse_dict(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if not gt:
            continue
        for k in gt:
            try:
                gt_val = float(gt[k])
            except (ValueError, TypeError):
                continue  # skip keys whose GT value is not numeric
            pred_val_raw = pred.get(k)
            try:
                pred_val = float(pred_val_raw) if pred_val_raw is not None else 0.0
            except (ValueError, TypeError):
                pred_val = 0.0
            pred_vals[k].append(pred_val)
            gt_vals[k].append(gt_val)
    result = {}
    for k in sorted(gt_vals.keys()):  # only keys with at least one scored value
        n = len(pred_vals[k])
        if n < 2:
            result[k] = 0.0
            continue
        rx, ry = _rank(pred_vals[k]), _rank(gt_vals[k])
        d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
        result[k] = round(1.0 - (6.0 * d_sq) / (n * (n * n - 1.0)), 4)
    return {"per_key_spearman": result}


def compute_dict_accuracy(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
) -> dict[str, float]:
    """Accuracy for dict answers: entire dict must match.

    Compares values as strings to handle int/str type mismatches from MLLM output.
    """
    assert len(predictions) == len(ground_truths)
    exact = 0
    n_scored = 0
    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred = parse_dict(pred_raw)
            gt = parse_dict(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if not gt:
            continue
        n_scored += 1
        # Compare all values as strings to handle type mismatches
        if all(str(pred.get(k, "")).strip() == str(gt[k]).strip() for k in gt) and len(pred) == len(gt):
            exact += 1
    return {"accuracy": round(exact / n_scored, 4) if n_scored > 0 else 0.0}


# ===========================================================================
# Task-specific: tool_localization
# JSONL answer format: [{"instrument": "grasper", "x1": 0.508, ...}, ...]
# ===========================================================================

def compute_single_iou(box_a: dict, box_b: dict) -> float:
    """IoU between two boxes in {x1, y1, w, h} format."""
    ax1, ay1 = float(box_a["x1"]), float(box_a["y1"])
    ax2, ay2 = ax1 + float(box_a["w"]), ay1 + float(box_a["h"])
    bx1, by1 = float(box_b["x1"]), float(box_b["y1"])
    bx2, by2 = bx1 + float(box_b["w"]), by1 + float(box_b["h"])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = float(box_a["w"]) * float(box_a["h"]) + float(box_b["w"]) * float(box_b["h"]) - inter
    return inter / union if union > 0 else 0.0


def compute_localization_metrics(
    predictions: list[str | list],
    ground_truths: list[str | list],
    iou_threshold: float = 0.5,
    label_key: str = "instrument",
) -> dict[str, Any]:
    """Bounding-box localization metrics with Hungarian matching.

    Each frame is a list of {"instrument":..., "x1":..., "y1":..., "w":..., "h":...}.
    Label mismatch forces IoU=0. Unmatched GTs count as IoU=0. Returns mIoU plus
    precision/recall/F1 at the configured IoU threshold (default 0.5). MLLMs
    that cannot rank predictions by confidence should report F1@IoU=0.5 as the
    primary scalar; mIoU is retained for analysis but is not the surgical-
    detection field standard (mAP@IoU=0.5 is, but it requires ranked outputs).
    """
    assert len(predictions) == len(ground_truths)
    all_ious: list[float] = []
    per_class_ious: dict[str, list[float]] = defaultdict(list)
    total_tp = total_gt = total_pred = 0

    for pred_raw, gt_raw in zip(predictions, ground_truths):
        try:
            pred_boxes = parse_boxes(pred_raw)
            gt_boxes = parse_boxes(gt_raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            pred_boxes, gt_boxes = [], []

        n_pred, n_gt = len(pred_boxes), len(gt_boxes)
        total_pred += n_pred
        total_gt += n_gt

        if n_gt == 0:
            continue
        if n_pred == 0:
            all_ious.extend([0.0] * n_gt)
            for g in gt_boxes:
                per_class_ious[str(g.get(label_key, "")).strip().lower()].append(0.0)
            continue

        # Build IoU matrix (n_pred × n_gt), label mismatch → 0
        iou_matrix = np.zeros((n_pred, n_gt))
        for i, p in enumerate(pred_boxes):
            for j, g in enumerate(gt_boxes):
                pl = str(p.get(label_key, "")).strip().lower()
                gl = str(g.get(label_key, "")).strip().lower()
                if pl == gl:
                    iou_matrix[i, j] = compute_single_iou(p, g)

        # Hungarian matching (minimize cost = maximize IoU)
        row_idx, col_idx = linear_sum_assignment(1.0 - iou_matrix)

        matched_gt = set()
        for r, c in zip(row_idx, col_idx):
            iou = float(iou_matrix[r, c])
            gl = str(gt_boxes[c].get(label_key, "")).strip().lower()
            pl = str(pred_boxes[r].get(label_key, "")).strip().lower()
            all_ious.append(iou)
            per_class_ious[gl].append(iou)
            matched_gt.add(c)
            if iou >= iou_threshold and pl == gl:
                total_tp += 1

        # Unmatched GTs → IoU=0
        for j in range(n_gt):
            if j not in matched_gt:
                all_ious.append(0.0)
                gl = str(gt_boxes[j].get(label_key, "")).strip().lower()
                per_class_ious[gl].append(0.0)

    miou = sum(all_ious) / len(all_ious) if all_ious else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    precision = total_tp / total_pred if total_pred > 0 else 0.0
    pcm = {cls: round(sum(v) / len(v), 4) for cls, v in sorted(per_class_ious.items())}

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "miou": round(miou, 4),
        f"recall@{iou_threshold}": round(recall, 4),
        f"precision@{iou_threshold}": round(precision, 4),
        f"f1@{iou_threshold}": round(f1, 4),
        "per_class_miou": pcm,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_tp": total_tp,
    }
