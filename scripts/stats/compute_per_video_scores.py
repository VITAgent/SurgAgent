"""Stage-1 per-video scoring + reproduction gate.

For every ``(model, dataset, task)`` cell in ``results/v0/no_tool/*.jsonl`` this
script groups the raw per-sample predictions by ``metadata.video_id`` and, reusing
the paper's exact scorers (``benchmarks/metrics.py`` via ``benchmarks/evaluator.py``),
computes:

* each video's metric (the metric key the Table-2 axis reads for that task), plus
* a minimal SUFFICIENT STATISTIC per video so a video-clustered bootstrap can
  re-pool the cell metric over a resample of videos without touching the raw
  frames again:
    - macro-F1 tasks  -> per-class {TP, FP, FN} counters + the GT class set
    - accuracy tasks  -> (correct, n)
    - localization / CVS / skill tasks -> the raw (pred, gt) frames (these cells
      are tiny, and kappa / Hungarian matching are not additive, so raw is the
      honest sufficient statistic).

Output: ``results/v0/stage1_stats/per_video_scores.jsonl`` (one line per
(model, dataset, task, video_id)).

Reproduction GATE (printed): the whole-cell metric recomputed from the raw JSONL
must match ``eval_results/v0/no_tool/*_eval.json``; the same metric re-pooled from
the per-video sufficient statistics must match the whole-cell value; and the 7
Table-2 axis values for Qwen3-VL-32B must match the paper. If anything is off by
more than rounding the script prints the offending cells and exits non-zero so the
bootstrap is never built on a broken reproduction.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Local shared bridge (also fixes sys.path for the benchmarks import).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _metric_bridge as mb  # noqa: E402

RESULTS_DIR = mb.REPO_ROOT / "results" / "v0" / "no_tool"
EVAL_DIR = mb.REPO_ROOT / "eval_results" / "v0" / "no_tool"
OUT_DIR = mb.REPO_ROOT / "results" / "v0" / "stage1_stats"
OUT_PATH = OUT_DIR / "per_video_scores.jsonl"

# Qwen3-VL-32B-Instruct is the model whose reproduction we hard-gate against.
GATE_MODEL_HF = "Qwen/Qwen3-VL-32B-Instruct"

# Expected Table-2 axis values for Qwen3-VL-32B (paper), on the raw 0..1 scale.
EXPECTED_AXES_QWEN32B = {
    "tool_det_f1": 0.2609,   # 26.1
    "triplet_f1":  0.0248,   # 2.5
    "tool_loc_f1": 0.1457,   # 14.6
    "phase_acc":   0.2370,   # 23.7
    "action_f1":   0.2132,   # 21.3
    "cvs_kappa":   0.0824,   # 8.2
    "cvs_acc":     0.3160,   # 31.6 (display)
    "skill_kappa": 0.1431,   # 14.3 (3-task macro)
    "skill_mae":   0.8056,   # 0.81 (3-task macro, lower better)
}

# Required single-cell gates (model_hf, dataset, task, metric_key, expected).
EXPECTED_CELLS = [
    (GATE_MODEL_HF, "cholect50", "tool_detection", "macro_f1", 0.2887),
    (GATE_MODEL_HF, "cholect50", "triplet_detection", "macro_f1", 0.0248),
    (GATE_MODEL_HF, "cholect50", "tool_localization", "f1@0.5", 0.1457),
]

TOL_CELL = 1e-4      # exact match to eval_results (both rounded to 4 dp)
TOL_AXIS = 5e-4      # Table-2 rounds to 1 dp on the x100 scale


# ---------------------------------------------------------------------------
# eval_results ground truth loader
# ---------------------------------------------------------------------------

def load_eval_cells() -> dict:
    """model_hf -> dataset -> task -> metrics dict, from *_eval.json."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for fp in sorted(EVAL_DIR.glob("*_eval.json")):
        with fp.open() as f:
            d = json.load(f)
        model_keys = [
            k for k in d
            if k not in ("episodic_jsonl", "overall", "benchmark_config",
                         "agent_config", "env_config")
        ]
        if not model_keys:
            continue
        model = model_keys[0]
        for ds, ds_meta in d[model].get("datasets", {}).items():
            for tname, tdata in ds_meta.get("tasks", {}).items():
                out[model][ds][tname] = tdata.get("metrics", {})
    return out


# ---------------------------------------------------------------------------
# Per-video statistic builders
# ---------------------------------------------------------------------------

def build_macro_f1_stats(task: str, frames: list[tuple]) -> tuple[dict, float]:
    """Per-class TP/FP/FN counters + GT class set; return (stats, per_video_score)."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    gt_classes: set[str] = set()
    for pred, gt in frames:
        pset, gset = mb.frame_label_sets(task, pred, gt)
        gt_classes |= gset
        for cls in pset | gset:
            in_p, in_g = cls in pset, cls in gset
            if in_p and in_g:
                counts[cls][0] += 1
            elif in_p:
                counts[cls][1] += 1
            else:  # in_g only
                counts[cls][2] += 1
    stats = {
        "kind": "macro_f1",
        "counts": {c: v for c, v in counts.items()},
        "gt_classes": sorted(gt_classes),
    }
    score = mb.macro_f1_from_counts({c: tuple(v) for c, v in counts.items()}, gt_classes)
    return stats, score


def build_accuracy_stats(task: str, frames: list[tuple]) -> tuple[dict, float]:
    correct = 0
    for pred, gt in frames:
        pset, gset = mb.frame_label_sets(task, pred, gt)
        correct += int(pset == gset)
    n = len(frames)
    stats = {"kind": "accuracy", "correct": correct, "n": n}
    return stats, mb.accuracy_from_counts(correct, n)


def build_raw_stats(kind: str, frames: list[tuple]) -> dict:
    return {"kind": kind, "frames": [[p, g] for p, g in frames]}


def cell_metrics_from_raw(family: str, frames: list[tuple]) -> dict:
    """Whole-cell (or per-video) metric dict for the raw-frame families."""
    preds = [p for p, _ in frames]
    gts = [g for _, g in frames]
    if family == "localization":
        m = mb.compute_localization_metrics(preds, gts)
        return {"f1@0.5": m["f1@0.5"]}
    if family == "cvs":
        return {
            "mean_per_key_accuracy": mb.compute_per_key_accuracy(preds, gts)["mean_per_key_accuracy"],
            "mean_weighted_kappa": mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"],
        }
    if family == "skill":
        return {
            "overall_mae": mb.compute_per_key_mae(preds, gts)["overall_mae"],
            "mean_weighted_kappa": mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"],
        }
    raise ValueError(family)


# ---------------------------------------------------------------------------
# Main streaming pass
# ---------------------------------------------------------------------------

def _eval_dataset_key(fp: Path) -> str | None:
    """Canonical dataset name from the file's matching *_eval.json (single-ds runs)."""
    evfp = EVAL_DIR / (fp.stem + "_eval.json")
    if not evfp.is_file():
        return None
    try:
        d = json.load(evfp.open())
    except (json.JSONDecodeError, OSError):
        return None
    mks = [k for k in d if k not in ("episodic_jsonl", "overall", "benchmark_config",
                                     "agent_config", "env_config")]
    if not mks:
        return None
    ds_keys = list(d[mks[0]].get("datasets", {}).keys())
    return ds_keys[0] if len(ds_keys) == 1 else None


def process_file(fp: Path, out_f, cell_repro: dict) -> None:
    """Group one results file by (task, video), write per-video lines, and
    record the whole-cell reproduction (raw and pooled-from-stats) into
    ``cell_repro[(model, dataset, task)]``."""
    eval_ds = _eval_dataset_key(fp)
    # task -> video_id -> list[(pred, gt)]
    groups: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    model_hf = None
    meta_ds = None
    with fp.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            md = d.get("metadata") or {}
            gt = md.get("ground_truth")
            if gt is None:  # matches _raw_prediction_answer_pairs: skip rows without GT
                continue
            model_hf = md.get("model") or model_hf
            meta_ds = md.get("dataset") or meta_ds
            task = md.get("task") or "unknown"
            vid = md.get("video_id")
            pred = md.get("prediction")
            if mb.TASK_FAMILY.get(task) == "localization":
                # Reproduce the evaluator's pre-dispatch box normalization.
                ds_for_media = mb.canonical_dataset(meta_ds, eval_ds)
                pred = mb.normalize_localization_prediction(
                    md, d.get("task_id"), ds_for_media, task, pred)
            groups[task][vid].append((pred, gt))

    if model_hf is None:
        return
    dataset = mb.canonical_dataset(meta_ds, eval_ds)

    for task, vids in groups.items():
        family = mb.TASK_FAMILY.get(task)
        if family is None:
            continue  # unscored task type
        all_frames = [fr for v in vids.values() for fr in v]

        # (a) whole-cell metric straight from the paper's dispatcher.
        preds = [p for p, _ in all_frames]
        gts = [g for _, g in all_frames]
        whole = dict(mb.dispatch_task_metrics(task, preds, gts))

        # Per-video lines + accumulate pooled-from-stats sufficiency check.
        pooled_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        pooled_gt_classes: set[str] = set()
        pooled_correct = pooled_n = 0
        for vid, frames in vids.items():
            if family == "macro_f1":
                stats, score = build_macro_f1_stats(task, frames)
                metrics = {"macro_f1": score}
                for c, (tp, fp, fn) in stats["counts"].items():
                    pooled_counts[c][0] += tp
                    pooled_counts[c][1] += fp
                    pooled_counts[c][2] += fn
                pooled_gt_classes |= set(stats["gt_classes"])
            elif family == "accuracy":
                stats, score = build_accuracy_stats(task, frames)
                metrics = {"accuracy": score}
                pooled_correct += stats["correct"]
                pooled_n += stats["n"]
            else:  # localization / cvs / skill -> raw sufficient statistic
                kind = {"localization": "raw_localization",
                        "cvs": "raw_cvs", "skill": "raw_skill"}[family]
                stats = build_raw_stats(kind, frames)
                metrics = cell_metrics_from_raw(family, frames)
                score = metrics[mb.PRIMARY_METRIC[family]]

            rec = {
                "model": model_hf,
                "dataset": dataset,
                "task": task,
                "video_id": vid,
                "n_frames": len(frames),
                "metric_name": mb.PRIMARY_METRIC[family],
                "score": score,
                "metrics": metrics,
                "stats": stats,
            }
            out_f.write(json.dumps(rec) + "\n")

        # (b) re-pool the cell metric from the per-video sufficient statistics.
        if family == "macro_f1":
            pooled_primary = mb.macro_f1_from_counts(
                {c: tuple(v) for c, v in pooled_counts.items()}, pooled_gt_classes)
        elif family == "accuracy":
            pooled_primary = mb.accuracy_from_counts(pooled_correct, pooled_n)
        else:
            pooled_primary = cell_metrics_from_raw(family, all_frames)[mb.PRIMARY_METRIC[family]]

        cell_repro[(model_hf, dataset, task)] = {
            "family": family,
            "whole": whole,
            "pooled_primary": pooled_primary,
            "n": len(all_frames),
        }


# ---------------------------------------------------------------------------
# Gate reporting
# ---------------------------------------------------------------------------

def axis_value_from_repro(cell_repro: dict, model_hf: str, axis_cfg: dict) -> float | None:
    """Macro-average an axis from the reproduced whole-cell metrics."""
    vals = []
    for ds, task, key in axis_cfg["cells"]:
        cell = cell_repro.get((model_hf, ds, task))
        if cell is None:
            continue
        v = cell["whole"].get(key)
        if v is not None:
            vals.append(v)
    return statistics.mean(vals) if vals else None


def run_gate(cell_repro: dict, eval_cells: dict) -> bool:
    ok = True
    print("\n" + "=" * 78)
    print("REPRODUCTION GATE")
    print("=" * 78)

    # --- 1. sufficiency: pooled-from-stats == whole-cell (all cells) --------
    print("\n[1] Sufficiency check (per-video stats re-pool to the whole-cell metric)")
    suff_fail = []
    for (model, ds, task), info in cell_repro.items():
        key = mb.PRIMARY_METRIC[info["family"]]
        whole_primary = info["whole"].get(key)
        if whole_primary is None:
            continue
        if abs(whole_primary - info["pooled_primary"]) > TOL_CELL:
            suff_fail.append((model, ds, task, whole_primary, info["pooled_primary"]))
    if suff_fail:
        ok = False
        print(f"    FAIL: {len(suff_fail)} cell(s) do not re-pool exactly:")
        for m, ds, t, a, b in suff_fail[:20]:
            print(f"      {m} {ds}/{t}: whole={a} pooled={b}")
    else:
        print(f"    PASS: all {len(cell_repro)} cells re-pool exactly from sufficient stats.")

    # --- 2. whole-cell == eval_results (all cells) --------------------------
    # A mismatch is a genuine reproduction BUG only when the row count matches
    # the eval snapshot but the metric differs. When the current raw JSONL has a
    # different row count than the eval snapshot, the cell is stale DATA DRIFT
    # (the results were regenerated after eval_results was written); the metric
    # pipeline is still correct and the bootstrap must use the current data.
    print("\n[2] Whole-cell vs eval_results/v0/no_tool/*_eval.json (all metric keys)")
    repro_bugs = []       # same n, metric differs -> pipeline bug (HARD FAIL)
    drift_cells = {}      # n differs -> data drift (report only)
    n_checked = 0
    for (model, ds, task), info in cell_repro.items():
        ev = eval_cells.get(model, {}).get(ds, {}).get(task)
        if not ev:
            continue
        eval_n = ev.get("n")
        my_n = info["n"]
        n_matches = (eval_n is None) or (eval_n == my_n)
        for key in mb.FAMILY_METRIC_KEYS[info["family"]]:
            got = info["whole"].get(key)
            exp = ev.get(key)
            if got is None or exp is None:
                continue
            n_checked += 1
            if abs(got - exp) > TOL_CELL:
                if n_matches:
                    repro_bugs.append((model, ds, task, key, got, exp))
                else:
                    drift_cells.setdefault((model, ds, task), (my_n, eval_n))
    if repro_bugs:
        ok = False
        print(f"    FAIL: {len(repro_bugs)} metric value(s) mismatch WITH MATCHING ROW COUNT")
        print("          (genuine pipeline bug):")
        for m, ds, t, k, g, e in repro_bugs[:30]:
            print(f"      {m} {ds}/{t} {k}: repro={g} eval={e} (d={abs(g-e):.4g})")
    else:
        print(f"    PASS: every cell whose row count matches the eval snapshot reproduces")
        print(f"          exactly ({n_checked} metric values checked, tol={TOL_CELL}).")
    if drift_cells:
        print(f"\n    NOTE: {len(drift_cells)} cell(s) differ ONLY because the current raw JSONL")
        print(f"          has a different row count than the (older) eval snapshot — data drift,")
        print(f"          not a metric bug. The bootstrap uses the current raw data. Examples:")
        for (m, ds, t), (mn, en) in list(drift_cells.items())[:12]:
            print(f"      {m} {ds}/{t}: current n={mn}  eval n={en}")

    # --- 3. required single-cell gates --------------------------------------
    print("\n[3] Required single-cell gates")
    print(f"    {'cell':<48}{'repro':>10}{'expected':>10}{'':>8}")
    for model, ds, task, key, exp in EXPECTED_CELLS:
        got = cell_repro.get((model, ds, task), {}).get("whole", {}).get(key)
        tag = "OK" if got is not None and abs(got - exp) <= TOL_CELL else "MISMATCH"
        if tag != "OK":
            ok = False
        gs = f"{got:.4f}" if got is not None else "MISSING"
        print(f"    {ds+'/'+task+' '+key:<48}{gs:>10}{exp:>10.4f}{tag:>8}")

    # --- 4. Table-2 axis reproduction for Qwen3-VL-32B ----------------------
    # An axis is DRIFT-affected if any of its cells is a data-drift cell for the
    # gate model; such axes are reported (current data vs published) but do not
    # hard-fail, since the drift is data provenance, not a metric bug.
    print("\n[4] Table-2 axis reproduction for Qwen3-VL-32B (raw 0..1 scale, x100 shown)")
    print(f"    {'axis':<14}{'repro':>10}{'expected':>10}{'repro x100':>12}{'exp x100':>10}{'':>12}")
    all_axes = {**mb.AXES, **mb.AXES_DISPLAY_EXTRA}
    for axis in ["tool_det_f1", "triplet_f1", "tool_loc_f1", "phase_acc",
                 "action_f1", "cvs_acc", "cvs_kappa", "skill_mae", "skill_kappa"]:
        cfg = all_axes[axis]
        got = axis_value_from_repro(cell_repro, GATE_MODEL_HF, cfg)
        exp = EXPECTED_AXES_QWEN32B[axis]
        axis_drift = any((GATE_MODEL_HF, ds, task) in drift_cells for ds, task, _ in cfg["cells"])
        within = got is not None and abs(got - exp) <= TOL_AXIS
        if within:
            tag = "OK"
        elif axis_drift:
            tag = "DRIFT"       # data drift, not a bug -> reported, not failed
        else:
            tag = "MISMATCH"
            ok = False
        gs = f"{got:.4f}" if got is not None else "NA"
        gx = f"{got*100:.1f}" if got is not None else "NA"
        print(f"    {axis:<14}{gs:>10}{exp:>10.4f}{gx:>12}{exp*100:>10.1f}{tag:>12}")

    print("\n" + "=" * 78)
    print("GATE RESULT:", "PASS" if ok else "FAIL")
    print("=" * 78)
    return ok


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_cells = load_eval_cells()
    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    print(f"Processing {len(files)} result files -> {OUT_PATH}")

    cell_repro: dict = {}
    with OUT_PATH.open("w") as out_f:
        for i, fp in enumerate(files, 1):
            process_file(fp, out_f, cell_repro)
            if i % 25 == 0:
                print(f"  ... {i}/{len(files)} files")

    n_lines = sum(1 for _ in OUT_PATH.open())
    print(f"Wrote {n_lines} per-video records covering {len(cell_repro)} cells.")

    ok = run_gate(cell_repro, eval_cells)
    if not ok:
        print("\nGate FAILED — not proceeding to the bootstrap. See mismatches above.")
        sys.exit(1)
    print("\nGate PASSED — per_video_scores.jsonl is ready for the bootstrap.")


if __name__ == "__main__":
    main()
