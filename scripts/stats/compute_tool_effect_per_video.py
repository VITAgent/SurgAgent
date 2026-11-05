"""Type-1 tool-effect: per-video PAIRED scoring (Full tools c2 vs no_tool) + gate.

For every ``(model, dataset, task)`` axis cell present in a model's Full-tool
predictions (``results/v0/c2/*.jsonl``, the ~952-item hard set per model) this
script groups the raw per-sample predictions by ``metadata.video_id`` and, reusing
the paper's exact scorers via ``_metric_bridge`` (i.e. ``benchmarks/metrics.py``
through ``benchmarks/evaluator.py``), computes for BOTH conditions:

* Full tools    -> ``results/v0/c2/<model>_<dataset>_test.jsonl``     (all rows = hard)
* no_tool       -> ``results/v0/no_tool/<model>_<dataset>_test.jsonl``,
                   RESTRICTED to the task_ids present in the model's c2 file.

Pairing is by VIDEO: every hard task_id has a score under both conditions for the
same input, so per (model, dataset, task, video) we get a c2 score and a no_tool
score, plus a minimal SUFFICIENT STATISTIC per condition so the paired
video-clustered bootstrap can re-pool the cell metric over a resample of videos
without touching the raw frames again:
    - macro-F1 tasks  -> per-class {TP, FP, FN} counters + the GT class set
    - accuracy tasks  -> (correct, n)
    - localization / cvs / skill tasks -> the raw (pred, gt) frames (tiny cells;
      kappa / Hungarian matching are not additive, so raw is the honest stat).

Output: ``results/v0/stage1_stats/tool_effect_per_video.jsonl`` — one line per
(model, dataset, task, video_id) carrying {..., metric, score_c2, score_notool,
stats_c2, stats_notool}.

Reproduction GATE (printed, must pass): the whole-cell metric recomputed from the
raw c2 JSONL must match ``eval_results_hard/v0/c2/*_eval.json``; the no_tool cell
restricted to the hard task_ids must match ``eval_results_hard/v0/no_tool/*_eval.json``.
A mismatch WITH a matching row count is a genuine pipeline bug (HARD FAIL); a
mismatch caused only by a differing row count is data drift (reported, not failed)
— this is the acceptable heichole action/skill count drift noted for Stage 1.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# Local shared bridge (also fixes sys.path for the benchmarks import).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _metric_bridge as mb  # noqa: E402

from compute_per_video_scores import (  # noqa: E402
    build_accuracy_stats,
    build_macro_f1_stats,
    build_raw_stats,
    cell_metrics_from_raw,
)

C2_DIR = mb.REPO_ROOT / "results" / "v0" / "c2"
NOTOOL_DIR = mb.REPO_ROOT / "results" / "v0" / "no_tool"
EVAL_C2_DIR = mb.REPO_ROOT / "eval_results_hard" / "v0" / "c2"
EVAL_NOTOOL_DIR = mb.REPO_ROOT / "eval_results_hard" / "v0" / "no_tool"
OUT_DIR = mb.REPO_ROOT / "results" / "v0" / "stage1_stats"
OUT_PATH = OUT_DIR / "tool_effect_per_video.jsonl"

GATE_MODEL_HF = "Qwen/Qwen3-VL-32B-Instruct"

# Required single-cell gates: (dataset, task, metric_key, expected_c2, expected_notool).
# Values read directly from eval_results_hard/v0/{c2,no_tool}/qwen3_vl_32b_*_eval.json.
EXPECTED_CELLS = [
    ("cholect50", "tool_detection", "macro_f1", 0.0129, 0.0),
    ("cholect50", "triplet_detection", "macro_f1", 0.0, 0.0),
    ("cholect50", "tool_localization", "f1@0.5", 0.1781, 0.1457),
    ("cholec80-CVS", "cvs_assessment", "mean_per_key_accuracy", 0.4062, 0.316),
    ("cholec80-CVS", "cvs_assessment", "mean_weighted_kappa", 0.0773, 0.0824),
]

TOL_CELL = 1e-4  # exact match to eval_results_hard (both rounded to 4 dp)

# The 7 ranking axes fully define which (dataset, task) cells we score, and the
# metric key each cell contributes to its axis (the rank metric).
AXIS_METRIC: dict[tuple[str, str], str] = {}
AXIS_OF_CELL: dict[tuple[str, str], str] = {}
for _axis, _cfg in mb.AXES.items():
    for _ds, _task, _key in _cfg["cells"]:
        AXIS_METRIC[(_ds, _task)] = _key
        AXIS_OF_CELL[(_ds, _task)] = _axis


# ---------------------------------------------------------------------------
# eval_results_hard ground-truth loaders
# ---------------------------------------------------------------------------

def load_eval_hard(eval_dir: Path) -> dict:
    """model_hf -> dataset -> task -> metrics dict, from *_eval.json in eval_dir."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for fp in sorted(eval_dir.glob("*_eval.json")):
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


def _eval_dataset_key(stem: str, eval_dir: Path) -> str | None:
    """Canonical dataset name from the file's matching *_eval.json (single-ds runs)."""
    evfp = eval_dir / (stem + "_eval.json")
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


# ---------------------------------------------------------------------------
# JSONL grouping (one condition)
# ---------------------------------------------------------------------------

def read_grouped(fp: Path, eval_ds: str | None, restrict_ids: set | None):
    """Read one predictions file, optionally restricted to a set of task_ids.

    Returns (model_hf, dataset, groups, task_ids) where
    groups[task][video_id] = list[(pred, gt)] with the eval-time localization
    box normalization already applied, and task_ids is the set of task_ids kept.
    """
    groups: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    task_ids: set = set()
    model_hf = None
    meta_ds = None
    with fp.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            tid = d.get("task_id")
            if restrict_ids is not None and tid not in restrict_ids:
                continue
            md = d.get("metadata") or {}
            gt = md.get("ground_truth")
            if gt is None:  # matches evaluator: skip rows without GT
                continue
            model_hf = md.get("model") or model_hf
            meta_ds = md.get("dataset") or meta_ds
            task = md.get("task") or "unknown"
            vid = md.get("video_id")
            pred = md.get("prediction")
            if mb.TASK_FAMILY.get(task) == "localization":
                ds_for_media = mb.canonical_dataset(meta_ds, eval_ds)
                pred = mb.normalize_localization_prediction(
                    md, tid, ds_for_media, task, pred)
            groups[task][vid].append((pred, gt))
            task_ids.add(tid)
    dataset = mb.canonical_dataset(meta_ds, eval_ds)
    return model_hf, dataset, groups, task_ids


# ---------------------------------------------------------------------------
# Per-video sufficient statistic + axis-metric score for one condition
# ---------------------------------------------------------------------------

def stats_and_score(task: str, family: str, metric_key: str, frames: list[tuple]):
    """Return (suffstat_dict, per_video_axis_metric_score) for one video."""
    if family == "macro_f1":
        stats, score = build_macro_f1_stats(task, frames)
        return stats, score  # metric_key == "macro_f1"
    if family == "accuracy":
        stats, score = build_accuracy_stats(task, frames)
        return stats, score  # metric_key == "accuracy"
    kind = {"localization": "raw_localization",
            "cvs": "raw_cvs", "skill": "raw_skill"}[family]
    stats = build_raw_stats(kind, frames)
    metrics = cell_metrics_from_raw(family, frames)
    return stats, metrics[metric_key]


# ---------------------------------------------------------------------------
# Per-model processing
# ---------------------------------------------------------------------------

def process_model_file(c2_fp: Path, out_f, cell_repro: dict, gaps: list) -> None:
    """Process one (model, dataset) c2 file + its paired no_tool file.

    Writes per-video paired lines and records the whole-cell reproduction (raw
    dispatcher metric + pooled-from-stats) for both conditions into
    ``cell_repro[(model, dataset, task)]``."""
    stem = c2_fp.stem  # e.g. qwen3_vl_32b_instruct_cholect50_test
    eval_ds_c2 = _eval_dataset_key(stem, EVAL_C2_DIR)

    # --- Full tools (c2): every row is a hard item ---
    model_hf, dataset, c2_groups, hard_ids = read_grouped(c2_fp, eval_ds_c2, None)
    if model_hf is None:
        return

    # --- no_tool: restrict to the hard task_ids ---
    nt_fp = NOTOOL_DIR / c2_fp.name
    eval_ds_nt = _eval_dataset_key(stem, EVAL_NOTOOL_DIR)
    nt_model, nt_dataset, nt_groups, nt_ids = read_grouped(nt_fp, eval_ds_nt, hard_ids)

    # Coverage assertion: every hard task_id must exist in no_tool for pairing.
    missing = hard_ids - nt_ids
    if missing:
        gaps.append((model_hf, dataset, len(missing), len(hard_ids)))

    for task, c2_vids in c2_groups.items():
        cell = (dataset, task)
        if cell not in AXIS_METRIC:
            continue  # not one of the 7 ranking-axis cells
        family = mb.TASK_FAMILY[task]
        metric_key = AXIS_METRIC[cell]
        nt_vids = nt_groups.get(task, {})

        # per-video paired lines + pooled-from-stats accumulators, per condition
        pooled = {
            "c2": {"counts": defaultdict(lambda: [0, 0, 0]), "gt": set(),
                   "correct": 0, "n": 0, "frames": []},
            "notool": {"counts": defaultdict(lambda: [0, 0, 0]), "gt": set(),
                       "correct": 0, "n": 0, "frames": []},
        }

        for vid in sorted(c2_vids.keys(), key=lambda x: (x is None, x)):
            c2_frames = c2_vids[vid]
            nt_frames = nt_vids.get(vid, [])
            st_c2, sc_c2 = stats_and_score(task, family, metric_key, c2_frames)
            if nt_frames:
                st_nt, sc_nt = stats_and_score(task, family, metric_key, nt_frames)
            else:
                st_nt, sc_nt = None, None

            rec = {
                "model": model_hf,
                "dataset": dataset,
                "task": task,
                "axis": AXIS_OF_CELL[cell],
                "video_id": vid,
                "n_frames": len(c2_frames),
                "n_frames_notool": len(nt_frames),
                "metric": metric_key,
                "family": family,
                "score_c2": sc_c2,
                "score_notool": sc_nt,
                "stats_c2": st_c2,
                "stats_notool": st_nt,
            }
            out_f.write(json.dumps(rec) + "\n")

            # accumulate for whole-cell pooled-from-stats sufficiency check
            for cond, st in (("c2", st_c2), ("notool", st_nt)):
                if st is None:
                    continue
                if family == "macro_f1":
                    for c, (tp, fp_, fn) in st["counts"].items():
                        pooled[cond]["counts"][c][0] += tp
                        pooled[cond]["counts"][c][1] += fp_
                        pooled[cond]["counts"][c][2] += fn
                    pooled[cond]["gt"] |= set(st["gt_classes"])
                elif family == "accuracy":
                    pooled[cond]["correct"] += st["correct"]
                    pooled[cond]["n"] += st["n"]
                else:
                    pooled[cond]["frames"].extend([tuple(fr) for fr in st["frames"]])

        # whole-cell metrics from the paper's dispatcher (per condition)
        for cond, vids_map in (("c2", c2_vids), ("notool", nt_vids)):
            all_frames = [fr for v in vids_map.values() for fr in v]
            if not all_frames:
                continue
            preds = [p for p, _ in all_frames]
            gts = [g for _, g in all_frames]
            whole = dict(mb.dispatch_task_metrics(task, preds, gts))

            # re-pool the primary metric from per-video sufficient statistics
            prim = mb.PRIMARY_METRIC[family]
            if family == "macro_f1":
                pooled_primary = mb.macro_f1_from_counts(
                    {c: tuple(v) for c, v in pooled[cond]["counts"].items()},
                    pooled[cond]["gt"])
            elif family == "accuracy":
                pooled_primary = mb.accuracy_from_counts(
                    pooled[cond]["correct"], pooled[cond]["n"])
            else:
                pooled_primary = cell_metrics_from_raw(
                    family, pooled[cond]["frames"])[prim]

            cell_repro.setdefault((model_hf, dataset, task), {})[cond] = {
                "family": family, "whole": whole,
                "pooled_primary": pooled_primary, "n": len(all_frames),
            }


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

def run_gate(cell_repro: dict, eval_c2: dict, eval_nt: dict, gaps: list) -> bool:
    ok = True
    print("\n" + "=" * 82)
    print("TOOL-EFFECT REPRODUCTION GATE  (c2 vs no_tool, hard set)")
    print("=" * 82)

    # --- 0. pairing coverage -----------------------------------------------
    print("\n[0] Pairing coverage (every hard task_id has a no_tool score)")
    if gaps:
        ok = False
        print(f"    FAIL: {len(gaps)} (model, dataset) cell(s) with missing no_tool rows:")
        for m, ds, nmiss, ntot in gaps[:20]:
            print(f"      {m} {ds}: {nmiss}/{ntot} hard task_ids missing under no_tool")
    else:
        print("    PASS: 100% of hard task_ids are paired under no_tool.")

    # --- 1. sufficiency: pooled-from-stats == whole-cell (all cells) --------
    print("\n[1] Sufficiency check (per-video stats re-pool to the whole-cell metric)")
    suff_fail = []
    for (model, ds, task), conds in cell_repro.items():
        for cond, info in conds.items():
            key = mb.PRIMARY_METRIC[info["family"]]
            wp = info["whole"].get(key)
            if wp is None:
                continue
            if abs(wp - info["pooled_primary"]) > TOL_CELL:
                suff_fail.append((model, ds, task, cond, wp, info["pooled_primary"]))
    if suff_fail:
        ok = False
        print(f"    FAIL: {len(suff_fail)} cell/condition(s) do not re-pool exactly:")
        for m, ds, t, c, a, b in suff_fail[:20]:
            print(f"      {m} {ds}/{t} [{c}]: whole={a} pooled={b}")
    else:
        n = sum(len(v) for v in cell_repro.values())
        print(f"    PASS: all {n} cell/conditions re-pool exactly from sufficient stats.")

    # --- 2. whole-cell == eval_results_hard (both conditions, all keys) ------
    print("\n[2] Whole-cell vs eval_results_hard/v0/{c2,no_tool}/*_eval.json")
    repro_bugs = []       # same n, metric differs -> pipeline bug (HARD FAIL)
    drift_cells = {}      # n differs -> data drift (report only)
    n_checked = 0
    for (model, ds, task), conds in cell_repro.items():
        for cond, info in conds.items():
            ev_src = eval_c2 if cond == "c2" else eval_nt
            ev = ev_src.get(model, {}).get(ds, {}).get(task)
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
                        repro_bugs.append((model, ds, task, cond, key, got, exp))
                    else:
                        drift_cells.setdefault((model, ds, task, cond), (my_n, eval_n))
    if repro_bugs:
        ok = False
        print(f"    FAIL: {len(repro_bugs)} metric value(s) mismatch WITH MATCHING ROW COUNT")
        print("          (genuine pipeline bug):")
        for m, ds, t, c, k, g, e in repro_bugs[:40]:
            print(f"      {m} {ds}/{t} [{c}] {k}: repro={g} eval={e} (d={abs(g-e):.4g})")
    else:
        print(f"    PASS: every cell whose row count matches its eval snapshot reproduces")
        print(f"          exactly ({n_checked} metric values checked, tol={TOL_CELL}).")
    if drift_cells:
        print(f"\n    NOTE: {len(drift_cells)} cell/condition(s) differ ONLY because the current")
        print(f"          raw JSONL has a different row count than the eval snapshot — data")
        print(f"          drift, not a metric bug. The bootstrap uses the current raw data:")
        for (m, ds, t, c), (mn, en) in list(drift_cells.items())[:20]:
            print(f"      {m} {ds}/{t} [{c}]: current n={mn}  eval n={en}")

    # --- 3. required single-cell gates (Qwen3-VL-32B) -----------------------
    print("\n[3] Required single-cell gates (Qwen3-VL-32B): cholect50 (3 tasks) + cholec80-CVS")
    print(f"    {'cell':<46}{'c2 repro':>10}{'c2 exp':>10}{'nt repro':>10}{'nt exp':>10}{'':>10}")
    for ds, task, key, exp_c2, exp_nt in EXPECTED_CELLS:
        conds = cell_repro.get((GATE_MODEL_HF, ds, task), {})
        got_c2 = conds.get("c2", {}).get("whole", {}).get(key)
        got_nt = conds.get("notool", {}).get("whole", {}).get(key)
        okc = got_c2 is not None and abs(got_c2 - exp_c2) <= TOL_CELL
        okn = got_nt is not None and abs(got_nt - exp_nt) <= TOL_CELL
        tag = "OK" if (okc and okn) else "MISMATCH"
        if tag != "OK":
            ok = False
        gc = f"{got_c2:.4f}" if got_c2 is not None else "NA"
        gn = f"{got_nt:.4f}" if got_nt is not None else "NA"
        label = f"{ds}/{task} {key}"
        print(f"    {label:<46}{gc:>10}{exp_c2:>10.4f}{gn:>10}{exp_nt:>10.4f}{tag:>10}")

    print("\n" + "=" * 82)
    print("GATE RESULT:", "PASS" if ok else "FAIL")
    print("=" * 82)
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_c2 = load_eval_hard(EVAL_C2_DIR)
    eval_nt = load_eval_hard(EVAL_NOTOOL_DIR)

    c2_files = sorted(
        Path(p) for p in glob.glob(str(C2_DIR / "*_test.jsonl"))
        if ".bak" not in os.path.basename(p)
    )
    print(f"Processing {len(c2_files)} c2 files (paired with no_tool) -> {OUT_PATH}")

    cell_repro: dict = {}
    gaps: list = []
    with OUT_PATH.open("w") as out_f:
        for i, fp in enumerate(c2_files, 1):
            process_model_file(fp, out_f, cell_repro, gaps)
            if i % 25 == 0:
                print(f"  ... {i}/{len(c2_files)} files")

    n_lines = sum(1 for _ in OUT_PATH.open())
    n_models = len({k[0] for k in cell_repro})
    print(f"Wrote {n_lines} per-video paired records covering "
          f"{len(cell_repro)} cells across {n_models} models.")

    ok = run_gate(cell_repro, eval_c2, eval_nt, gaps)
    if not ok:
        print("\nGate FAILED — not proceeding to the bootstrap. See mismatches above.")
        sys.exit(1)
    print("\nGate PASSED — tool_effect_per_video.jsonl is ready for the bootstrap.")


if __name__ == "__main__":
    main()
