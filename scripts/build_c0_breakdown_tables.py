"""Build polished C0 (no-tool) per-task breakdown tables for the appendix.

Style mirrors paper/tables/c0_full_suite_summary.tex:
  - \\scriptsize, no \\arraystretch bump, \\tabcolsep ~3pt
  - italic group headers underlined by \\cmidrule{1-N} (full-width, no trim)
  - per-column best in \\textbf, runner-up in \\underline (among models only;
    statistical-baseline rows are excluded from the ranking)
  - metric+arrow sub-row in the header
  - bottom block = Random / Majority statistical baselines, computed via the
    same metric pipeline as the model rows; Random uses 5-seed averaging
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
C0 = ROOT / "eval_results" / "v0" / "no_tool"

sys.path.insert(0, str(ROOT))
from benchmarks.evaluator import (                       # noqa: E402
    EMPTY_AS_LABEL_TASKS as SENTINEL_LABEL_SET_TASKS,
    dispatch_task_metrics,
)
from scripts.build_c0_baselines import (                # noqa: E402
    RANDOM_SEEDS,
    TASK_DATASETS,
    gen_majority,
    gen_random,
    load_gts,
)
from scripts.recompute_no_tool_class import (           # noqa: E402
    OUT_PATH as RECOMPUTED_PATH,
    SLUG_TO_MODEL_KEY,
)


def _load_recomputed() -> dict:
    if not RECOMPUTED_PATH.exists():
        return {}
    with RECOMPUTED_PATH.open() as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _recomputed_cache() -> dict:
    """slug → dataset → task → metrics_dict (sentinel-aware, derived from
    episodic JSONLs by scripts/recompute_no_tool_class.py)."""
    raw = _load_recomputed()
    key_to_slug = {v: k for k, v in SLUG_TO_MODEL_KEY.items()}
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model_key, ds_map in raw.items():
        slug = key_to_slug.get(model_key)
        if slug is None:
            continue
        out[slug] = ds_map
    return out

BASELINE_SLUGS = {
    "_baseline_random":   "random",
    "_baseline_majority": "majority",
}

# Display order: groups stay grouped, sizes ascending within each. Proprietary
# first to match the main table; Claude-Haiku-4.5 has no eval JSON yet, so its
# slug deliberately does not match any CSV (cells render as "--").
MODELS: list[tuple[str, str, str]] = [
    ("gpt_4o_mini",                   "GPT-4o-mini",                  "prop"),
    ("claude_haiku_4_5",              "Claude-Haiku-4.5",             "prop"),
    ("internvl2_5_8b",                "InternVL2.5-8B",               "small"),
    ("qwen2_5_vl_7b_instruct",        "Qwen2.5-VL-7B-Instruct",       "small"),
    ("qwen3_vl_8b_instruct",          "Qwen3-VL-8B-Instruct",         "small"),
    ("qwen3_vl_8b_instruct_thinking", "Qwen3-VL-8B-Thinking",         "small"),
    ("pixtral_12b_2409",              "Pixtral-12B-2409",             "mid"),
    ("internvl3_14b",                 "InternVL3-14B",                "mid"),
    ("internvl2_5_26b",               "InternVL2.5-26B",              "mid"),
    ("gemma_3_27b_it",                "Gemma-3-27B-it",               "mid"),
    ("qwen2_5_vl_32b_instruct",       "Qwen2.5-VL-32B-Instruct",      "large"),
    ("qwen3_vl_32b_instruct",         "Qwen3-VL-32B-Instruct",        "large"),
    ("qwen2_5_vl_72b_instruct",       "Qwen2.5-VL-72B-Instruct",      "large"),
    ("internvl2_5_78b",               "InternVL2.5-78B",              "large"),
    ("huatuogpt_vision_34b_hf",       "HuatuoGPT-Vision-34B-hf",      "med"),
    ("lingshu_32b",                   "Lingshu-32B",                  "med"),
    ("medgemma_27b_it",               "MedGemma-27B-it",              "med"),
    ("_baseline_random",              "Random",                 "stat"),
    ("_baseline_majority",            "Majority",               "stat"),
]
GROUP_ORDER = ["prop", "small", "mid", "large", "med", "stat"]
GROUP = {
    "prop":  r"\textit{Proprietary}",
    "small": r"\textit{Open-source ($<$10B)}",
    "mid":   r"\textit{Open-source (10--30B)}",
    "large": r"\textit{Open-source ($>$30B)}",
    "med":   r"\textit{Medical-domain}",
    "stat":  r"\textit{Statistical Baseline}",
}
# Group(s) excluded from per-column best / runner-up rankings.
RANK_EXCLUDE_GROUPS = {"stat"}


@lru_cache(maxsize=1)
def _baseline_metrics() -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute Random + Majority metrics per (dataset, task).

    Random metrics are averaged across RANDOM_SEEDS to suppress small-sample
    Monte-Carlo noise (notably HeiChole skill, n=12 per sub-task). Label-set
    tasks (tool_detection, action_recognition, triplet_detection) use the
    ``<no_label>`` sentinel so that empty answers contribute as a class.
    Returns: ``{baseline_name: {dataset: {task: metric_dict}}}``.
    """
    # ---- random: per-seed metric dicts → averaged numeric values ------------
    rand_per_seed: list[dict[str, dict[str, dict]]] = []
    for seed in RANDOM_SEEDS:
        rng = random.Random(seed)
        seed_data: dict[str, dict[str, dict]] = defaultdict(dict)
        for task, datasets in TASK_DATASETS.items():
            for ds in datasets:
                gts = load_gts(ds, task)
                if not gts:
                    continue
                seed_data[ds][task] = dispatch_task_metrics(task, gen_random(task, gts, rng), gts)
        rand_per_seed.append(seed_data)

    rand_avg: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    # union of all (ds, task) keys
    all_keys: set[tuple[str, str]] = set()
    for sd in rand_per_seed:
        for ds, tasks in sd.items():
            for t in tasks:
                all_keys.add((ds, t))
    for ds, t in all_keys:
        # union of metric keys across seeds
        m_keys: set[str] = set()
        for sd in rand_per_seed:
            m = sd.get(ds, {}).get(t, {})
            m_keys |= {k for k, v in m.items() if isinstance(v, (int, float))}
        for mk in m_keys:
            vals = [sd.get(ds, {}).get(t, {}).get(mk) for sd in rand_per_seed]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if vals:
                rand_avg[ds][t][mk] = sum(vals) / len(vals)

    # ---- majority: deterministic, single pass -------------------------------
    maj: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for task, datasets in TASK_DATASETS.items():
        for ds in datasets:
            gts = load_gts(ds, task)
            if not gts:
                continue
            m = dispatch_task_metrics(task, gen_majority(task, gts), gts)
            maj[ds][task] = {k: v for k, v in m.items() if isinstance(v, (int, float))}

    return {
        "random":   {ds: dict(t) for ds, t in rand_avg.items()},
        "majority": {ds: dict(t) for ds, t in maj.items()},
    }


def cell(slug: str, dataset: str, task: str, metric: str) -> float | None:
    if slug in BASELINE_SLUGS:
        bname = BASELINE_SLUGS[slug]
        v = _baseline_metrics()[bname].get(dataset, {}).get(task, {}).get(metric)
        return None if v is None else float(v)
    # For label-set tasks, prefer the sentinel-recomputed metrics (saved by
    # scripts/recompute_no_tool_class.py) over the original CSV values.
    if task in SENTINEL_LABEL_SET_TASKS:
        v = _recomputed_cache().get(slug, {}).get(dataset, {}).get(task, {}).get(metric)
        if v is not None:
            return float(v)
    f = C0 / f"{slug}_{dataset}_test_eval.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    sub = df[df.task == task]
    if sub.empty or metric not in df.columns:
        return None
    v = sub.iloc[0][metric]
    return None if pd.isna(v) else float(v)


# ---------- table assembly ----------
def render_table(*, label: str, caption: str, columns: list[tuple[str, str]],
                 data: list[tuple[str, str, list[float | None]]],
                 tabcolsep: str = "3pt", scale: float = 100.0, prec: int = 1,
                 lower_better: list[bool] | None = None) -> str:
    """columns: list of (display_label, metric_with_arrow). data: (group, model_name, values).

    ``lower_better`` controls best/runner-up direction per column (default False = higher).
    ``scale`` and ``prec`` may be lists (one per column) for mixed-unit tables.
    """
    n = len(columns)
    n_total = 1 + n
    col_spec = "@{}l" + "c" * n + "@{}"
    if lower_better is None:
        lower_better = [False] * n
    scales = scale if isinstance(scale, list) else [scale] * n
    precs = prec if isinstance(prec, list) else [prec] * n

    # Best / runner-up per column among non-None entries from MODEL rows only;
    # statistical-baseline rows (group in RANK_EXCLUDE_GROUPS) are ignored so
    # they do not steal \textbf / \underline from real models.
    by_col: list[list[tuple[int, float]]] = []
    for j in range(n):
        ranked = sorted(
            (
                (i, row[2][j]) for i, row in enumerate(data)
                if row[2][j] is not None and row[0] not in RANK_EXCLUDE_GROUPS
            ),
            key=lambda kv: kv[1], reverse=not lower_better[j],
        )
        by_col.append(ranked)
    best_idx   = [(c[0][0] if c else None) for c in by_col]
    runner_idx = [(c[1][0] if len(c) > 1 else None) for c in by_col]

    def fmt(i: int, j: int) -> str:
        v = data[i][2][j]
        if v is None:
            return "--"
        s = f"{v * scales[j]:.{precs[j]}f}"
        if i == best_idx[j]:
            return r"\textbf{" + s + "}"
        if i == runner_idx[j]:
            return r"\underline{" + s + "}"
        return s

    L: list[str] = []
    L.append(r"\begin{table*}[t]")
    L.append(r"\centering")
    L.append(r"\scriptsize")
    L.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}")
    L.append(rf"\caption{{{caption}}}")
    L.append(rf"\label{{{label}}}")
    L.append(rf"\begin{{tabular}}{{{col_spec}}}")
    L.append(r"\toprule")
    # row 1: column headers
    L.append("Model & " + " & ".join(c[0] for c in columns) + r" \\")
    # row 2: metric + arrow
    L.append(" & " + " & ".join(c[1] for c in columns) + r" \\")
    for grp_key in GROUP_ORDER:
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{{n_total}}}{{@{{}}l}}{{{GROUP[grp_key]}}}\\")
        L.append(rf"\cmidrule{{1-{n_total}}}")
        for i, row in enumerate(data):
            if row[0] != grp_key:
                continue
            cells = [fmt(i, j) for j in range(n)]
            L.append(row[1] + " & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    return "\n".join(L) + "\n"


# Helpers for building data rows from per-(model,dataset,task,metric) lookups.
def gather(values_fn) -> list[tuple[str, str, list[float | None]]]:
    return [(grp, name, values_fn(slug)) for slug, name, grp in MODELS]


# ============================================================================
# Table specifications
# ============================================================================
HEADER       = r"{\scriptsize macro-F1$\uparrow$}"
HEADER_F1    = r"{\scriptsize F1$\uparrow$}"
HEADER_ACC   = r"{\scriptsize Acc.$\uparrow$}"
HEADER_KAPPA = r"{\scriptsize $\kappa\uparrow$}"
HEADER_MAE   = r"{\scriptsize MAE$\downarrow$}"
HEADER_F105  = r"{\scriptsize F1@0.5$\uparrow$}"
HEADER_MIOU  = r"{\scriptsize mIoU$\uparrow$}"
HEADER_P05   = r"{\scriptsize Prec.@0.5$\uparrow$}"
HEADER_R05   = r"{\scriptsize Rec.@0.5$\uparrow$}"
HEADER_PREC  = r"{\scriptsize Precision$\uparrow$}"
HEADER_REC   = r"{\scriptsize Recall$\uparrow$}"


def build() -> str:
    out: list[str] = []

    # ---- Table A: Tool Detection macro-F1 across 5 datasets ----
    DS = ["cholect50", "pitvis", "cataracts", "autolaparo", "grasp"]
    LABELS = [("CholecT50", HEADER), ("PitVis", HEADER), ("Cataracts", HEADER),
              ("AutoLaparo", HEADER), ("GraSP", HEADER)]
    out.append(render_table(
        label="tab:c0_tool_detection_breakdown",
        caption=r"SurgKnowBench Stage~I tool-detection per-dataset breakdown. We report "
                r"macro-F1 scores (\%) across the five tool-detection datasets; the "
                r"main-table value is the unweighted (macro-) average across these "
                r"columns. \textbf{Bold} / \underline{underline} mark the best / "
                r"second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"(see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [cell(slug, d, "tool_detection", "macro_f1") for d in DS]),
        tabcolsep="3pt",
    ))

    # ---- Table B: Triplet Detection on CholecT50 (component-level macro-F1) ----
    METRICS = [("triplet_detection", "macro_f1"),
               ("triplet_detection", "instrument_macro_f1"),
               ("triplet_detection", "verb_macro_f1"),
               ("triplet_detection", "target_macro_f1")]
    LABELS = [("Triplet", HEADER), ("Instrument", HEADER),
              ("Verb", HEADER), ("Target", HEADER)]
    out.append(render_table(
        label="tab:c0_triplet_detection_breakdown",
        caption=r"SurgKnowBench Stage~I triplet-detection breakdown on CholecT50. We report "
                r"macro-F1 (\%) for the full $\langle$instrument, verb, target$\rangle$ "
                r"triplet (the main-table value) and for each component evaluated as a "
                r"standalone label set. \textbf{Bold} / \underline{underline} mark the "
                r"best / second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"(see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [cell(slug, "cholect50", t, m) for t, m in METRICS]),
        tabcolsep="4pt",
    ))

    # ---- Table C: Phase Recognition accuracy across 7 datasets ----
    DS = ["cataract-101", "cholec80", "autolaparo", "grasp", "heico", "pitvis", "multibypass140"]
    LABELS = [("Cataract-101", HEADER_ACC), ("Cholec80", HEADER_ACC), ("AutoLaparo", HEADER_ACC),
              ("GraSP", HEADER_ACC), ("HeiCo", HEADER_ACC), ("PitVis", HEADER_ACC),
              ("MultiBypass140", HEADER_ACC)]
    out.append(render_table(
        label="tab:c0_phase_recognition_breakdown",
        caption=r"SurgKnowBench Stage~I phase-recognition per-dataset breakdown. We report "
                r"accuracy (\%) across the seven phase-recognition datasets; the "
                r"main-table value is the unweighted (macro-) average across these "
                r"columns. \textbf{Bold} / \underline{underline} mark the best / "
                r"second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"(see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [cell(slug, d, "phase_recognition", "accuracy") for d in DS]),
        tabcolsep="2.5pt",
    ))

    # ---- Table D: CVS Assessment on Cholec80-CVS (per-key Acc + kappa + MAE + dict-Acc) ----
    LABELS = [("Per-key Acc.", HEADER_ACC), (r"$\kappa$", HEADER_KAPPA),
              ("MAE", HEADER_MAE), ("Dict-Acc.", HEADER_ACC)]
    out.append(render_table(
        label="tab:c0_cvs_breakdown",
        caption=r"SurgKnowBench Stage~I CVS-assessment breakdown on Cholec80-CVS (3-key dict, "
                r"ordinal labels in $\{0,1,2\}$). \emph{Per-key Acc.}\ and $\kappa$ "
                r"(quadratic-weighted, percent of agreement points) are the main-table "
                r"metrics; \emph{MAE} (lower is better; range $[0,2]$) and "
                r"\emph{Dict-Acc.}\ (strict whole-dictionary accuracy) are reported as "
                r"diagnostics. \textbf{Bold} / \underline{underline} mark the best / "
                r"second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"(see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [
            cell(slug, "cholec80-CVS", "cvs_assessment", "mean_per_key_accuracy"),
            cell(slug, "cholec80-CVS", "cvs_assessment", "mean_weighted_kappa"),
            cell(slug, "cholec80-CVS", "cvs_assessment", "overall_mae"),
            cell(slug, "cholec80-CVS", "cvs_assessment", "accuracy"),
        ]),
        tabcolsep="5pt",
        scale=[100.0, 100.0, 1.0, 100.0],
        prec=[1, 1, 2, 1],
        lower_better=[False, False, True, False],
    ))

    # ---- Table E: Skill Assessment on HeiChole (MAE + kappa, macro-avg over 3 sub-axes) ----
    SUBS = ["skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"]

    def macro_avg(vals: list[float | None]) -> float | None:
        xs = [v for v in vals if v is not None]
        return sum(xs) / len(xs) if xs else None

    LABELS = [("MAE", HEADER_MAE), (r"$\kappa$", HEADER_KAPPA)]
    out.append(render_table(
        label="tab:c0_skill_breakdown",
        caption=r"SurgKnowBench Stage~I surgical-skill assessment on HeiChole (GOALS-style "
                r"5-key rubric, 1--5 Likert). We report MAE (lower is better; range "
                r"$[0,4]$) and quadratic-weighted Cohen's $\kappa$ (\%), each "
                r"macro-averaged across the three sub-axes (holistic, Calot-phase, "
                r"dissection-phase). \textbf{Bold} / \underline{underline} mark the "
                r"best / second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"(see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [
            macro_avg([cell(slug, "heichole", t, "overall_mae") for t in SUBS]),
            macro_avg([cell(slug, "heichole", t, "mean_weighted_kappa") for t in SUBS]),
        ]),
        tabcolsep="5pt",
        scale=[1.0, 100.0],
        prec=[2, 1],
        lower_better=[True, False],
    ))

    # ---- Table F: Tool Localization on CholecT50 ----
    METRICS = [("tool_localization", "f1@0.5"),
               ("tool_localization", "miou"),
               ("tool_localization", "precision@0.5"),
               ("tool_localization", "recall@0.5")]
    LABELS = [("F1@0.5", HEADER_F105), ("mIoU", HEADER_MIOU),
              ("Prec.@0.5", HEADER_P05), ("Rec.@0.5", HEADER_R05)]
    out.append(render_table(
        label="tab:c0_tool_localization_breakdown",
        caption=r"SurgKnowBench Stage~I tool-localization breakdown on CholecT50. F1@0.5 is "
                r"the main-table metric (Hungarian matching with same-class "
                r"constraint, IoU${\geq}0.5$); mIoU, precision@0.5, and recall@0.5 "
                r"are reported as auxiliary diagnostics. All values are percentages. "
                r"\textbf{Bold} / \underline{underline} mark the best / second-best "
                r"per column \emph{among models}; the \emph{Random} and \emph{Majority} "
                r"rows are uninformed reference baselines (see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [cell(slug, "cholect50", t, m) for t, m in METRICS]),
        tabcolsep="4pt",
    ))

    # ---- Table G: Action Recognition on HeiChole ----
    METRICS = [("action_recognition", "macro_f1"),
               ("action_recognition", "f1"),
               ("action_recognition", "precision"),
               ("action_recognition", "recall"),
               ("action_recognition", "accuracy")]
    LABELS = [("macro-F1", HEADER), ("micro-F1", HEADER_F1),
              ("Precision", HEADER_PREC), ("Recall", HEADER_REC),
              ("Set-Acc.", HEADER_ACC)]
    out.append(render_table(
        label="tab:c0_action_recognition_breakdown",
        caption=r"SurgKnowBench Stage~I action-recognition breakdown on HeiChole (multi-label, "
                r"7 actions). The main-table value is macro-F1; we additionally report "
                r"micro-F1 / precision / recall (set-level, sample-aggregated) and "
                r"set-exact accuracy as diagnostics. All values are percentages. "
                r"\textbf{Bold} / \underline{underline} mark the best / second-best per "
                r"column \emph{among models}; the \emph{Random} and \emph{Majority} "
                r"rows are uninformed reference baselines (see main-table caption).",
        columns=LABELS,
        data=gather(lambda slug: [cell(slug, "heichole", t, m) for t, m in METRICS]),
        tabcolsep="4pt",
    ))

    return "\n".join(out)


def main() -> None:
    out = build()
    out_path = ROOT / "paper" / "tables" / "c0_breakdown_tables.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
