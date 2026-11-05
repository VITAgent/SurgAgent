"""Build Stage II (hard) per-task breakdown tables, in the same style as
scripts/build_c0_breakdown_tables.py.

Reads ``eval_results_hard/v0/c2/<slug>_<ds>_test_eval.csv`` and emits a single
LaTeX file at ``paper/tables/c2_hard_breakdown_tables.tex`` with 7 tables
(tool detection / triplet detection / phase recognition / CVS / skill / tool
localization / action recognition).

Random and Majority statistical baselines are computed on the hard GT
(``data/<dataset>/test/<task>_hard.jsonl``) using the same metric pipeline as
the model rows, mirroring the Stage I appendix tables.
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
C2 = ROOT / "eval_results_hard" / "v0" / "c2"
DATA_ROOT = ROOT / "data"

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
)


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
    ("lingshu_32b",                   "Lingshu-32B",                  "med"),
    ("medgemma_27b_it",               "MedGemma-27B-it",              "med"),
    ("_baseline_random",              "Random",                       "stat"),
    ("_baseline_majority",            "Majority",                     "stat"),
]
GROUP_ORDER = ["prop", "small", "mid", "large", "med", "stat"]
GROUP_LABEL = {
    "prop":  r"\textit{Proprietary}",
    "small": r"\textit{Open-source ($<$10B)}",
    "mid":   r"\textit{Open-source (10--30B)}",
    "large": r"\textit{Open-source ($>$30B)}",
    "med":   r"\textit{Medical-domain}",
    "stat":  r"\textit{Statistical Baseline}",
}
# Group(s) excluded from per-column best / runner-up rankings.
RANK_EXCLUDE_GROUPS = {"stat"}

BASELINE_SLUGS = {
    "_baseline_random":   "random",
    "_baseline_majority": "majority",
}


def load_gts_hard(dataset: str, task: str) -> list:
    """Load GT from ``data/<dataset>/test/<task>_hard.jsonl`` (hard subset)."""
    p = DATA_ROOT / dataset / "test" / f"{task}_hard.jsonl"
    if not p.exists():
        return []
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line)["answer"])
    return out


@lru_cache(maxsize=1)
def _hard_baseline_metrics() -> dict:
    """Compute Random + Majority metrics on the hard GT subset.

    Same metric pipeline as model rows; Random averaged over RANDOM_SEEDS to
    suppress MC noise on small (50-episode) hard slices.
    """
    rand_per_seed: list[dict] = []
    for seed in RANDOM_SEEDS:
        rng = random.Random(seed)
        seed_data: dict = defaultdict(dict)
        for task, datasets in TASK_DATASETS.items():
            for ds in datasets:
                gts = load_gts_hard(ds, task)
                if not gts:
                    continue
                seed_data[ds][task] = dispatch_task_metrics(
                    task, gen_random(task, gts, rng), gts
                )
        rand_per_seed.append(seed_data)

    rand_avg: dict = defaultdict(lambda: defaultdict(dict))
    all_keys: set = set()
    for sd in rand_per_seed:
        for ds, tasks in sd.items():
            for t in tasks:
                all_keys.add((ds, t))
    for ds, t in all_keys:
        m_keys: set = set()
        for sd in rand_per_seed:
            m = sd.get(ds, {}).get(t, {})
            m_keys |= {k for k, v in m.items() if isinstance(v, (int, float))}
        for mk in m_keys:
            vals = [sd.get(ds, {}).get(t, {}).get(mk) for sd in rand_per_seed]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if vals:
                rand_avg[ds][t][mk] = sum(vals) / len(vals)

    maj: dict = defaultdict(lambda: defaultdict(dict))
    for task, datasets in TASK_DATASETS.items():
        for ds in datasets:
            gts = load_gts_hard(ds, task)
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
        v = _hard_baseline_metrics()[bname].get(dataset, {}).get(task, {}).get(metric)
        return None if v is None else float(v)
    f = C2 / f"{slug}_{dataset}_test_eval.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    sub = df[df.task == task]
    if sub.empty or metric not in df.columns:
        return None
    v = sub.iloc[0][metric]
    return None if pd.isna(v) else float(v)


def macro_avg_skill(slug: str, metric: str) -> float | None:
    subs = ["skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"]
    vals = [cell(slug, "heichole", t, metric) for t in subs]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(v, scale: float = 100.0, decimals: int = 1) -> str:
    if v is None:
        return ""
    return f"{v * scale:.{decimals}f}"


def render_table(*, label: str, caption: str, columns: list,
                 cell_fn) -> str:
    """columns: list of (column header, sub-header arrow row).

    Best/second-best ranking excludes the ``stat`` group (Random/Majority).
    """
    n = len(columns)
    L: list[str] = []
    L.append(r"\begin{table*}[t]")
    L.append(r"\centering")
    L.append(r"\scriptsize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(rf"\caption{{{caption}}}")
    L.append(rf"\label{{{label}}}")
    L.append(r"\begin{tabular}{@{}l" + "c" * n + "@{}}")
    L.append(r"\toprule")
    L.append("Model & " + " & ".join(c for c, _ in columns) + r" \\")
    L.append(" & " + " & ".join(s for _, s in columns) + r" \\")
    L.append(r"\midrule")

    rows_per_group: dict = {g: [] for g in GROUP_ORDER}
    for slug, name, g in MODELS:
        rows_per_group[g].append([slug, name] + [cell_fn(slug, i) for i in range(n)])

    # bold/underline among MODEL rows only (stat group excluded)
    best_per_col: dict = {}
    for i in range(n):
        vals: list[float] = []
        for g in GROUP_ORDER:
            if g in RANK_EXCLUDE_GROUPS:
                continue
            for r in rows_per_group[g]:
                v = r[2 + i]
                if isinstance(v, float):
                    vals.append(v)
        sorted_vals = sorted(set(vals), reverse=True)
        best = sorted_vals[0] if sorted_vals else None
        second = sorted_vals[1] if len(sorted_vals) > 1 else None
        best_per_col[i] = (best, second)

    first_group_emitted = False
    for g in GROUP_ORDER:
        if not rows_per_group[g]:
            continue
        if first_group_emitted:
            L.append(r"\midrule")
        first_group_emitted = True
        L.append(rf"\multicolumn{{{n + 1}}}{{@{{}}l}}{{{GROUP_LABEL[g]}}}\\")
        L.append(rf"\cmidrule{{1-{n + 1}}}")
        for r in rows_per_group[g]:
            slug, name = r[0], r[1]
            cells = [name]
            for i in range(n):
                v = r[2 + i]
                if v is None:
                    cells.append("")
                else:
                    s = fmt(v)
                    if g not in RANK_EXCLUDE_GROUPS:
                        best, second = best_per_col[i]
                        if best is not None and v == best:
                            s = rf"\textbf{{{s}}}"
                        elif second is not None and v == second:
                            s = rf"\underline{{{s}}}"
                    cells.append(s)
            L.append(" & ".join(cells) + r" \\")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    L.append("")
    return "\n".join(L)


# ---------- per-task table builders ----------
TOOL_DET_DS = ["cholect50", "pitvis", "cataracts", "autolaparo", "grasp"]
PHASE_DS    = ["cataract-101", "cholec80", "autolaparo", "grasp", "heico", "pitvis", "multibypass140"]


def build_tool_detection() -> str:
    label_map = {
        "cholect50": "CholecT50", "pitvis": "PitVis", "cataracts": "Cataracts",
        "autolaparo": "AutoLaparo", "grasp": "GraSP",
    }
    cols = [(label_map[d], r"{\scriptsize macro-F1$\uparrow$}") for d in TOOL_DET_DS]

    def cell_fn(slug, i):
        return cell(slug, TOOL_DET_DS[i], "tool_detection", "macro_f1")

    return render_table(
        label="tab:c2_hard_tool_detection_breakdown",
        caption=r"SurgKnowBench-Hard Stage~II tool-detection per-dataset "
                r"breakdown. macro-F1 (\%) across the five datasets. "
                r"\textbf{Bold} / \underline{underline} mark the best / "
                r"second-best per column \emph{among models}; the \emph{Random} "
                r"and \emph{Majority} rows are uninformed reference baselines "
                r"computed on the hard GT.",
        columns=cols,
        cell_fn=cell_fn,
    )


def build_triplet() -> str:
    components = [
        ("Triplet",    "macro_f1"),
        ("Instrument", "instrument_macro_f1"),
        ("Verb",       "verb_macro_f1"),
        ("Target",     "target_macro_f1"),
    ]
    cols = [(c, r"{\scriptsize macro-F1$\uparrow$}") for c, _ in components]
    metrics = [m for _, m in components]

    def cell_fn(slug, i):
        return cell(slug, "cholect50", "triplet_detection", metrics[i])

    return render_table(
        label="tab:c2_hard_triplet_detection_breakdown",
        caption=r"SurgKnowBench-Hard Stage~II triplet-detection breakdown on "
                r"CholecT50. Macro-F1 (\%) for the full triplet (the headline "
                r"metric) and each component as a standalone label set. "
                r"\textbf{Bold} / \underline{underline} mark best / second-best "
                r"per column \emph{among models}; the \emph{Random} and "
                r"\emph{Majority} rows are uninformed reference baselines.",
        columns=cols,
        cell_fn=cell_fn,
    )


def build_phase() -> str:
    label_map = {
        "cataract-101":   "Cataract-101",
        "cholec80":       "Cholec80",
        "autolaparo":     "AutoLaparo",
        "grasp":          "GraSP",
        "heico":          "HeiCo",
        "pitvis":         "PitVis",
        "multibypass140": "MultiBypass140",
    }
    cols = [(label_map[d], r"{\scriptsize Acc.$\uparrow$}") for d in PHASE_DS]

    def cell_fn(slug, i):
        return cell(slug, PHASE_DS[i], "phase_recognition", "accuracy")

    return render_table(
        label="tab:c2_hard_phase_recognition_breakdown",
        caption=r"SurgKnowBench-Hard Stage~II phase-recognition per-dataset "
                r"breakdown. Accuracy (\%) across the seven datasets. "
                r"\textbf{Bold} / \underline{underline} mark best / second-best "
                r"per column \emph{among models}; the \emph{Random} and "
                r"\emph{Majority} rows are uninformed reference baselines.",
        columns=cols,
        cell_fn=cell_fn,
    )


def build_cvs() -> str:
    components = [
        ("Per-key Acc.", "mean_per_key_accuracy", r"{\scriptsize Acc.$\uparrow$}"),
        (r"$\kappa$",    "mean_weighted_kappa",   r"{\scriptsize $\kappa\uparrow$}"),
        ("MAE",          "overall_mae",           r"{\scriptsize MAE$\downarrow$}"),
        ("Dict-Acc.",    "accuracy",              r"{\scriptsize Acc.$\uparrow$}"),
    ]
    return _render_cvs([(c, h) for c, _, h in components],
                       [m for _, m, _ in components])


def _render_cvs(cols, metrics) -> str:
    n = len(cols)
    L: list[str] = []
    L.append(r"\begin{table*}[t]")
    L.append(r"\centering")
    L.append(r"\scriptsize")
    L.append(r"\setlength{\tabcolsep}{5pt}")
    L.append(r"\caption{SurgKnowBench-Hard Stage~II CVS-assessment breakdown "
             r"on Cholec80-CVS (3-key dict, ordinal $\{0,1,2\}$). "
             r"\emph{Per-key Acc.}\ and $\kappa$ (quadratic-weighted) are "
             r"the headline metrics; \emph{MAE} (lower is better; range "
             r"$[0,2]$) and \emph{Dict-Acc.} are diagnostics. "
             r"\textbf{Bold} / \underline{underline} mark best / second-best "
             r"per column \emph{among models} (highest for $\uparrow$, lowest "
             r"for MAE); the \emph{Random} and \emph{Majority} rows are "
             r"uninformed reference baselines.}")
    L.append(r"\label{tab:c2_hard_cvs_breakdown}")
    L.append(r"\begin{tabular}{@{}l" + "c" * n + "@{}}")
    L.append(r"\toprule")
    L.append("Model & " + " & ".join(c for c, _ in cols) + r" \\")
    L.append(" & " + " & ".join(h for _, h in cols) + r" \\")
    L.append(r"\midrule")

    rows_per_group: dict = {g: [] for g in GROUP_ORDER}
    for slug, name, g in MODELS:
        vals = [cell(slug, "cholec80-CVS", "cvs_assessment", metrics[i]) for i in range(n)]
        rows_per_group[g].append((name, vals))

    best_per_col: dict = {}
    for i in range(n):
        vals = []
        for g in GROUP_ORDER:
            if g in RANK_EXCLUDE_GROUPS:
                continue
            for _, vs in rows_per_group[g]:
                if isinstance(vs[i], float):
                    vals.append(vs[i])
        if not vals:
            best_per_col[i] = (None, None)
            continue
        sorted_vals = sorted(set(vals), reverse=(i != 2))  # MAE: ascending
        best = sorted_vals[0]
        second = sorted_vals[1] if len(sorted_vals) > 1 else None
        best_per_col[i] = (best, second)

    first_group_emitted = False
    for g in GROUP_ORDER:
        if not rows_per_group[g]:
            continue
        if first_group_emitted:
            L.append(r"\midrule")
        first_group_emitted = True
        L.append(rf"\multicolumn{{{n + 1}}}{{@{{}}l}}{{{GROUP_LABEL[g]}}}\\")
        L.append(rf"\cmidrule{{1-{n + 1}}}")
        for name, vs in rows_per_group[g]:
            cells = [name]
            for i in range(n):
                v = vs[i]
                if v is None:
                    cells.append("")
                    continue
                if i == 2:
                    s = fmt(v, scale=1.0, decimals=2)
                else:
                    s = fmt(v)
                if g not in RANK_EXCLUDE_GROUPS:
                    best, second = best_per_col[i]
                    if best is not None and v == best:
                        s = rf"\textbf{{{s}}}"
                    elif second is not None and v == second:
                        s = rf"\underline{{{s}}}"
                cells.append(s)
            L.append(" & ".join(cells) + r" \\")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    L.append("")
    return "\n".join(L)


def build_skill() -> str:
    n = 2
    L: list[str] = []
    L.append(r"\begin{table*}[t]")
    L.append(r"\centering")
    L.append(r"\scriptsize")
    L.append(r"\setlength{\tabcolsep}{5pt}")
    L.append(r"\caption{SurgKnowBench-Hard Stage~II surgical-skill assessment "
             r"on HeiChole (GOALS-style 5-key rubric, 1--5 Likert). MAE "
             r"(lower is better; range $[0,4]$) and quadratic-weighted "
             r"Cohen's $\kappa$ (\%), each macro-averaged across the three "
             r"sub-axes (holistic, Calot-phase, dissection-phase). "
             r"\textbf{Bold} / \underline{underline} mark best / second-best "
             r"per column \emph{among models} (lowest for MAE, highest for "
             r"$\kappa$); the \emph{Random} and \emph{Majority} rows are "
             r"uninformed reference baselines.}")
    L.append(r"\label{tab:c2_hard_skill_breakdown}")
    L.append(r"\begin{tabular}{@{}lcc@{}}")
    L.append(r"\toprule")
    L.append(r"Model & MAE & $\kappa$ \\")
    L.append(r" & {\scriptsize MAE$\downarrow$} & {\scriptsize $\kappa\uparrow$} \\")
    L.append(r"\midrule")

    rows_per_group: dict = {g: [] for g in GROUP_ORDER}
    for slug, name, g in MODELS:
        mae = macro_avg_skill(slug, "overall_mae")
        kap = macro_avg_skill(slug, "mean_weighted_kappa")
        rows_per_group[g].append((name, mae, kap))

    mae_pool = [m for g in GROUP_ORDER if g not in RANK_EXCLUDE_GROUPS
                for _, m, _ in rows_per_group[g] if isinstance(m, float)]
    kap_pool = [k for g in GROUP_ORDER if g not in RANK_EXCLUDE_GROUPS
                for _, _, k in rows_per_group[g] if isinstance(k, float)]
    mae_sorted = sorted(set(mae_pool))
    kap_sorted = sorted(set(kap_pool), reverse=True)
    mae_best = mae_sorted[0] if mae_sorted else None
    mae_second = mae_sorted[1] if len(mae_sorted) > 1 else None
    kap_best = kap_sorted[0] if kap_sorted else None
    kap_second = kap_sorted[1] if len(kap_sorted) > 1 else None

    first_group_emitted = False
    for g in GROUP_ORDER:
        if not rows_per_group[g]:
            continue
        if first_group_emitted:
            L.append(r"\midrule")
        first_group_emitted = True
        L.append(rf"\multicolumn{{{n + 1}}}{{@{{}}l}}{{{GROUP_LABEL[g]}}}\\")
        L.append(rf"\cmidrule{{1-{n + 1}}}")
        for name, mae, kap in rows_per_group[g]:
            mae_s = "" if mae is None else fmt(mae, scale=1.0, decimals=2)
            kap_s = "" if kap is None else fmt(kap)
            if g not in RANK_EXCLUDE_GROUPS:
                if mae is not None and mae == mae_best:
                    mae_s = rf"\textbf{{{mae_s}}}"
                elif mae is not None and mae == mae_second:
                    mae_s = rf"\underline{{{mae_s}}}"
                if kap is not None and kap == kap_best:
                    kap_s = rf"\textbf{{{kap_s}}}"
                elif kap is not None and kap == kap_second:
                    kap_s = rf"\underline{{{kap_s}}}"
            L.append(f"{name} & {mae_s} & {kap_s} \\\\")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    L.append("")
    return "\n".join(L)


def build_tool_loc() -> str:
    components = [
        ("F1@0.5",     "f1@0.5",        r"{\scriptsize $F_1@0.5\uparrow$}"),
        ("mIoU",       "miou",          r"{\scriptsize mIoU$\uparrow$}"),
        ("Prec.@0.5",  "precision@0.5", r"{\scriptsize Prec.@0.5$\uparrow$}"),
        ("Rec.@0.5",   "recall@0.5",    r"{\scriptsize Rec.@0.5$\uparrow$}"),
    ]
    cols = [(c, h) for c, _, h in components]
    metrics = [m for _, m, _ in components]

    def cell_fn(slug, i):
        return cell(slug, "cholect50", "tool_localization", metrics[i])

    return render_table(
        label="tab:c2_hard_tool_localization_breakdown",
        caption=r"SurgKnowBench-Hard Stage~II tool-localization breakdown on "
                r"CholecT50. $F_1@0.5$ is the headline metric; mIoU, "
                r"precision@0.5, recall@0.5 are diagnostics. "
                r"\textbf{Bold} / \underline{underline} mark best / "
                r"second-best per column \emph{among models}; the "
                r"\emph{Random} and \emph{Majority} rows are uninformed "
                r"reference baselines.",
        columns=cols,
        cell_fn=cell_fn,
    )


def build_action() -> str:
    components = [
        ("macro-F1",  "macro_f1",  r"{\scriptsize macro-F1$\uparrow$}"),
        ("micro-F1",  "f1",        r"{\scriptsize F1$\uparrow$}"),
        ("Precision", "precision", r"{\scriptsize Precision$\uparrow$}"),
        ("Recall",    "recall",    r"{\scriptsize Recall$\uparrow$}"),
        ("Set-Acc.",  "accuracy",  r"{\scriptsize Acc.$\uparrow$}"),
    ]
    cols = [(c, h) for c, _, h in components]
    metrics = [m for _, m, _ in components]

    def cell_fn(slug, i):
        return cell(slug, "heichole", "action_recognition", metrics[i])

    return render_table(
        label="tab:c2_hard_action_recognition_breakdown",
        caption=r"SurgKnowBench-Hard Stage~II action-recognition breakdown on "
                r"HeiChole (multi-label, 7 actions). macro-F1 is the headline "
                r"metric; micro-F1 / precision / recall (set-level, "
                r"sample-aggregated) and set-exact accuracy are diagnostics. "
                r"\textbf{Bold} / \underline{underline} mark best / "
                r"second-best per column \emph{among models}; the "
                r"\emph{Random} and \emph{Majority} rows are uninformed "
                r"reference baselines.",
        columns=cols,
        cell_fn=cell_fn,
    )


def main() -> None:
    out = "\n".join([
        build_tool_detection(),
        build_triplet(),
        build_phase(),
        build_cvs(),
        build_skill(),
        build_tool_loc(),
        build_action(),
    ])
    out_path = ROOT / "paper" / "tables" / "c2_hard_breakdown_tables.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
